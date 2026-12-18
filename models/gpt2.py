import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from transformers import GPT2Model as OpenAIGPT2Model

from config import GPT2Config
from models.base_gpt import GPTPreTrainedModel
from modules.gpt2_layer import GPT2Layer
from utils import get_extended_attention_mask


class GPT2Model(GPTPreTrainedModel):
  """GPT-2 decoder returning all token features and the final valid token."""

  def __init__(self, config):
    super().__init__(config)
    self.config = config

    # Embedding layers.
    # Padding is identified by the mask. Token 0 is a real GPT-2 vocabulary item.
    self.word_embedding = nn.Embedding(config.vocab_size, config.hidden_size)
    self.pos_embedding = nn.Embedding(config.max_position_embeddings, config.hidden_size)
    self.embed_dropout = nn.Dropout(config.hidden_dropout_prob)

    # Register position_ids (1, len position emb) to buffer because it is a constant.
    position_ids = torch.arange(config.max_position_embeddings).unsqueeze(0)
    self.register_buffer('position_ids', position_ids, persistent=False)

    # GPT-2 layers.
    self.gpt_layers = nn.ModuleList([GPT2Layer(config) for _ in range(config.num_hidden_layers)])

    # Final layer norm.
    self.final_layer_norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)

    self.init_weights()

  def embed(self, input_ids):
    seq_length = input_ids.size(1)
    if not 0 < seq_length <= self.config.max_position_embeddings:
      raise ValueError(f"Sequence length must be in [1, {self.config.max_position_embeddings}]")
    positions = self.position_ids[:, :seq_length]
    return self.embed_dropout(self.word_embedding(input_ids) + self.pos_embedding(positions))

  def encode(self, hidden_states, attention_mask):
    """
    hidden_states: the output from the embedding layer [batch_size, seq_len, hidden_size]
    attention_mask: [batch_size, seq_len]
    """
    # Get the extended attention mask for self-attention.
    # Returns extended_attention_mask of size [batch_size, 1, 1, seq_len].
    # Distinguishes between non-padding tokens (with a value of 0) and padding tokens
    # (with a value of a large negative number).
    extended_attention_mask: torch.Tensor = get_extended_attention_mask(attention_mask, self.dtype)

    # Pass the hidden states through the encoder layers.
    for layer in self.gpt_layers:
      if self.training and layer.training and self.config.gradient_checkpointing:
        hidden_states = checkpoint(layer, hidden_states, extended_attention_mask, use_reentrant=False)
      else:
        hidden_states = layer(hidden_states, extended_attention_mask)

    return hidden_states

  def forward(self, input_ids, attention_mask):
    """
    input_ids: [batch_size, seq_len], seq_len is the max length of the batch
    attention_mask: same size as input_ids, 1 represents non-padding tokens, 0 represents padding tokens
    """
    if input_ids.ndim != 2 or input_ids.shape != attention_mask.shape:
      raise ValueError("input_ids and attention_mask must both have shape [batch_size, seq_len]")
    embedding_output = self.embed(input_ids=input_ids)

    # Feed to a transformer (a stack of GPTLayers).
    sequence_output = self.encode(embedding_output, attention_mask=attention_mask)
    sequence_output = self.final_layer_norm(sequence_output)

    # Select the rightmost valid token even for left padding or gaps.
    positions = self.position_ids[:, :input_ids.size(1)]
    last_idx = positions.masked_fill(~attention_mask.bool(), -1).amax(dim=1)
    rows = torch.arange(input_ids.size(0), device=input_ids.device)
    last_token = sequence_output[rows, last_idx.clamp_min(0)]
    last_token = last_token.masked_fill((last_idx < 0).unsqueeze(-1), 0.0)

    return {'last_hidden_state': sequence_output, 'last_token': last_token}

  def hidden_state_to_token(self, hidden_state):
    """
    GPT-2 uses weight tying with the input word embeddings. The logits are the dot product between output hidden states
    and the word embedding weights:

      return hidden_state(s) * E^T
    """
    return F.linear(hidden_state, self.word_embedding.weight)

  @classmethod
  @torch.no_grad()
  def from_pretrained(cls, model='gpt2', d=None, l=None, num_heads=None, *, local_files_only=False):
    """Read GPT-2 weights, then copy them into the course model's own layers."""
    source, info = OpenAIGPT2Model.from_pretrained(
      model, local_files_only=local_files_only, output_loading_info=True
    )
    if info['missing_keys']:
      raise ValueError(f"Missing GPT-2 weights: {info['missing_keys']}")

    cfg = source.config
    for name, expected, actual in (('hidden_size', d, cfg.n_embd),
                                    ('num_hidden_layers', l, cfg.n_layer),
                                    ('num_attention_heads', num_heads, cfg.n_head)):
      if expected is not None and expected != actual:
        raise ValueError(f"Expected {name}={expected}, checkpoint has {actual}")

    config = GPT2Config(
      vocab_size=cfg.vocab_size, max_position_embeddings=cfg.n_positions,
      hidden_size=cfg.n_embd, num_hidden_layers=cfg.n_layer, num_attention_heads=cfg.n_head,
      intermediate_size=cfg.n_inner or 4 * cfg.n_embd, layer_norm_eps=cfg.layer_norm_epsilon,
      hidden_dropout_prob=cfg.resid_pdrop, attention_probs_dropout_prob=cfg.attn_pdrop,
      initializer_range=cfg.initializer_range, pad_token_id=cfg.pad_token_id,
    )
    target = cls(config)
    target.embed_dropout.p = cfg.embd_pdrop
    target.word_embedding.load_state_dict(source.wte.state_dict())
    target.pos_embedding.load_state_dict(source.wpe.state_dict())
    target.final_layer_norm.load_state_dict(source.ln_f.state_dict())

    for layer, block in zip(target.gpt_layers, source.h):
      layer.attention_layer_norm.load_state_dict(block.ln_1.state_dict())
      layer.out_layer_norm.load_state_dict(block.ln_2.state_dict())

      # GPT-2 Conv1D stores [in, out], nn.Linear stores [out, in].
      attn = layer.self_attention
      qkv = block.attn.c_attn
      for linear, weight, bias in zip((attn.query, attn.key, attn.value),
                                      qkv.weight.chunk(3, dim=1), qkv.bias.chunk(3)):
        linear.load_state_dict({'weight': weight.T, 'bias': bias})
      for linear, conv in ((layer.attention_dense, block.attn.c_proj),
                           (layer.interm_dense, block.mlp.c_fc),
                           (layer.out_dense, block.mlp.c_proj)):
        linear.load_state_dict({'weight': conv.weight.T, 'bias': conv.bias})

    return target.eval()
