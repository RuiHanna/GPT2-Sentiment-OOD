import math

import torch

from einops import rearrange
from torch import nn


class CausalSelfAttention(nn.Module):
  def __init__(self, config):
    super().__init__()

    if config.num_attention_heads <= 0 or config.hidden_size % config.num_attention_heads:
      raise ValueError("hidden_size must be divisible by a positive num_attention_heads")
    self.num_attention_heads = config.num_attention_heads
    self.attention_head_size = config.hidden_size // config.num_attention_heads
    self.all_head_size = self.num_attention_heads * self.attention_head_size

    # Initialize the linear transformation layers for key, value, query.
    self.query = nn.Linear(config.hidden_size, self.all_head_size)
    self.key = nn.Linear(config.hidden_size, self.all_head_size)
    self.value = nn.Linear(config.hidden_size, self.all_head_size)
    # This dropout is applied to normalized attention scores following the original
    # implementation of transformer. Although it is a bit unusual, we empirically
    # observe that it yields better performance.
    self.dropout = nn.Dropout(config.attention_probs_dropout_prob)

  def transform(self, x, linear_layer):
    # The corresponding linear_layer of k, v, q are used to project the hidden_state (x).
    proj = linear_layer(x)
    # Next, we need to produce multiple heads for the proj. This is done by spliting the
    # hidden state to self.num_attention_heads, each of size self.attention_head_size.
    proj = rearrange(proj, 'b t (h d) -> b t h d', h=self.num_attention_heads)
    # By proper transpose, we have proj of size [bs, num_attention_heads, seq_len, attention_head_size].
    proj = rearrange(proj, 'b t h d -> b h t d')
    return proj

  def attention(self, key, query, value, attention_mask):
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(self.attention_head_size)

    # The extended padding mask is zero for real tokens and negative for padding.
    seq_len = query.size(-2)
    blocked = torch.ones(seq_len, seq_len, dtype=torch.bool, device=query.device).triu(1)
    if attention_mask is not None:
      blocked = blocked | (attention_mask < 0)
    scores = scores.masked_fill(blocked, torch.finfo(scores.dtype).min)

    weights = torch.softmax(scores, dim=-1).to(value.dtype)
    # A left-padded query may have no visible keys. Give it zero attention.
    weights = weights.masked_fill(blocked, 0.0)
    context = torch.matmul(self.dropout(weights), value)
    return rearrange(context, 'b h t d -> b t (h d)')

  def forward(self, hidden_states, attention_mask):
    """
    hidden_states: [bs, seq_len, hidden_state]
    attention_mask: [bs, 1, 1, seq_len]
    output: [bs, seq_len, hidden_state]
    """
    # First, we have to generate the key, value, query for each token for multi-head attention
    # using self.transform (more details inside the function).
    # Size of *_layer is [bs, num_attention_heads, seq_len, attention_head_size].
    key_layer = self.transform(hidden_states, self.key)
    value_layer = self.transform(hidden_states, self.value)
    query_layer = self.transform(hidden_states, self.query)

    # Calculate the multi-head attention.
    attn_value = self.attention(key_layer, query_layer, value_layer, attention_mask)
    return attn_value
