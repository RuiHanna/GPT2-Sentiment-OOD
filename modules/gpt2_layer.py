from torch import nn

from modules.attention import CausalSelfAttention


class GPT2Layer(nn.Module):
  def __init__(self, config):
    super().__init__()
    # Multi-head attention.
    self.self_attention = CausalSelfAttention(config)
    # Add-norm for multi-head attention.
    self.attention_dense = nn.Linear(config.hidden_size, config.hidden_size)
    self.attention_layer_norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
    self.attention_dropout = nn.Dropout(config.hidden_dropout_prob)
    # Feed forward.
    self.interm_dense = nn.Linear(config.hidden_size, config.intermediate_size)
    # GPT-2 uses the tanh approximation to GELU (gelu_new).
    self.interm_af = nn.GELU(approximate='tanh')
    # Add-norm for feed forward.
    self.out_dense = nn.Linear(config.intermediate_size, config.hidden_size)
    self.out_layer_norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
    self.out_dropout = nn.Dropout(config.hidden_dropout_prob)

  def add(self, input, output, dense_layer, dropout):
    """Project and drop out the sublayer output before the residual addition."""
    return input + dropout(dense_layer(output))

  def forward(self, hidden_states, attention_mask):
    """Run the two pre-normalized GPT-2 sublayers with their residual paths."""
    attention = self.self_attention(self.attention_layer_norm(hidden_states), attention_mask)
    hidden_states = self.add(hidden_states, attention, self.attention_dense, self.attention_dropout)

    intermediate = self.interm_af(self.interm_dense(self.out_layer_norm(hidden_states)))
    return self.add(hidden_states, intermediate, self.out_dense, self.out_dropout)

