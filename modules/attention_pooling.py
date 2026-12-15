import torch
from torch import nn


class AttentionPooling(nn.Module):
  """Learn one score per valid GPT-2 token for the sentiment branch."""

  def __init__(self, hidden_size):
    super().__init__()
    # A shared bias would cancel in the softmax. Start at uniform pooling.
    with torch.random.fork_rng(devices=[]):
      self.score = nn.Linear(hidden_size, 1, bias=False)
    nn.init.zeros_(self.score.weight)

  def forward(self, hidden_states, attention_mask):
    """Pool [batch, tokens, hidden] into [batch, hidden], excluding padding."""
    if hidden_states.ndim != 3 or attention_mask.shape != hidden_states.shape[:2]:
      raise ValueError("attention_mask must match the batch and token dimensions")
    valid = attention_mask.bool()
    scores = self.score(hidden_states).squeeze(-1).float()
    scores = scores.masked_fill(~valid, torch.finfo(scores.dtype).min)
    # The second mask also makes the output zero for an entirely padded row.
    weights = scores.softmax(dim=1).masked_fill(~valid, 0.0)
    return (hidden_states * weights.to(hidden_states.dtype).unsqueeze(-1)).sum(dim=1)
