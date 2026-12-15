"""Rank-consistent cumulative logits and loss for ordered sentiment classes."""
import torch
from torch import nn
from torch.nn import functional as F


class CoralHead(nn.Module):
  """A shared score and ordered biases for P(Y > k), k = 0, ..., K-2."""

  def __init__(self, input_size, num_labels):
    super().__init__()
    if num_labels < 2:
      raise ValueError("CORAL needs at least two ordered labels")
    self.score = nn.Linear(input_size, 1, bias=False)
    # At score zero, give each class the same initial probability.
    cumulative = torch.arange(num_labels - 1, 0, -1, dtype=torch.float32) / num_labels
    self.bias = nn.Parameter(torch.logit(cumulative))

  def forward(self, features):
    # Ordering the shared offsets prevents crossings even during optimization.
    offsets = self.bias.sort(descending=True).values
    return self.score(features) + offsets


def coral_targets(labels, num_labels):
  """Encode e.g. grade 2 of 0..4 as [1, 1, 0, 0]."""
  thresholds = torch.arange(num_labels - 1, device=labels.device)
  return (labels.unsqueeze(-1) > thresholds).float()


def coral_loss(logits, labels, reduction='mean'):
  """Sum the binary losses over thresholds, then reduce over examples."""
  levels = coral_targets(labels, logits.size(-1) + 1)
  per_example = F.binary_cross_entropy_with_logits(logits, levels, reduction='none').sum(dim=-1)
  if reduction == 'none':
    return per_example
  if reduction == 'sum':
    return per_example.sum()
  if reduction == 'mean':
    return per_example.mean()
  raise ValueError(f"Unknown reduction: {reduction}")


def coral_decode(logits):
  """Count thresholds whose predicted probability strictly exceeds 0.5."""
  return (logits > 0).sum(dim=-1)
