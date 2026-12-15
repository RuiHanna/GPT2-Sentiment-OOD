"""R-Drop consistency loss for categorical and cumulative ordinal predictions."""

import torch


def symmetric_kl(first, second, loss_type):
  """Average the two KL directions per sample, summing over CORAL thresholds."""
  if first.shape != second.shape:
    raise ValueError("R-Drop requires matching logit shapes")
  # Keep the KL in at least float32 under autocast. Both passes receive gradients.
  if first.dtype in (torch.float16, torch.bfloat16):
    first = first.float()
  if second.dtype in (torch.float16, torch.bfloat16):
    second = second.float()

  if loss_type == 'coral':
    # For Bernoulli logits a,b the sum of KLs is (sigmoid(a)-sigmoid(b))*(a-b).
    # Use complementary probabilities in the upper tail to avoid rounding to one.
    delta = torch.where((first > 0) & (second > 0),
                        (-second).sigmoid() - (-first).sigmoid(),
                        first.sigmoid() - second.sigmoid())
    terms = delta * (first - second)
  elif loss_type == 'ce':
    log_p = first.log_softmax(dim=-1)
    log_q = second.log_softmax(dim=-1)
    terms = (log_p.exp() - log_q.exp()) * (log_p - log_q)
  else:
    raise ValueError(f"Unknown loss: {loss_type}")
  return 0.5 * terms.sum(dim=-1)
