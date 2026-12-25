"""Low-rank adapters for the GPT-2 attention projections."""

import math

from torch import nn
from torch.nn import functional as F


class LoRALinear(nn.Module):
  """Keep the original projection and learn a scaled low-rank update."""

  def __init__(self, linear, rank, alpha, dropout):
    super().__init__()
    self.weight = linear.weight.requires_grad_(False)
    self.bias = linear.bias
    if self.bias is not None:
      self.bias.requires_grad_(False)
    self.scale = alpha / rank
    self.dropout = nn.Dropout(dropout)
    self.lora_a = nn.Parameter(self.weight.new_empty((rank, linear.in_features)))
    self.lora_b = nn.Parameter(self.weight.new_zeros((linear.out_features, rank)))
    nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

  def forward(self, inputs):
    base = F.linear(inputs, self.weight, self.bias)
    update = F.linear(F.linear(self.dropout(inputs), self.lora_a), self.lora_b)
    return base + self.scale * update


def load_with_new_adapters(model, state):
  """Load dense weights into a LoRA model, leaving its zero-update adapters in place."""
  adapter_keys = {name for name, _ in model.named_parameters() if name.endswith(('.lora_a', '.lora_b'))}
  if not adapter_keys or adapter_keys.intersection(state):
    model.load_state_dict(state)
    return
  missing, unexpected = model.load_state_dict(state, strict=False)
  if set(missing) != adapter_keys or unexpected:
    raise RuntimeError(f"Incompatible checkpoint for LoRA initialization: "
                       f"missing={sorted(set(missing) - adapter_keys)}, unexpected={unexpected}")
