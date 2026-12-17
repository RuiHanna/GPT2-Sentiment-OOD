"""Heinsen (2022), Algorithm 1, with shared token transforms and a pooling readout."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class HeinsenRouting(nn.Module):
  def __init__(self, hidden_size, num_capsules, capsule_dim, iterations):
    super().__init__()
    self.num_capsules = num_capsules
    self.iterations = iterations
    self.activation = nn.Linear(hidden_size, 1)
    self.vote = nn.Parameter(torch.empty(num_capsules, capsule_dim, hidden_size))
    self.predict_input = nn.Parameter(torch.empty(num_capsules, hidden_size, capsule_dim))
    nn.init.uniform_(self.vote, -1 / math.sqrt(hidden_size), 1 / math.sqrt(hidden_size))
    nn.init.uniform_(self.predict_input, -1 / math.sqrt(capsule_dim), 1 / math.sqrt(capsule_dim))
    self.use_benefit = nn.Parameter(torch.ones(num_capsules))
    self.ignore_cost = nn.Parameter(torch.full((num_capsules,), 0.1))
    self.readout = nn.Linear(num_capsules * capsule_dim, hidden_size, bias=False)

  def forward(self, hidden_states, attention_mask):
    if hidden_states.ndim != 3 or attention_mask.shape != hidden_states.shape[:2]:
      raise ValueError('attention_mask must match the batch and token dimensions')
    valid = attention_mask.bool().unsqueeze(-1)
    # Keep routing contractions and the iterative softmax in FP32 under AMP.
    with torch.autocast(device_type=hidden_states.device.type, enabled=False):
      tokens = hidden_states.float().masked_fill(~valid, 0.0)
      activation = self.activation(tokens).sigmoid().masked_fill(~valid, 0.0)
      routing = tokens.new_full((*tokens.shape[:2], self.num_capsules), 1 / self.num_capsules)
      for step in range(self.iterations):
        if step:
          predicted = torch.einsum('bnc,nhc->bnh', capsules, self.predict_input)
          similarity = torch.einsum('bth,bnh->btn', F.normalize(tokens, dim=-1),
                                    F.normalize(predicted, dim=-1))
          routing = (similarity * math.sqrt(tokens.size(-1))).softmax(dim=-1)
        used = activation * routing
        ignored = activation - used
        credit = self.use_benefit * used - self.ignore_cost * ignored
        # Contract over tokens before applying the shared vote transform.
        weighted_tokens = torch.einsum('btn,bth->bnh', credit, tokens)
        capsules = torch.einsum('bnh,nch->bnc', weighted_tokens, self.vote)
      capsules = capsules / valid.sum(dim=1).unsqueeze(-1).clamp_min(1)
    return self.readout(capsules.flatten(1))
