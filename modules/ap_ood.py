"""Dot-product AP-OOD pooling and scoring (Hofmann et al., 2026)."""

import math

import torch
from torch import nn


class APOOD(nn.Module):
  def __init__(self, hidden_size, num_heads, num_queries, beta):
    super().__init__()
    self.beta = beta
    self.queries = nn.Parameter(torch.randn(num_heads, num_queries, hidden_size) / math.sqrt(hidden_size))
    self.register_buffer('reference', torch.zeros(num_heads))
    self.register_buffer('log_mass', torch.full((num_heads,), -torch.inf))

  def pool(self, tokens, mask):
    # Each head normalizes jointly over token and query positions (Eq. 14).
    similarities = torch.einsum('bld,hqd->bhlq', tokens.float(), self.queries)
    valid = mask.bool()[:, None, :, None]
    similarities = similarities.masked_fill(~valid, 0.0).flatten(2)
    valid = valid.expand(-1, 1, -1, self.queries.size(1)).flatten(2)
    logits = (self.beta * similarities).masked_fill(~valid, torch.finfo(similarities.dtype).min)
    pooled = (logits.softmax(dim=-1) * similarities).sum(dim=-1)
    mass = logits.logsumexp(dim=-1).masked_fill(~mask.bool().any(dim=1, keepdim=True), -torch.inf)
    return pooled, mass

  @staticmethod
  def batch_reference(pooled, mass):
    # Weight sequence-level statistics by their attention partition functions.
    return (mass.softmax(dim=0) * pooled).sum(dim=0), mass.logsumexp(dim=0)

  @torch.no_grad()
  def update_reference(self, tokens, mask):
    batch, mass = self.batch_reference(*self.pool(tokens, mask))
    weight = (mass - self.log_mass).sigmoid()
    self.reference.lerp_(batch, weight)
    self.log_mass.copy_(torch.logaddexp(self.log_mass, mass))

  def training_objective(self, tokens, mask, aux=None, aux_weight=1.0):
    pooled, mass = self.pool(tokens, mask)
    reference, _ = self.batch_reference(pooled, mass)
    id_distances = (pooled - reference).square().sum(dim=-1)
    if aux is None:
      log_norm = self.queries.square().sum(dim=(1, 2)).clamp_min(1e-12).log()
      return id_distances.mean() - log_norm.sum()
    aux_pooled, _ = self.pool(*aux)
    aux_distances = (aux_pooled - reference).square().sum(dim=-1)
    # Eq. 15 with p(ID) = exp(-distance). expm1 avoids cancellation near zero.
    aux_loss = -(-torch.expm1(-aux_distances)).clamp_min(1e-12).log()
    return (id_distances.sum() + aux_weight * aux_loss.sum()) / (len(pooled) + len(aux_pooled))

  def forward(self, tokens, mask):
    pooled, _ = self.pool(tokens, mask)
    distance = (pooled - self.reference).square().sum(dim=-1)
    return distance.masked_fill(~mask.bool().any(dim=-1), torch.inf)
