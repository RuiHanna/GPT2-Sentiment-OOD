"""Offline checks for sentiment pooling and the last-token control."""
import math
import tempfile
import unittest

import torch
from transformers import GPT2Config, GPT2Model

from classifier import GPT2SentimentClassifier
from config import load_experiment
from modules.attention_pooling import AttentionPooling


class AttentionPoolingTests(unittest.TestCase):
  def setUp(self):
    self.pool = AttentionPooling(2)
    with torch.no_grad():
      self.pool.score.weight.copy_(torch.tensor([[1., 0.]]))

  def test_weights_normalized_over_valid_tokens_only(self):
    # Scores 0 and log(3) give weights 1/4 and 3/4.
    states = torch.tensor([[[0., 2.], [100., 80.], [math.log(3), 6.]],
                           [[7., 3.], [2., 4.], [8., 5.]]])
    mask = torch.tensor([[1, 0, 1], [0, 1, 0]])
    expected = torch.tensor([[0.75 * math.log(3), 5.], [2., 4.]])
    torch.testing.assert_close(self.pool(states, mask), expected)
    states[~mask.bool()] = -1000.
    torch.testing.assert_close(self.pool(states, mask.bool()), expected)

  def test_padding_has_zero_gradient_and_empty_rows_are_finite(self):
    states = torch.tensor([[[0., 1.], [1., 3.], [9., 6.]],
                           [[2., 3.], [1., 4.], [5., 7.]]], requires_grad=True)
    mask = torch.tensor([[1, 1, 0], [0, 0, 0]], dtype=torch.bool)
    pooled = self.pool(states, mask)
    torch.testing.assert_close(pooled[1], torch.zeros(2))
    pooled[:, 1].sum().backward()
    grad = self.pool.score.weight.grad
    self.assertTrue(torch.isfinite(grad).all())
    self.assertGreater(grad.abs().sum().item(), 0)
    self.assertGreater(states.grad[mask].abs().sum().item(), 0)
    self.assertEqual(states.grad[~mask].abs().sum().item(), 0)

  def test_cpu_mixed_precision_with_large_scores(self):
    states = torch.tensor([[[1000., 2.], [1000., 6.], [9000., 8.]]])
    with torch.autocast('cpu', dtype=torch.bfloat16):
      result = self.pool(states, torch.tensor([[1, 1, 0]]))
    torch.testing.assert_close(result.float(), torch.tensor([[1000., 4.]]))

  @torch.no_grad()
  def test_pooling_switch_preserves_features_and_initialization(self):
    args = load_experiment()
    args.device = 'cpu'
    args.classifier = 'linear'
    args.loss = 'ce'
    args.use_rdrop = False
    args.max_length = 8
    cfg = GPT2Config(vocab_size=7, n_positions=8, n_embd=12, n_head=2, n_layer=1)
    with tempfile.TemporaryDirectory() as directory, torch.random.fork_rng(devices=[]):
      GPT2Model(cfg).save_pretrained(directory, safe_serialization=False)
      args.pretrained = directory
      args.pooling = 'last_token'
      torch.random.default_generator.manual_seed(args.seed)
      baseline = GPT2SentimentClassifier(args).eval()
      rng = torch.get_rng_state()
      args.pooling = 'attention'
      torch.random.default_generator.manual_seed(args.seed)
      attention = GPT2SentimentClassifier(args).eval()
      self.assertTrue(torch.equal(rng, torch.get_rng_state()))

    self.assertIsNone(baseline.pooling)
    self.assertIsInstance(attention.pooling, AttentionPooling)
    for name in ('gpt', 'classifier'):
      torch.testing.assert_close(getattr(attention, name).state_dict(),
                                 getattr(baseline, name).state_dict(), atol=0, rtol=0)
    ids = torch.tensor([[1, 2, 3], [4, 5, 0]])
    mask = torch.tensor([[1, 1, 1], [1, 1, 0]])
    control = baseline(ids, mask, return_features=True)
    result = attention(ids, mask, return_features=True)
    for key in ('last_hidden_state', 'last_token'):
      torch.testing.assert_close(result[key], control[key])
    torch.testing.assert_close(control['logits'], baseline.classifier(control['last_token']))
    pooled = attention.pooling(result['last_hidden_state'], mask)
    # The zero-initialized scoring vector starts from the mean of valid tokens.
    valid = mask.unsqueeze(-1)
    expected = (result['last_hidden_state'] * valid).sum(1) / valid.sum(1)
    torch.testing.assert_close(pooled, expected)
    torch.testing.assert_close(result['logits'], attention.classifier(pooled))
