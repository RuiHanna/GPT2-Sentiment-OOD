"""Offline checks with a small, randomly initialized GPT-2 checkpoint."""
import tempfile
import unittest

import torch
from transformers import GPT2Config as ReferenceConfig, GPT2Model as ReferenceGPT2

from models.gpt2 import GPT2Model


class GPT2Tests(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    torch.manual_seed(123)
    config = ReferenceConfig(vocab_size=37, n_positions=16, n_embd=24, n_head=3,
                             n_layer=2, n_inner=70)
    cls.reference = ReferenceGPT2(config).eval()
    with tempfile.TemporaryDirectory() as directory:
      cls.reference.save_pretrained(directory, safe_serialization=False)
      cls.model = GPT2Model.from_pretrained(directory, local_files_only=True)
    cls.ids = torch.tensor([[0, 2, 3, 4, 5], [1, 2, 3, 4, 5], [2, 3, 4, 5, 6]])
    cls.mask = torch.tensor([[1, 1, 1, 0, 0], [0, 0, 1, 1, 1], [1, 0, 1, 1, 0]])

  @torch.no_grad()
  def test_hidden_states_and_tied_logits(self):
    outputs = self.model(self.ids, self.mask)
    expected = self.reference(self.ids, attention_mask=self.mask).last_hidden_state
    valid = self.mask.bool()
    torch.testing.assert_close(outputs['last_hidden_state'][valid], expected[valid])
    last = expected[torch.arange(3), [2, 4, 3]]
    torch.testing.assert_close(outputs['last_token'], last)
    torch.testing.assert_close(self.model.hidden_state_to_token(outputs['last_token']),
                               last @ self.reference.wte.weight.T)

  @torch.no_grad()
  def test_future_and_padding_do_not_leak(self):
    changed = self.ids.clone()
    changed[0, 2:] += 7
    changed[~self.mask.bool()] += 11
    original = self.model(self.ids, self.mask)['last_hidden_state']
    actual = self.model(changed, self.mask)['last_hidden_state']
    compare = self.mask.bool()
    compare[0, 2] = False
    torch.testing.assert_close(actual[compare], original[compare])

  def test_checkpointed_backward(self):
    self.model.train()
    self.model.config.gradient_checkpointing = True
    try:
      self.model(self.ids, self.mask)['last_token'][:, 0].sum().backward()
      for param in self.model.parameters():
        self.assertIsNotNone(param.grad)
        self.assertTrue(torch.isfinite(param.grad).all())
      self.assertTrue(self.model.word_embedding.weight.grad[0].abs().sum() > 0)
    finally:
      self.model.zero_grad(set_to_none=True)
      self.model.config.gradient_checkpointing = False
      self.model.eval()


if __name__ == '__main__':
  unittest.main()
