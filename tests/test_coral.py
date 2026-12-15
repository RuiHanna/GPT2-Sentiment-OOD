"""Offline checks for cumulative ordinal labels, threshold logits and loss."""
import math
import unittest

import torch

from modules.coral import CoralHead, coral_decode, coral_loss, coral_targets


class CoralTests(unittest.TestCase):
  def test_all_five_levels_and_exact_threshold_ties(self):
    labels = torch.arange(5)
    targets = coral_targets(labels, 5)
    expected = torch.tensor([[0., 0., 0., 0.],
                             [1., 0., 0., 0.],
                             [1., 1., 0., 0.],
                             [1., 1., 1., 0.],
                             [1., 1., 1., 1.]])
    self.assertTrue(targets.is_floating_point())
    torch.testing.assert_close(targets.float(), expected)
    torch.testing.assert_close(coral_decode(targets * 2 - 1), labels)
    # For level k, exactly k scores are positive. A score of zero does not count.
    logits = labels[:, None].float() - torch.arange(4)
    torch.testing.assert_close(coral_decode(logits), labels)

  def test_thresholds_share_a_single_score(self):
    head = CoralHead(3, 5)
    self.assertIsInstance(head.score, torch.nn.Linear)
    self.assertIsNone(head.score.bias)
    self.assertEqual(head.score.weight.shape, (1, 3))
    self.assertIsInstance(head.bias, torch.nn.Parameter)
    self.assertEqual(head.bias.numel(), 4)
    self.assertTrue((head.bias[:-1] >= head.bias[1:]).all())
    # Simulate a weight update that would make two thresholds cross.
    with torch.no_grad():
      head.bias.copy_(torch.tensor([2., -1., 1., -2.]))
    states = torch.tensor([[-1., 0., 3.], [1., 2., 0.], [0., 0., 0.]])
    logits = head(states)
    self.assertEqual(logits.shape, (3, 4))
    self.assertTrue((logits[:, :-1] >= logits[:, 1:]).all())
    torch.testing.assert_close(logits[-1], torch.tensor([2., 1., -1., -2.]))
    torch.testing.assert_close(logits - logits[-1], head.score(states).expand_as(logits))
    coral_loss(logits, torch.tensor([0, 2, 4])).backward()
    for param in (head.score.weight, head.bias):
      self.assertIsNotNone(param.grad)
      self.assertTrue(torch.isfinite(param.grad).all())
      self.assertGreater(param.grad.abs().sum().item(), 0)

  def test_loss_sums_thresholds_and_averages_examples(self):
    labels = torch.tensor([0, 3, 4])
    logits = torch.zeros(3, 4)
    torch.testing.assert_close(coral_loss(logits, labels, reduction='none'), torch.full((3,), 4 * math.log(2)))
    self.assertAlmostEqual(coral_loss(logits, labels).item(), 4 * math.log(2), places=5)
    self.assertAlmostEqual(coral_loss(logits, labels, reduction='sum').item(), 12 * math.log(2), places=5)

  def test_extreme_logits_have_stable_loss_and_gradients(self):
    logits = torch.tensor([[10000., 2., 0., -10000.],
                           [10000., 0., -2., -10000.]], requires_grad=True)
    labels = torch.tensor([0, 4])
    loss = coral_loss(logits, labels)
    # Two intentionally wrong extreme scores keep the expected loss large.
    expected = 10000. + math.log1p(math.exp(2.)) + math.log(2.)
    self.assertAlmostEqual(loss.item(), expected, places=2)
    loss.backward()
    expected_grad = (logits.detach().sigmoid() - torch.tensor([[0.] * 4, [1.] * 4])) / 2
    torch.testing.assert_close(logits.grad, expected_grad)
