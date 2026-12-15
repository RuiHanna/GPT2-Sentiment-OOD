"""CPU-only tests with synthetic logits and no pretrained files."""
from functools import partial
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, mock_open, patch

import torch
from torch.distributions import Bernoulli, Categorical, kl_divergence
import yaml

from classifier import GPT2SentimentClassifier, training_loss
from config import load_experiment
from modules.rdrop import symmetric_kl


def reference_kl(first, second, loss_type):
  distribution = Bernoulli if loss_type == 'coral' else Categorical
  p, q = distribution(logits=first), distribution(logits=second)
  average = (kl_divergence(p, q) + kl_divergence(q, p)) / 2
  return average.sum(-1) if loss_type == 'coral' else average


class RDropTests(unittest.TestCase):
  def setUp(self):
    self.first = torch.tensor([[2., 1., 0., -1., -2.], [1., 0., -1., -2., -3.]])
    self.second = torch.tensor([[1., 0., -1., -2., -3.], [3., 2., 0., -1., -2.]])

  def test_symmetric_kl_values_and_gradients(self):
    for loss_type, width in (('coral', 4), ('ce', 5)):
      with self.subTest(loss_type=loss_type):
        first = self.first[:, :width].clone().requires_grad_()
        second = self.second[:, :width].clone().requires_grad_()
        actual = symmetric_kl(first, second, loss_type)
        expected = reference_kl(first, second, loss_type)
        self.assertEqual(actual.shape, (2,))
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(symmetric_kl(second, first, loss_type), actual)
        torch.testing.assert_close(symmetric_kl(first, first, loss_type), torch.zeros_like(actual))
        # A uniform logit shift changes Bernoulli probabilities but cancels in softmax.
        if loss_type == 'coral':
          self.assertGreater(actual[0].item(), 0)
        else:
          self.assertAlmostEqual(actual[0].item(), 0, places=6)
        actual_grads = torch.autograd.grad(actual.sum(), (first, second))
        reference_grads = torch.autograd.grad(expected.sum(), (first, second))
        for grad, reference in zip(actual_grads, reference_grads):
          torch.testing.assert_close(grad, reference)
          self.assertGreater(grad.abs().sum().item(), 0)

  def test_extreme_logits_stay_finite(self):
    for loss_type, width in (('coral', 4), ('ce', 5)):
      with self.subTest(loss_type=loss_type):
        # A half-precision subtraction of these opposing logits would overflow.
        first = torch.linspace(50000., -50000., width).half().unsqueeze(0).requires_grad_()
        second = (-first.detach()).requires_grad_()
        loss = symmetric_kl(first, second, loss_type).sum()
        self.assertEqual(loss.dtype, torch.float32)
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(loss.item(), 0)
        for grad in torch.autograd.grad(loss, (first, second)):
          self.assertTrue(torch.isfinite(grad).all())

  def test_invalid_kl_inputs(self):
    with self.assertRaises(ValueError):
      symmetric_kl(self.first, self.second[:1], 'ce')
    with self.assertRaises(ValueError):
      symmetric_kl(self.first, self.second, 'unknown')

  def test_training_loss_switch_coefficient_and_batch_reduction(self):
    ids = torch.tensor([[0, 1], [2, 3]])
    mask = torch.ones_like(ids)
    labels = torch.tensor([0, 4])
    for loss_type, width in (('coral', 4), ('ce', 5)):
      first, second = self.first[:, :width], self.second[:, :width]
      for enabled, alpha in ((False, 1.), (True, 0.), (True, 2.5)):
        with self.subTest(loss_type=loss_type, enabled=enabled, alpha=alpha):
          args = SimpleNamespace(use_rdrop=enabled, rdrop_alpha=alpha, loss=loss_type)
          model = Mock(side_effect=[first, second])
          model.loss_type = loss_type
          model.compute_loss = partial(GPT2SentimentClassifier.compute_loss, model)
          total, task, kl = training_loss(model, ids, mask, labels, args)
          self.assertEqual(model.call_count, 2 if enabled else 1)
          for invocation in model.call_args_list:
            torch.testing.assert_close(invocation.args, (ids, mask))
          expected_task = model.compute_loss(first, labels, reduction='sum')
          if enabled:
            expected_task = (expected_task + model.compute_loss(second, labels, reduction='sum')) / 2
            expected_kl = reference_kl(first, second, loss_type).sum()
            torch.testing.assert_close(kl, expected_kl)
            torch.testing.assert_close(total, expected_task + alpha * expected_kl)
          else:
            self.assertIsNone(kl)
            torch.testing.assert_close(total, expected_task)
          torch.testing.assert_close(task, expected_task)

  def test_rdrop_configuration(self):
    path = Path(__file__).resolve().parents[1] / 'configs' / 'experiment.yaml'
    config = yaml.safe_load(path.read_text(encoding='utf-8'))
    for flag, alpha in ((True, 0.), (True, 2.5), (False, 1)):
      config['model'].update(use_rdrop=flag, rdrop_alpha=alpha)
      with patch('builtins.open', mock_open(read_data=yaml.safe_dump(config))):
        args = load_experiment()
      self.assertIs(args.use_rdrop, flag)
      self.assertEqual(args.rdrop_alpha, alpha)
    for flag, alpha in (('false', 1.), (1, 1.), (True, -1.), (True, float('inf')),
                        (True, float('nan')), (True, '0.1'), (True, False)):
      with self.subTest(flag=flag, alpha=alpha):
        config['model'].update(use_rdrop=flag, rdrop_alpha=alpha)
        with patch('builtins.open', mock_open(read_data=yaml.safe_dump(config))):
          with self.assertRaises(ValueError):
            load_experiment()
