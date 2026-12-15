"""Offline integration checks. No SST examples or pretrained files are required."""
import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from transformers import GPT2Config, GPT2Model

import classifier
from config import load_experiment


class ClassifierTests(unittest.TestCase):
  def setUp(self):
    tmp = tempfile.TemporaryDirectory()
    self.addCleanup(tmp.cleanup)
    self.directory = Path(tmp.name)
    self.args = load_experiment()
    self.args.pretrained = self.args.output = tmp.name
    self.args.device = 'cpu'
    self.args.classifier = 'linear'
    self.args.pooling = 'attention'
    self.args.max_length = 8
    cfg = GPT2Config(vocab_size=3, n_positions=8, n_embd=12, n_head=2, n_layer=1)
    GPT2Model(cfg).save_pretrained(tmp.name, safe_serialization=False)
    (self.directory / 'vocab.json').write_text('{"a":0,"b":1,"<|endoftext|>":2}', encoding='utf-8')
    (self.directory / 'merges.txt').write_text('#version: 0.2\n', encoding='utf-8')

  def test_frozen_backbone_and_features(self):
    self.args.fine_tune_mode = 'last-linear-layer'
    model = classifier.GPT2SentimentClassifier(self.args).train()
    self.assertFalse(model.gpt.training)
    ids = torch.tensor([[0, 1, 2], [1, 1, 0]])
    mask = torch.tensor([[1, 1, 0], [1, 1, 1]])
    result = model(ids, mask, return_features=True)
    self.assertEqual(result['logits'].shape, (2, 5))
    torch.testing.assert_close(result['last_token'], result['last_hidden_state'][[0, 1], [1, 2]])
    result['logits'].sum().backward()
    self.assertTrue(all(p.grad is None for p in model.gpt.parameters()))
    self.assertIsNotNone(model.classifier.weight.grad)

  def test_mlp_width_dropout_and_gradients(self):
    args = self.args
    args.classifier = 'mlp'
    args.mlp_hidden_size = 7
    args.dropout = 0.25
    model = classifier.GPT2SentimentClassifier(args).train()
    head = model.classifier
    self.assertIsInstance(head, torch.nn.Sequential)
    self.assertEqual([type(layer) for layer in head], [torch.nn.Linear, torch.nn.GELU, torch.nn.Linear])
    self.assertEqual(head[0].weight.shape, (7, 12))
    self.assertEqual(head[2].weight.shape, (5, 7))
    self.assertEqual(model.dropout.p, args.dropout)

    ids = torch.tensor([[0, 1, 2], [1, 1, 0]])
    mask = torch.tensor([[1, 1, 0], [1, 1, 1]])
    calls = []
    hook = model.dropout.register_forward_hook(lambda _, inputs, out: calls.append((inputs[0], out)))
    self.addCleanup(hook.remove)
    result = model(ids, mask, return_features=True)
    self.assertEqual(len(calls), 1)
    pooled = model.pooling(result['last_hidden_state'], mask)
    torch.testing.assert_close(calls[0][0], pooled)
    torch.testing.assert_close(result['logits'], head(calls[0][1]))
    loss = torch.nn.functional.cross_entropy(result['logits'], torch.tensor([0, 4]))
    loss.backward()
    for layer in (head[0], head[2], model.pooling.score):
      grad = layer.weight.grad
      self.assertIsNotNone(grad)
      self.assertTrue(torch.isfinite(grad).all())
      self.assertGreater(grad.abs().sum().item(), 0)

  def test_mlp_switch_preserves_backbone_pooling_and_rng(self):
    args = self.args
    with torch.random.fork_rng(devices=[]):
      torch.random.default_generator.manual_seed(args.seed)
      linear = classifier.GPT2SentimentClassifier(args)
      rng = torch.get_rng_state()
      args.classifier = 'mlp'
      args.mlp_hidden_size = 7
      torch.random.default_generator.manual_seed(args.seed)
      mlp = classifier.GPT2SentimentClassifier(args)
      self.assertTrue(torch.equal(torch.get_rng_state(), rng))
    for name in ('gpt', 'pooling'):
      torch.testing.assert_close(getattr(mlp, name).state_dict(), getattr(linear, name).state_dict(),
                                 rtol=0, atol=0)

  def test_existing_run_is_preserved_before_logs_are_opened(self):
    args = self.args
    for name in (args.metrics, args.log, args.checkpoint):
      with self.subTest(name=name):
        path = self.directory / name
        path.write_bytes(b"existing run")
        with self.assertRaises(FileExistsError):
          classifier.train(args)
        self.assertEqual(path.read_bytes(), b"existing run")
        path.unlink()

  @patch.object(classifier, 'TQDM_DISABLE', True)
  def test_best_checkpoint_uses_dev_accuracy(self):
    args = self.args
    args.train = args.dev = str(self.directory / 'labeled.tsv')
    rows = [f"X{i}\ta\t{i}\n" for i in range(5)]
    Path(args.train).write_text("id\tsentence\tsentiment\n" + ''.join(rows), encoding='utf-8')
    args.epochs, args.batch_size, args.gradient_accumulation_steps = 3, 5, 1
    # Dev accuracy peaks in epoch 2 even though dev loss and F1 improve in epoch 3.
    scores = [(0.6, 0.5, 1.3), (0.4, 0.3, 1.4),
              (0.8, 0.7, 1.1), (0.6, 0.4, 1.2),
              (1.0, 1.0, 0.6), (0.4, 0.5, 1.0)]
    with patch.object(classifier, 'model_eval', side_effect=scores):
      classifier.train(args)
    saved = torch.load(self.directory / args.checkpoint, weights_only=True)
    self.assertEqual(saved['epoch'], 2)
    self.assertEqual(saved['metrics']['dev_accuracy'], 0.6)
    self.assertEqual(saved['metrics']['optimizer_steps'], 2)

  @patch.object(classifier, 'TQDM_DISABLE', True)
  def test_partial_accumulation_and_prediction(self):
    args = self.args
    args.epochs, args.batch_size, args.gradient_accumulation_steps = 1, 2, 2
    args.fine_tune_mode = 'full-model'
    args.classifier = 'mlp'
    args.mlp_hidden_size = 7
    args.train = args.dev = str(self.directory / 'labeled.tsv')
    args.test = str(self.directory / 'unlabeled.tsv')
    rows = [f"X{i}\t{'ab' * (i+1)}\t{i}\n" for i in range(5)]
    Path(args.train).write_text("id\tsentence\tsentiment\n" + ''.join(rows), encoding='utf-8')
    # No test file exists during training.
    classifier.train(args)
    saved = torch.load(self.directory / args.checkpoint, weights_only=True)
    self.assertEqual(saved['epoch'], 1)
    self.assertEqual(saved['args']['classifier'], 'mlp')
    self.assertEqual(saved['args']['mlp_hidden_size'], 7)
    self.assertEqual(saved['model']['classifier.0.weight'].shape, (7, 12))
    self.assertEqual(saved['model']['classifier.2.weight'].shape, (5, 7))
    self.assertIn('Training complete', (self.directory / args.log).read_text(encoding='utf-8'))
    with (self.directory / args.metrics).open(encoding='utf-8') as stream:
      rows = list(csv.DictReader(stream))
    self.assertEqual(len(rows), 1)
    for split in ('train', 'dev'):
      for metric in ('loss', 'accuracy', 'macro_f1'):
        key = f'{split}_{metric}'
        self.assertEqual(float(rows[0][key]), saved['metrics'][key])
    self.assertEqual(saved['metrics']['optimizer_steps'], 2)
    self.assertTrue(all(state['step'] == 2 for state in saved['optim']['state'].values()))
    Path(args.test).write_text("id\tsentence\nTestA\ta\nTestB\tba\n", encoding='utf-8')
    classifier.test(args)
    with (self.directory / args.test_out).open(encoding='utf-8') as stream:
      predictions = list(csv.DictReader(stream, delimiter='\t'))
    self.assertEqual([row['id'] for row in predictions], ['TestA', 'TestB'])
    self.assertTrue(all(int(row['Predicted_Sentiment']) in range(5) for row in predictions))
