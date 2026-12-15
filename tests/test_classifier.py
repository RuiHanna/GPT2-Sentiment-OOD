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
    args.train = args.dev = str(self.directory / 'labeled.tsv')
    args.test = str(self.directory / 'unlabeled.tsv')
    rows = [f"X{i}\t{'ab' * (i+1)}\t{i}\n" for i in range(5)]
    Path(args.train).write_text("id\tsentence\tsentiment\n" + ''.join(rows), encoding='utf-8')
    # No test file exists during training.
    classifier.train(args)
    saved = torch.load(self.directory / args.checkpoint, weights_only=True)
    self.assertEqual(saved['epoch'], 1)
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
