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
    self.assertTrue(all(state['step'] == 2 for state in saved['optim']['state'].values()))
    Path(args.test).write_text("id\tsentence\nTestA\ta\nTestB\tba\n", encoding='utf-8')
    classifier.test(args)
    with (self.directory / args.test_out).open(encoding='utf-8') as stream:
      predictions = list(csv.DictReader(stream, delimiter='\t'))
    self.assertEqual([row['id'] for row in predictions], ['TestA', 'TestB'])
    self.assertTrue(all(int(row['Predicted_Sentiment']) in range(5) for row in predictions))
