"""Offline integration checks. No SST examples or pretrained files are required."""
import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import yaml
from torch.utils.checkpoint import checkpoint
from transformers import GPT2Config, GPT2Model

import classifier
import neutral_cascade
from config import load_experiment
from modules.coral import CoralHead, coral_decode, coral_loss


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
    self.args.loss = 'ce'
    self.args.use_rdrop = False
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

  def test_lora_warm_start_and_checkpoint_round_trip(self):
    args = self.args
    args.num_labels = 2
    args.freeze_pooling = True
    args.gradient_checkpointing = True
    args.lora_rank, args.lora_alpha, args.lora_dropout = 2, 4, 0.1
    dense = classifier.GPT2SentimentClassifier(args).eval()
    optimizer = classifier.AdamW(dense.parameters())
    classifier.save_model(dense, optimizer, args, {'epoch': 0}, filename='dense.pt')
    args.fine_tune_mode = 'lora'
    model = classifier.load_sentiment_checkpoint(
      args, torch.device('cpu'), checkpoint_path=self.directory / 'dense.pt', initialize_lora=True)
    ids = torch.tensor([[0, 1, 2], [1, 1, 0]])
    mask = torch.tensor([[1, 1, 0], [1, 1, 1]])
    torch.testing.assert_close(model(ids, mask), dense(ids, mask), atol=0, rtol=0)
    trainable = {name for name, p in model.named_parameters() if p.requires_grad}
    self.assertEqual(trainable, {'classifier.weight', 'classifier.bias'} | {
      f'gpt.gpt_layers.0.self_attention.{name}.{parameter}'
      for name in ('query', 'value') for parameter in ('lora_a', 'lora_b')
    })

    model.train()
    attention = model.gpt.gpt_layers[0].self_attention
    self.assertFalse(attention.dropout.training)
    self.assertTrue(attention.query.dropout.training)
    with patch('models.gpt2.checkpoint', wraps=checkpoint) as checkpointed:
      loss = model.compute_loss(model(ids, mask), torch.tensor([0, 1]))
    checkpointed.assert_called_once()
    loss.backward()
    self.assertIsNone(attention.query.weight.grad)
    self.assertTrue(torch.count_nonzero(attention.query.lora_b.grad).item())
    optimizer = classifier.AdamW(p for p in model.parameters() if p.requires_grad)
    optimizer.step()
    classifier.save_model(model, optimizer, args, {'epoch': 1})
    restored = classifier.load_sentiment_checkpoint(args, torch.device('cpu'))
    torch.testing.assert_close(restored(ids, mask), model.eval()(ids, mask), atol=0, rtol=0)

  @patch.object(classifier, 'TQDM_DISABLE', True)
  def test_neutral_lora_trains_from_a_dense_sentiment_checkpoint(self):
    args = self.args
    dense = classifier.GPT2SentimentClassifier(args)
    with torch.no_grad():
      dense.pooling.score.weight.fill_(0.125)
    classifier.save_model(dense, classifier.AdamW(dense.parameters()), args, {'epoch': 1})
    labeled = self.directory / 'sst.tsv'
    labeled.write_text("id\tsentence\tsentiment\n" + ''.join(
      f"X{i}\t{'ab' * (i+1)}\t{i}\n" for i in range(5)), encoding='utf-8')
    source = self.directory / 'source.yaml'
    defaults = yaml.safe_load((Path(__file__).resolve().parents[1] / 'configs' / 'experiment.yaml').read_text())
    defaults['paths'].pop('pretrained_by_size', None)
    defaults['paths'].update(pretrained=args.pretrained, output=args.output)
    defaults['model'].update(classifier='linear', pooling='attention', loss='ce', use_rdrop=False, max_length=8)
    defaults['training'].update(device='cpu', batch_size=5, eval_batch_size=5)
    source.write_text(yaml.safe_dump(defaults), encoding='utf-8')
    cascade = self.directory / 'cascade.yaml'
    cascade.write_text(yaml.safe_dump({
      'sentiment_config': str(source), 'output': str(self.directory / 'cascade'),
      'neutral': {'train': str(labeled), 'dev': str(labeled), 'epochs': 1, 'classifier': 'linear',
                  'fine_tune_mode': 'lora', 'lora_rank': 2, 'freeze_pooling': True},
    }), encoding='utf-8')
    config = neutral_cascade.load_config(cascade)
    neutral_cascade.train_neutral(config)
    saved = torch.load(Path(config.neutral.output) / 'best.pt', weights_only=True)
    self.assertEqual(saved['args']['num_labels'], 2)
    self.assertEqual(saved['args']['fine_tune_mode'], 'lora')
    torch.testing.assert_close(saved['model']['pooling.score.weight'], dense.pooling.score.weight)

  def test_partial_fine_tuning_only_updates_selected_modules(self):
    args = self.args
    args.fine_tune_mode = 'last-n-layers'
    args.trainable_last_n_layers = 2
    args.gradient_checkpointing = True
    config = GPT2Config(vocab_size=3, n_positions=8, n_embd=12, n_head=2, n_layer=3)
    GPT2Model(config).save_pretrained(self.directory, safe_serialization=False)
    model = classifier.GPT2SentimentClassifier(args)
    gpt = model.gpt
    frozen_modules = (gpt.word_embedding, gpt.pos_embedding, gpt.gpt_layers[0])
    trainable_modules = tuple(gpt.gpt_layers[1:]) + (gpt.final_layer_norm, model.pooling, model.classifier)
    frozen_parameters = [p for module in frozen_modules for p in module.parameters()]
    trainable_parameters = [p for module in trainable_modules for p in module.parameters()]
    self.assertTrue(all(not p.requires_grad for p in frozen_parameters))
    self.assertTrue(all(p.requires_grad for p in trainable_parameters))
    model.eval()
    self.assertTrue(all(not module.training for module in model.modules()))
    model.train()
    self.assertFalse(gpt.embed_dropout.training)
    self.assertFalse(gpt.gpt_layers[0].training)
    self.assertTrue(all(module.training for module in trainable_modules))

    frozen_before = [p.detach().clone() for p in frozen_parameters]
    trainable_before = {p: p.detach().clone() for p in trainable_parameters}
    ids = torch.tensor([[0, 1, 2], [1, 1, 0]])
    mask = torch.tensor([[1, 1, 0], [1, 1, 1]])
    with patch('models.gpt2.checkpoint', wraps=checkpoint) as checkpointed:
      logits = model(ids, mask)
    self.assertEqual([call.args[0] for call in checkpointed.call_args_list], list(gpt.gpt_layers[1:]))
    model.compute_loss(logits, torch.tensor([0, 4])).backward()
    optimizer = classifier.AdamW((p for p in model.parameters() if p.requires_grad))
    optimizer.step()
    for parameter, before in zip(frozen_parameters, frozen_before):
      self.assertIsNone(parameter.grad)
      self.assertTrue(torch.equal(parameter, before))
    for module in trainable_modules:
      self.assertTrue(any(not torch.equal(p, trainable_before[p]) for p in module.parameters()))

  def test_ood_epoch_snapshot_can_be_calibrated_separately(self):
    args = self.args
    args.train = str(self.directory / 'train.tsv')
    args.dev = str(self.directory / 'dev.tsv')
    for path, texts in ((args.train, ('aa', 'bb', 'ab')), (args.dev, ('ba', 'bbb'))):
      Path(path).write_text("id\tsentence\tsentiment\n" + ''.join(
          f"{i}\t{text}\t0\n" for i, text in enumerate(texts)), encoding='utf-8')
    model = classifier.GPT2SentimentClassifier(args)
    classifier.save_model(model, classifier.AdamW(model.parameters()), args, {'epoch': 1})
    args.ap_ood.update(enabled=True, output='ap-ood-test', epochs=2, batch_size=3,
                       num_heads=2, num_queries=1)
    classifier.fit_ood(args)

    folder = self.directory / 'ap-ood-test'
    snapshots = sorted(folder.glob('detector-epoch-*.pt'))
    self.assertEqual([p.name for p in snapshots], ['detector-epoch-001.pt', 'detector-epoch-002.pt'])
    self.assertNotIn('threshold', torch.load(snapshots[0], weights_only=True))
    args.ap_ood['output'] = 'ap-ood-calibration-test'
    classifier.fit_ood(args, snapshot=snapshots[0])
    calibrated = torch.load(self.directory / args.ap_ood['output'] / 'detector.pt', weights_only=True)
    self.assertEqual(calibrated['epoch'], 1)
    self.assertTrue(torch.isfinite(torch.as_tensor(calibrated['threshold'])))
    self.assertFalse((self.directory / args.ap_ood['output'] / 'training.csv').exists())

  def test_m6_frozen_dropout_and_ce_rdrop(self):
    args = load_experiment(Path(__file__).resolve().parents[1] / 'configs' / 'm6.yaml')
    self.assertEqual((args.model_size, args.fine_tune_mode, args.trainable_last_n_layers),
                     ('medium', 'last-n-layers', 9))
    self.assertEqual((args.pooling, args.classifier, args.loss, args.rdrop_alpha),
                     ('attention', 'mlp', 'ce', 1.0))
    self.assertTrue(args.use_rdrop and args.keep_frozen_dropout)
    self.assertEqual((args.epochs, args.scheduler, args.warmup_ratio), (15, 'none', 0.0))
    self.assertFalse(args.gradient_checkpointing or args.ap_ood['enabled'])
    self.assertNotEqual(args.output, load_experiment().output)

    # Retain the 24-block split with a tiny hidden size for offline tests.
    cfg = GPT2Config(vocab_size=3, n_positions=8, n_embd=12, n_head=2, n_layer=24)
    GPT2Model(cfg).save_pretrained(self.directory, safe_serialization=False)
    args.pretrained, args.max_length = str(self.directory), 8
    model = classifier.GPT2SentimentClassifier(args)
    gpt = model.gpt
    frozen = [gpt.word_embedding, gpt.pos_embedding, *gpt.gpt_layers[:15]]
    trained = [*gpt.gpt_layers[15:], gpt.final_layer_norm, model.pooling, model.classifier]
    ids = torch.tensor([[0, 1, 2], [1, 1, 0]])
    mask = torch.tensor([[1, 1, 0], [1, 1, 1]])
    labels = torch.tensor([0, 4])
    model.eval()
    self.assertFalse(any(m.training for m in model.modules()))
    with torch.no_grad():
      features = model(ids, mask, return_features=True)
      self.assertEqual(features['last_hidden_state'].shape, (2, 3, 12))
      torch.testing.assert_close(features['logits'], model(ids, mask))

    model.train()
    self.assertTrue(gpt.embed_dropout.training)
    self.assertTrue(all(m.training for m in gpt.gpt_layers))
    passes = []
    handle = model.register_forward_hook(lambda m, inputs, output: passes.append(output))
    try:
      total, task, kl = classifier.training_loss(model, ids, mask, labels, args)
    finally:
      handle.remove()
    self.assertEqual(len(passes), 2)
    ce = torch.nn.functional.cross_entropy
    expected = sum(ce(x, labels, reduction='sum') for x in passes) / 2
    torch.testing.assert_close(task, expected)
    torch.testing.assert_close(total, expected + args.rdrop_alpha * kl)
    total.backward()
    self.assertTrue(all(not p.requires_grad and p.grad is None for m in frozen for p in m.parameters()))
    self.assertTrue(all(p.requires_grad and p.grad is not None for m in trained for p in m.parameters()))

  def test_frozen_dropout_requires_a_boolean(self):
    cfg = Path(__file__).resolve().parents[1] / 'configs' / 'm6.yaml'
    settings = yaml.safe_load(cfg.read_text(encoding='utf-8'))
    settings['model']['keep_frozen_dropout'] = 'false'
    invalid = self.directory / 'invalid.yaml'
    invalid.write_text(yaml.safe_dump(settings), encoding='utf-8')
    with self.assertRaisesRegex(ValueError, 'keep_frozen_dropout'):
      load_experiment(invalid)

  def test_partial_fine_tuning_checks_layer_count(self):
    args = self.args
    args.fine_tune_mode = 'last-n-layers'
    args.trainable_last_n_layers = 2  # The fixture checkpoint contains one block.
    with self.assertRaisesRegex(ValueError, 'trainable_last_n_layers'):
      classifier.GPT2SentimentClassifier(args)

    args.trainable_last_n_layers = 1
    model = classifier.GPT2SentimentClassifier(args)
    self.assertTrue(model.gpt.gpt_layers[0].training)
    self.assertFalse(model.gpt.embed_dropout.training)
    self.assertFalse(model.gpt.word_embedding.weight.requires_grad)

  def test_mlp_width_dropout_and_gradients(self):
    args = self.args
    args.classifier = 'mlp'
    args.mlp_hidden_size = 7
    args.dropout = 0.25
    model = classifier.GPT2SentimentClassifier(args).train()
    self.assertEqual(args.fine_tune_mode, 'full-model')
    self.assertTrue(all(p.requires_grad for p in model.gpt.parameters()))
    self.assertTrue(all(module.training for module in model.gpt.modules()))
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
    labels = torch.tensor([0, 4])
    loss = model.compute_loss(result['logits'], labels)
    torch.testing.assert_close(loss, torch.nn.functional.cross_entropy(result['logits'], labels))
    torch.testing.assert_close(model.decode(result['logits']), result['logits'].argmax(dim=1))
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

  def test_coral_preserves_mlp_features_and_rng(self):
    args = self.args
    args.classifier, args.mlp_hidden_size = 'mlp', 7
    with torch.random.fork_rng(devices=[]):
      torch.random.default_generator.manual_seed(args.seed)
      ce = classifier.GPT2SentimentClassifier(args).eval()
      rng = torch.get_rng_state()
      args.loss = 'coral'
      torch.random.default_generator.manual_seed(args.seed)
      coral = classifier.GPT2SentimentClassifier(args).eval()
      self.assertTrue(torch.equal(torch.get_rng_state(), rng))
    for control, ordinal in ((ce.gpt, coral.gpt), (ce.pooling, coral.pooling),
                             (ce.classifier[0], coral.classifier[0])):
      torch.testing.assert_close(control.state_dict(), ordinal.state_dict(), atol=0, rtol=0)
    self.assertIsInstance(coral.classifier[-1], CoralHead)
    # Use a known nonzero slope to check gradients into the shared feature layers.
    with torch.no_grad():
      coral.classifier[-1].score.weight.fill_(0.1)
    ids = torch.tensor([[0, 1, 2], [1, 1, 0]])
    mask = torch.tensor([[1, 1, 0], [1, 1, 1]])
    labels = torch.tensor([0, 4])
    logits = coral(ids, mask)
    self.assertEqual(logits.shape, (2, 4))
    torch.testing.assert_close(coral.decode(logits), coral_decode(logits))
    loss = coral.compute_loss(logits, labels)
    torch.testing.assert_close(loss, coral_loss(logits, labels))
    torch.testing.assert_close(coral.compute_loss(logits, labels, reduction='sum'), 2 * loss)
    loss.backward()
    for layer in (coral.classifier[-1].score, coral.classifier[0], coral.pooling.score):
      self.assertTrue(torch.isfinite(layer.weight.grad).all())
      self.assertGreater(layer.weight.grad.abs().sum().item(), 0)

  @patch.object(classifier, 'TQDM_DISABLE', True)
  def test_coral_checkpoint_and_unlabeled_prediction(self):
    args = self.args
    args.classifier, args.mlp_hidden_size, args.loss = 'mlp', 7, 'coral'
    args.dev = str(self.directory / 'labeled.tsv')
    args.test = str(self.directory / 'unlabeled.tsv')
    rows = [f"X{i}\ta\t{i}\n" for i in range(5)]
    Path(args.dev).write_text("id\tsentence\tsentiment\n" + ''.join(rows), encoding='utf-8')
    Path(args.test).write_text("id\tsentence\nTestA\ta\nTestB\tba\n", encoding='utf-8')
    model = classifier.GPT2SentimentClassifier(args).eval()
    # Four positive scores must decode to class 4, which argmax cannot return.
    with torch.no_grad():
      model.classifier[-1].score.weight.zero_()
      model.classifier[-1].bias.fill_(3.)
    optimizer = classifier.AdamW(model.parameters())
    classifier.save_model(model, optimizer, args, {'epoch': 1})
    saved = torch.load(self.directory / args.checkpoint, weights_only=True)
    self.assertEqual(saved['args']['loss'], 'coral')
    torch.testing.assert_close(saved['model'], model.state_dict(), atol=0, rtol=0)
    classifier.test(args)
    for filename, expected_ids in ((args.dev_out, [f'X{i}' for i in range(5)]),
                                   (args.test_out, ['TestA', 'TestB'])):
      with (self.directory / filename).open(encoding='utf-8') as stream:
        predictions = list(csv.DictReader(stream, delimiter='\t'))
      self.assertEqual([row['id'] for row in predictions], expected_ids)
      self.assertEqual([int(row['Predicted_Sentiment']) for row in predictions], [4] * len(expected_ids))

  @patch.object(classifier, 'TQDM_DISABLE', True)
  def test_rdrop_training_and_single_pass_evaluation(self):
    args = self.args
    args.classifier, args.mlp_hidden_size, args.loss = 'mlp', 7, 'coral'
    args.use_rdrop, args.rdrop_alpha, args.dropout = True, 0.75, 0.3
    args.epochs, args.batch_size, args.eval_batch_size = 1, 2, 5
    args.gradient_accumulation_steps = 2
    args.train = args.dev = str(self.directory / 'labeled.tsv')
    rows = [f"X{i}\t{'ab' * (i+1)}\t{i}\n" for i in range(5)]
    Path(args.train).write_text("id\tsentence\tsentiment\n" + ''.join(rows), encoding='utf-8')
    passes = []
    with torch.random.fork_rng(devices=[]):
      torch.random.default_generator.manual_seed(args.seed)
      model = classifier.GPT2SentimentClassifier(args)
      handle = model.register_forward_hook(
        lambda m, inputs, logits: passes.append((m.training, logits.detach())))
      with patch.object(classifier, 'GPT2SentimentClassifier', return_value=model):
        classifier.train(args)
      handle.remove()

    # Three paired training batches, then one full batch for each evaluation.
    self.assertEqual([training for training, _ in passes], [True] * 6 + [False] * 2)
    torch.testing.assert_close(passes[-2][1], passes[-1][1])
    metrics = torch.load(self.directory / args.checkpoint, weights_only=True)['metrics']
    self.assertEqual(metrics['optimizer_steps'], 2)
    self.assertGreater(metrics['online_symmetric_kl'], 0)
    self.assertAlmostEqual(metrics['online_objective'],
                           metrics['online_task_loss'] + args.rdrop_alpha * metrics['online_symmetric_kl'])
    eval_loss = coral_loss(passes[-1][1], torch.arange(5)).item()
    for split in ('train', 'dev'):
      self.assertAlmostEqual(metrics[split + '_loss'], eval_loss, places=5)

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
  def test_short_training_initializes_from_complete_sentiment_checkpoint(self):
    args = self.args
    args.classifier = 'mlp'
    args.epochs = 1
    args.batch_size = 2
    args.gradient_accumulation_steps = 1
    args.output = str(self.directory / 'mixed')
    args.train = str(self.directory / 'mixed.tsv')
    args.dev = str(self.directory / 'dev.tsv')
    header = "id\tsentence\tsentiment\n"
    originals = [f"X{i}\tab\t{i}\n" for i in range(5)]
    Path(args.train).write_text(header + ''.join(originals) + "Extra\tba\t1\n", encoding='utf-8')
    Path(args.dev).write_text(header + ''.join(originals), encoding='utf-8')
    classifier.train(args)

    source = Path(args.output) / args.checkpoint
    original_checkpoint = source.read_bytes()
    saved = torch.load(source, map_location='cpu', weights_only=True)
    self.assertEqual(saved['metrics']['optimizer_steps'], 3)
    args.init_from = str(source)
    args.output = str(self.directory / 'sst-only')
    args.train = str(self.directory / 'sst-only.tsv')
    Path(args.train).write_text(header + ''.join(originals), encoding='utf-8')
    args.learning_rate = 5e-6
    args.batch_size = 5

    # Reject incompatible heads before writing any run logs.
    args.classifier = 'linear'
    with self.assertRaisesRegex(ValueError, 'classifier'):
      classifier.train(args)
    self.assertFalse((Path(args.output) / 'run_config.json').exists())
    args.classifier = 'mlp'

    original_training_loss = classifier.training_loss

    def check_initial_weights(model, *inputs):
      self.assertTrue(model.training)
      for name, weight in model.state_dict().items():
        torch.testing.assert_close(weight, saved['model'][name], atol=0, rtol=0)
      return original_training_loss(model, *inputs)

    with patch.object(classifier, 'training_loss', side_effect=check_initial_weights) as loss:
      classifier.train(args)
    loss.assert_called_once()
    short = torch.load(Path(args.output) / args.checkpoint, map_location='cpu', weights_only=True)
    self.assertEqual(short['args']['init_from'], str(source))
    self.assertEqual(short['metrics']['optimizer_steps'], 1)
    self.assertEqual(short['metrics']['learning_rate'], 5e-6)
    self.assertTrue(all(state['step'] == 1 for state in short['optim']['state'].values()))
    self.assertEqual(source.read_bytes(), original_checkpoint)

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
    truth = list(range(5))
    evaluations = []
    for accuracy, f1, loss in scores:
      n = round(accuracy * len(truth))
      predictions = truth[:n] + [(x + 1) % 5 for x in truth[n:]]
      evaluations.append((accuracy, f1, predictions, truth, ['a'] * 5, list('ABCDE'), loss))
    with patch.object(classifier, 'model_eval', side_effect=evaluations):
      classifier.train(args)
    saved = torch.load(self.directory / args.checkpoint, weights_only=True)
    self.assertEqual(saved['epoch'], 2)
    self.assertEqual(saved['metrics']['dev_accuracy'], 0.6)
    self.assertEqual(saved['metrics']['optimizer_steps'], 2)

  @patch.object(classifier, 'TQDM_DISABLE', True)
  def test_intra_epoch_validation_can_select_best_checkpoint(self):
    args = self.args
    args.epochs, args.batch_size, args.gradient_accumulation_steps = 1, 2, 2
    args.eval_every_updates = 1
    args.train = str(self.directory / 'train.tsv')
    args.dev = str(self.directory / 'dev.tsv')
    header = "id\tsentence\tsentiment\n"
    rows = [f"X{i}\tab\t{i % 5}\n" for i in range(9)]
    Path(args.train).write_text(header + ''.join(rows), encoding='utf-8')
    Path(args.dev).write_text(header + ''.join(rows[:5]), encoding='utf-8')

    attempts = 0
    evaluated_paths = []
    original_training_loss = classifier.training_loss

    def step(optimizer):
      nonlocal attempts
      attempts += 1
      if attempts != 2:
        optimizer.step()

    def training_loss(model, *inputs):
      self.assertTrue(model.training)
      return original_training_loss(model, *inputs)

    def evaluate(loader, model, device):
      model.eval()
      evaluated_paths.append(len(loader.dataset))
      truth = list(range(5))
      accuracy = 1.0 if len(evaluated_paths) == 1 else 0.2
      return accuracy, accuracy, truth, truth, ['ab'] * 5, list('ABCDE'), 1.0

    with patch.object(classifier.torch.amp, 'GradScaler') as scaler_type, \
         patch.object(classifier, 'model_eval', side_effect=evaluate), \
         patch.object(classifier, 'training_loss', side_effect=training_loss):
      scaler = scaler_type.return_value
      scaler.scale.side_effect = lambda loss: loss
      scaler.step.side_effect = step
      scaler.get_scale.return_value = 1.0
      classifier.train(args)

    self.assertEqual(attempts, 3)
    self.assertEqual(evaluated_paths, [5, 9, 5])
    saved = torch.load(self.directory / args.checkpoint, weights_only=True)
    self.assertEqual(saved['metrics']['batch'], 2)
    self.assertEqual(saved['metrics']['optimizer_steps'], 1)
    self.assertEqual(saved['metrics']['dev_accuracy'], 1.0)
    self.assertTrue(all(state['step'] == 1 for state in saved['optim']['state'].values()))
    with (self.directory / args.metrics).open(encoding='utf-8') as file:
      history = list(csv.DictReader(file))
    self.assertEqual([int(row['optimizer_steps']) for row in history], [2])

  @patch.object(classifier, 'TQDM_DISABLE', True)
  def test_scheduler_skips_overflow_and_counts_partial_accumulation(self):
    args = self.args
    args.scheduler, args.warmup_ratio = 'cosine', 0.25
    args.epochs, args.batch_size, args.gradient_accumulation_steps = 2, 2, 2
    args.train = args.dev = str(self.directory / 'labeled.tsv')
    rows = [f"X{i}\ta\t{i}\n" for i in range(5)]
    Path(args.train).write_text("id\tsentence\tsentiment\n" + ''.join(rows), encoding='utf-8')

    attempted_rates = []

    def step(optimizer):
      attempted_rates.append(optimizer.param_groups[0]['lr'])
      if len(attempted_rates) != 2:
        optimizer.step()

    with patch.object(classifier.torch.amp, 'GradScaler') as scaler_type:
      scaler = scaler_type.return_value
      scaler.scale.side_effect = lambda loss: loss
      scaler.step.side_effect = step
      scaler.get_scale.return_value = 1.0
      classifier.train(args)

    # Two groups per epoch, including the partial one. The skipped second attempt
    # keeps the peak rate for the third attempt instead of advancing the decay.
    expected = [0, args.learning_rate, args.learning_rate, 0.75 * args.learning_rate]
    self.assertEqual(len(attempted_rates), len(expected))
    for actual, target in zip(attempted_rates, expected):
      self.assertAlmostEqual(actual, target)
    with (self.directory / args.metrics).open(encoding='utf-8') as stream:
      history = list(csv.DictReader(stream))
    self.assertEqual([int(row['optimizer_steps']) for row in history], [1, 3])
    self.assertEqual(float(history[0]['learning_rate']), 0.0)
    self.assertAlmostEqual(float(history[1]['learning_rate']), expected[-1])
    saved = torch.load(self.directory / args.checkpoint, weights_only=True)
    self.assertEqual(saved['scheduler']['last_epoch'], saved['metrics']['optimizer_steps'])

  @patch.object(classifier, 'TQDM_DISABLE', True)
  def test_iteration_metrics_record_batches_and_scheduled_validation(self):
    args = self.args
    args.epochs, args.batch_size, args.eval_batch_size = 1, 2, 5
    args.gradient_accumulation_steps, args.eval_every_updates = 2, 1
    args.log_iteration_metrics = True
    args.train = args.dev = str(self.directory / 'labeled.tsv')
    rows = [f"X{i}\ta\t{i}\n" for i in range(5)]
    Path(args.train).write_text("id\tsentence\tsentiment\n" + ''.join(rows), encoding='utf-8')
    classifier.train(args)

    with (self.directory / 'iteration_metrics.csv').open(encoding='utf-8') as stream:
      metrics = list(csv.DictReader(stream))
    self.assertEqual([(int(row['iteration']), int(row['optimizer_steps']), row['split'])
                      for row in metrics],
                     [(1, 0, 'train'), (2, 1, 'train'), (2, 1, 'dev'),
                      (3, 2, 'train'), (3, 2, 'dev')])
    for row in metrics:
      self.assertGreater(float(row['loss']), 0)
      self.assertTrue(0 <= float(row['accuracy']) <= 1)

  @patch.object(classifier, 'TQDM_DISABLE', True)
  def test_periodic_checkpoint_refreshes_iteration_curves(self):
    args = self.args
    args.epochs, args.batch_size, args.eval_batch_size = 1, 2, 5
    args.gradient_accumulation_steps, args.eval_every_updates = 1, 0
    args.checkpoint_every_iterations = 2
    args.train = args.dev = str(self.directory / 'labeled.tsv')
    rows = [f"X{i}\ta\t{i}\n" for i in range(5)]
    Path(args.train).write_text("id\tsentence\tsentiment\n" + ''.join(rows), encoding='utf-8')
    classifier.train(args)

    self.assertIn("Saved last.pt and iteration curves at iteration 2",
                  (self.directory / args.log).read_text(encoding='utf-8'))
    saved = torch.load(self.directory / 'last.pt', weights_only=True)
    self.assertEqual(saved['metrics']['iteration'], 3)
    self.assertEqual(saved['metrics']['optimizer_steps'], 3)
    self.assertTrue((self.directory / args.checkpoint).is_file())
    for metric in ('loss', 'accuracy'):
      curve = self.directory / f'iteration_{metric}_curve.png'
      self.assertTrue(curve.read_bytes().startswith(b'\x89PNG\r\n\x1a\n'))
    with (self.directory / 'iteration_metrics.csv').open(encoding='utf-8') as stream:
      dev_iterations = [int(row['iteration']) for row in csv.DictReader(stream) if row['split'] == 'dev']
    self.assertEqual(dev_iterations, [2, 3])

  @patch.object(classifier, 'TQDM_DISABLE', True)
  def test_checkpoint_only_iteration_metrics_skip_extra_batches_and_validations(self):
    args = self.args
    args.epochs, args.batch_size, args.eval_batch_size = 2, 2, 5
    args.gradient_accumulation_steps, args.eval_every_updates = 1, 1
    args.checkpoint_every_iterations = 4
    args.iteration_metrics_at_checkpoints_only = True
    args.train = args.dev = str(self.directory / 'labeled.tsv')
    rows = [f"X{i}\ta\t{i}\n" for i in range(5)]
    Path(args.train).write_text("id\tsentence\tsentiment\n" + ''.join(rows), encoding='utf-8')
    classifier.train(args)

    with (self.directory / 'iteration_metrics.csv').open(encoding='utf-8') as stream:
      metrics = list(csv.DictReader(stream))
    self.assertEqual([(int(row['iteration']), row['split']) for row in metrics],
                     [(4, 'train'), (4, 'dev')])
    self.assertGreater(float(metrics[0]['loss']), 0)
    self.assertTrue(0 <= float(metrics[0]['accuracy']) <= 1)
    saved = torch.load(self.directory / 'last.pt', weights_only=True)
    self.assertEqual(saved['metrics']['iteration'], 4)
    best = torch.load(self.directory / args.checkpoint, weights_only=True)
    self.assertEqual(best['metrics']['iteration'], 4)
    self.assertFalse((self.directory / 'loss_curve.png').exists())
    self.assertTrue((self.directory / 'iteration_loss_curve.png').is_file())
    self.assertTrue((self.directory / 'iteration_accuracy_curve.png').is_file())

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
    self.assertEqual(saved['metrics']['learning_rate'], args.learning_rate)
    self.assertNotIn('scheduler', saved)
    self.assertTrue(all(state['step'] == 2 for state in saved['optim']['state'].values()))
    Path(args.test).write_text("id\tsentence\nTestA\ta\nTestB\tba\n", encoding='utf-8')
    classifier.test(args)
    with (self.directory / args.test_out).open(encoding='utf-8') as stream:
      predictions = list(csv.DictReader(stream, delimiter='\t'))
    self.assertEqual([row['id'] for row in predictions], ['TestA', 'TestB'])
    self.assertTrue(all(int(row['Predicted_Sentiment']) in range(5) for row in predictions))
