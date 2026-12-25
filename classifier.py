#!/usr/bin/env python3

"""SST-5 sentiment classification with the course GPT-2 implementation."""

import argparse
from contextlib import nullcontext
import csv
from datetime import datetime
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import GPT2Tokenizer, get_scheduler
from sklearn.metrics import f1_score, accuracy_score, mean_absolute_error

from config import AUXILIARY_LOSS_DEFAULTS, BIDIRECTIONAL_DEFAULTS, ROUTING_DEFAULTS, load_experiment
from models.gpt2 import GPT2Model
from modules.attention_pooling import AttentionPooling
from modules.coral import CoralHead, coral_decode, coral_loss
from modules.heinsen_routing import HeinsenRouting
from modules.lora import LoRALinear, load_with_new_adapters
from modules.rdrop import symmetric_kl
from modules.word_shuffle import shuffle_words
from optimizer import AdamW
from tqdm import tqdm

TQDM_DISABLE = not sys.stderr.isatty()


# Fix the random seed.
def seed_everything(seed):
  random.seed(seed)
  np.random.seed(seed)
  torch.manual_seed(seed)
  torch.cuda.manual_seed(seed)
  torch.cuda.manual_seed_all(seed)
  torch.backends.cudnn.benchmark = False
  torch.backends.cudnn.deterministic = True


class GPT2SentimentClassifier(torch.nn.Module):
  """Classify pooled GPT-2 token features."""

  def __init__(self, config):
    super().__init__()
    self.num_labels = config.num_labels
    self.loss_type = config.loss
    self.gpt = GPT2Model.from_pretrained(model=config.pretrained, local_files_only=True)
    if config.max_length > self.gpt.config.max_position_embeddings:
      raise ValueError("max_length exceeds the GPT-2 position embedding table")
    self.frozen = config.fine_tune_mode == 'last-linear-layer'
    self.use_lora = config.fine_tune_mode == 'lora'
    self.freeze_pooling = getattr(config, 'freeze_pooling', False)
    self.frozen_prefix_layers = None
    self.keep_frozen_dropout = getattr(config, 'keep_frozen_dropout', False)
    if config.fine_tune_mode == 'last-n-layers':
      trainable_layers = config.trainable_last_n_layers
      layer_count = len(self.gpt.gpt_layers)
      if type(trainable_layers) is not int or not 1 <= trainable_layers <= layer_count:
        raise ValueError(f'model.trainable_last_n_layers must be an integer in [1, {layer_count}]')
      self.frozen_prefix_layers = layer_count - trainable_layers
      self.gpt.requires_grad_(False)
      for layer in self.gpt.gpt_layers[self.frozen_prefix_layers:]:
        layer.requires_grad_(True)
      self.gpt.final_layer_norm.requires_grad_(True)
    else:
      self.gpt.requires_grad_(not (self.frozen or self.use_lora))
    if self.use_lora:
      with torch.random.fork_rng(devices=[]):
        for layer in self.gpt.gpt_layers:
          attention = layer.self_attention
          for name in ('query', 'value'):
            setattr(attention, name, LoRALinear(getattr(attention, name), config.lora_rank,
                                                config.lora_alpha, config.lora_dropout))
    self.gpt.config.gradient_checkpointing = config.gradient_checkpointing
    hidden_size = self.gpt.config.hidden_size
    encoder = getattr(config, 'bidirectional_encoder', BIDIRECTIONAL_DEFAULTS)
    self.context_encoder = None
    if encoder['enabled']:
      if hidden_size % encoder['num_heads']:
        raise ValueError('GPT-2 hidden size must be divisible by bidirectional_encoder.num_heads')
      self.context_encoder = torch.nn.ModuleList(
        torch.nn.TransformerEncoderLayer(
          hidden_size, encoder['num_heads'], encoder['intermediate_size'], encoder['dropout'],
          activation='gelu', batch_first=True, norm_first=True)
        for _ in range(encoder['num_layers'])
      )
    auxiliary = getattr(config, 'auxiliary_losses', AUXILIARY_LOSS_DEFAULTS)
    self.intensity_head = None
    if auxiliary['intensity_weight']:
      width = auxiliary['intensity_hidden_size']
      self.intensity_head = torch.nn.Sequential(
        torch.nn.Linear(hidden_size, width), torch.nn.GELU(), torch.nn.Linear(width, 1)
      )
    # Both heads apply the same single dropout to the pooled representation.
    self.dropout = torch.nn.Dropout(config.dropout)
    self.classifier = torch.nn.Linear(hidden_size, self.num_labels)
    if config.classifier == 'mlp' or self.loss_type == 'coral':
      # Keep the hidden layer initialization and batch shuffling aligned across heads.
      output_head = CoralHead if self.loss_type == 'coral' else torch.nn.Linear
      with torch.random.fork_rng(devices=[]):
        if config.classifier == 'mlp':
          self.classifier = torch.nn.Sequential(
            torch.nn.Linear(hidden_size, config.mlp_hidden_size),
            torch.nn.GELU(),
            output_head(config.mlp_hidden_size, self.num_labels),
          )
        else:
          self.classifier = output_head(hidden_size, self.num_labels)
    self.pooling = None
    if config.pooling == 'attention':
      self.pooling = AttentionPooling(hidden_size)
    elif config.pooling == 'heinsen':
      with torch.random.fork_rng(devices=[]):
        self.pooling = HeinsenRouting(hidden_size, config.routing_num_capsules,
                                      config.routing_dim, config.routing_iterations)
    if self.pooling is not None and self.freeze_pooling:
      self.pooling.requires_grad_(False)
    self.train()

  def train(self, mode=True):
    super().train(mode)
    if self.frozen:
      self.gpt.eval()
    elif self.use_lora and not self.keep_frozen_dropout:
      # Keep the blocks in training mode for activation checkpointing and adapter dropout.
      self.gpt.embed_dropout.eval()
      for layer in self.gpt.gpt_layers:
        layer.self_attention.dropout.eval()
        layer.attention_dropout.eval()
        layer.out_dropout.eval()
    elif self.frozen_prefix_layers is not None and not self.keep_frozen_dropout:
      # M6 freezes parameters only. Other partial runs keep the prefix deterministic.
      self.gpt.embed_dropout.eval()
      for layer in self.gpt.gpt_layers[:self.frozen_prefix_layers]:
        layer.eval()
    if self.pooling is not None and self.freeze_pooling:
      self.pooling.eval()
    return self

  def forward(self, input_ids, attention_mask, return_features=False, *, return_intensity=False):
    """Return sentiment logits and, when requested, GPT-2 features or a continuous score."""
    features = self.gpt(input_ids, attention_mask)
    tokens = features['last_hidden_state']
    pooled = features['last_token']
    if self.context_encoder is not None:
      padding = ~attention_mask.bool()
      key_padding = padding.clone()
      # Keep attention finite even when a row is entirely padding.
      key_padding[:, 0] &= ~padding.all(dim=1)
      for layer in self.context_encoder:
        tokens = layer(tokens, src_key_padding_mask=key_padding)
      tokens = tokens.masked_fill(padding.unsqueeze(-1), 0.0)
      if self.pooling is None:
        positions = torch.arange(tokens.size(1), device=tokens.device)
        last = positions.masked_fill(padding, -1).amax(dim=1).clamp_min(0)
        pooled = tokens[torch.arange(tokens.size(0), device=tokens.device), last]
    if self.pooling is not None:
      pooled = self.pooling(tokens, attention_mask)
    pooled = self.dropout(pooled)
    logits = self.classifier(pooled)
    if return_intensity:
      intensity = self.intensity_head(pooled).squeeze(-1).float().sigmoid()
      if return_features:
        return {'logits': logits, 'intensity': intensity, **features}
      return logits, intensity
    if return_features:
      # AP-OOD is fitted and calibrated on the underlying GPT-2 token features.
      return {'logits': logits, **features}
    return logits

  def compute_loss(self, logits, labels, reduction='mean'):
    if self.loss_type == 'coral':
      return coral_loss(logits, labels, reduction)
    return F.cross_entropy(logits, labels, reduction=reduction)

  def decode(self, logits):
    if self.loss_type == 'coral':
      return coral_decode(logits)
    return logits.argmax(dim=-1)


class SentimentDataset(Dataset):
  def __init__(self, dataset, args):
    self.dataset = dataset
    self.p = args
    self.tokenizer = GPT2Tokenizer.from_pretrained(args.pretrained, local_files_only=True)
    self.tokenizer.pad_token = self.tokenizer.eos_token

  def __len__(self):
    return len(self.dataset)

  def __getitem__(self, idx):
    return self.dataset[idx]

  def tokenize(self, sents):
    # Represent an empty input with EOS so that GPT-2 still has a valid token.
    encoding = self.tokenizer([sent or self.tokenizer.eos_token for sent in sents],
                              return_tensors='pt', padding=True, truncation=True,
                              max_length=self.p.max_length)
    return encoding['input_ids'], encoding['attention_mask']

  def shuffled_batch(self, sentences, probability, max_span, rng, device):
    indices = []
    shuffled = []
    for index, sentence in enumerate(sentences):
      if rng.random() >= probability:
        continue
      view = shuffle_words(sentence, max_span, rng)
      if view is not None:
        indices.append(index)
        shuffled.append(view)
    if not shuffled:
      return None
    ids, mask = self.tokenize(shuffled)
    return ids.to(device), mask.to(device), torch.tensor(indices, device=device)

  def pad_data(self, data):
    sents = [x[0] for x in data]
    labels = [x[1] for x in data]
    sent_ids = [x[2] for x in data]

    token_ids, attention_mask = self.tokenize(sents)
    labels = torch.LongTensor(labels)

    return token_ids, attention_mask, labels, sents, sent_ids

  def collate_fn(self, all_data):
    token_ids, attention_mask, labels, sents, sent_ids = self.pad_data(all_data)

    batched_data = {
      'token_ids': token_ids,
      'attention_mask': attention_mask,
      'labels': labels,
      'sents': sents,
      'sent_ids': sent_ids
    }

    return batched_data


class SentimentTestDataset(SentimentDataset):
  def pad_data(self, data):
    sents = [x[0] for x in data]
    sent_ids = [x[1] for x in data]

    token_ids, attention_mask = self.tokenize(sents)

    return token_ids, attention_mask, sents, sent_ids

  def collate_fn(self, all_data):
    token_ids, attention_mask, sents, sent_ids = self.pad_data(all_data)

    batched_data = {
      'token_ids': token_ids,
      'attention_mask': attention_mask,
      'sents': sents,
      'sent_ids': sent_ids
    }

    return batched_data


# Load the data: a list of (sentence, label).
def load_data(filename, flag='train'):
  num_labels = {}
  data = []
  if flag == 'test':
    with open(filename, encoding='utf-8-sig', newline='') as fp:
      header = fp.readline()
      fp.seek(0)
      delimiter = '\t' if '\t' in header else ','
      reader = csv.DictReader(fp, delimiter=delimiter)
      if not {'id', 'sentence'}.issubset(reader.fieldnames or []):
        raise ValueError(f'{filename} must contain id and sentence columns')
      for record in reader:
        sent = record['sentence'].lower().strip()
        sent_id = record['id'].strip()
        data.append((sent, sent_id))
  else:
    with open(filename, encoding='utf-8', newline='') as fp:
      for record in csv.DictReader(fp, delimiter='\t'):
        sent = record['sentence'].lower().strip()
        sent_id = record['id'].strip()
        label = int(record['sentiment'].strip())
        if label not in num_labels:
          num_labels[label] = len(num_labels)
        data.append((sent, label, sent_id))
    print(f"load {len(data)} data from {filename}")

  if flag == 'train':
    return data, len(num_labels)
  else:
    return data


# Evaluate the model on dev examples.
@torch.no_grad()
def model_eval(dataloader, model, device, detector=None, threshold=None, *,
               ap_ood_options=None, ambiguity_rows=None):
  model.eval()  # Switch to eval model, will turn off randomness like dropout.
  total_loss = 0.0
  y_true = []
  y_pred = []
  sents = []
  sent_ids = []
  for step, batch in enumerate(tqdm(dataloader, desc=f'eval', disable=TQDM_DISABLE)):
    b_ids, b_mask, b_labels, b_sents, b_sent_ids = batch['token_ids'], batch['attention_mask'], \
                                                   batch['labels'], batch['sents'], batch['sent_ids']

    b_ids = b_ids.to(device)
    b_mask = b_mask.to(device)

    logits, predictions = predict_batch(model, b_ids, b_mask, detector, threshold,
                                        ap_ood_options=ap_ood_options, ambiguity_rows=ambiguity_rows)
    total_loss += model.compute_loss(logits, b_labels.to(device), reduction='sum').item()
    preds = predictions.cpu().tolist()

    b_labels = b_labels.flatten()
    y_true.extend(b_labels.tolist())
    y_pred.extend(preds)
    sents.extend(b_sents)
    sent_ids.extend(b_sent_ids)

  f1 = f1_score(y_true, y_pred, average='macro')
  acc = accuracy_score(y_true, y_pred)

  return acc, f1, y_pred, y_true, sents, sent_ids, total_loss / len(y_true)


# Evaluate the model on test examples.
@torch.no_grad()
def model_test_eval(dataloader, model, device, detector=None, threshold=None, *,
                    ap_ood_options=None, ambiguity_rows=None):
  model.eval()  # Switch to eval model, will turn off randomness like dropout.
  y_pred = []
  sents = []
  sent_ids = []
  for step, batch in enumerate(tqdm(dataloader, desc=f'eval', disable=TQDM_DISABLE)):
    b_ids, b_mask, b_sents, b_sent_ids = batch['token_ids'], batch['attention_mask'], \
                                         batch['sents'], batch['sent_ids']

    b_ids = b_ids.to(device)
    b_mask = b_mask.to(device)

    _, predictions = predict_batch(model, b_ids, b_mask, detector, threshold,
                                    ap_ood_options=ap_ood_options, ambiguity_rows=ambiguity_rows)
    preds = predictions.cpu().tolist()

    y_pred.extend(preds)
    sents.extend(b_sents)
    sent_ids.extend(b_sent_ids)

  return y_pred, sents, sent_ids


def predict_batch(model, ids, mask, detector, threshold, *, ap_ood_options=None, ambiguity_rows=None):
  if detector is None:
    logits = model(ids, mask)
    return logits, model.decode(logits)
  features = model(ids, mask, return_features=True)
  logits = features['logits']
  scores = detector(features['last_hidden_state'], mask)
  finite_scores = torch.isfinite(scores)
  rejected = (scores > threshold) | ~finite_scores
  band = ap_ood_options['ambiguity_band'] if ap_ood_options is not None else 0.0
  if band:
    # Both heads already share this GPT-2 forward pass.
    top_two = logits.float().softmax(dim=-1).topk(2, dim=-1).values
    margin = top_two[:, 0] - top_two[:, 1]
    valid_sentiment = torch.isfinite(logits).all(dim=-1)
    margin_scale = ap_ood_options['sentiment_min_margin']
    if ap_ood_options.get('decision_rule') == 'lower_ambiguity':
      valid = finite_scores & valid_sentiment
      # Normalize each margin by its configured scale. Both scores equal 0.5 at one scale unit.
      detector_ambiguity = (1 + (scores - threshold).abs() / band).reciprocal()
      sentiment_ambiguity = (1 + margin / margin_scale).reciprocal()
      use_sentiment = valid & (sentiment_ambiguity < detector_ambiguity)
      if ambiguity_rows is not None:
        sources = ['sentiment' if use_id else 'ap_ood' if usable else 'invalid'
                   for use_id, usable in zip(use_sentiment.tolist(), valid.tolist())]
        ambiguity_rows.extend(zip(scores.tolist(), rejected.tolist(), margin.tolist(),
                                  detector_ambiguity.masked_fill(~finite_scores, float('nan')).tolist(),
                                  sentiment_ambiguity.masked_fill(~valid_sentiment, float('nan')).tolist(),
                                  sources))
      rejected = ~valid | (rejected & ~use_sentiment)
    else:
      borderline = finite_scores & (scores >= threshold - band) & (scores <= threshold + band)
      confident = valid_sentiment & (margin >= margin_scale)
      rejected = torch.where(borderline, ~confident, rejected)
  return logits, model.decode(logits).masked_fill(rejected, -1)


def get_device(args):
  if args.device == 'auto':
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
  return torch.device(args.device)


def make_loader(data, args, *, shuffle=False, labeled=True, batch_size=None):
  if labeled and any(not 0 <= label < args.num_labels for _, label, _ in data):
    raise ValueError(f"Sentiment labels must be between 0 and {args.num_labels - 1}")
  dataset = (SentimentDataset if labeled else SentimentTestDataset)(data, args)
  if batch_size is None:
    batch_size = args.batch_size if shuffle else args.eval_batch_size
  return DataLoader(dataset, shuffle=shuffle, batch_size=batch_size, collate_fn=dataset.collate_fn)


def save_model(model, optimizer, args, metrics, scheduler=None, *, filename=None):
  filepath = Path(args.output) / (args.checkpoint if filename is None else filename)
  filepath.parent.mkdir(parents=True, exist_ok=True)
  temporary = filepath.with_suffix(filepath.suffix + '.tmp')
  checkpoint = {'model': model.state_dict(), 'optim': optimizer.state_dict(),
                'args': vars(args), 'epoch': metrics['epoch'], 'metrics': metrics}
  if scheduler is not None:
    checkpoint['scheduler'] = scheduler.state_dict()
  torch.save(checkpoint, temporary)
  temporary.replace(filepath)


def ordinal_squared_error(logits, labels):
  """Squared CDF error summed across the K-1 nontrivial grade boundaries."""
  cumulative = logits.float().softmax(dim=-1).cumsum(dim=-1)[:, :-1]
  boundaries = torch.arange(cumulative.size(-1), device=logits.device)
  expected = labels.unsqueeze(-1) <= boundaries
  return (cumulative - expected.to(cumulative.dtype)).square().sum(dim=-1)


def training_loss(model, ids, mask, labels, args, shuffled=None, *, return_logits=False,
                  intensity_targets=None):
  """Return batch sums and, on request, detached logits for the original input."""
  auxiliary = getattr(args, 'auxiliary_losses', AUXILIARY_LOSS_DEFAULTS)
  ordinal_weight = auxiliary['ordinal_weight']
  intensity_weight = auxiliary['intensity_weight']

  def supervised(logits, targets, reduction):
    loss = model.compute_loss(logits, targets, reduction=reduction)
    if ordinal_weight:
      ordinal = ordinal_squared_error(logits, targets)
      loss = loss + ordinal_weight * (ordinal.sum() if reduction == 'sum' else ordinal)
    return loss

  def original_view():
    if intensity_weight:
      return model(ids, mask, return_intensity=True)
    return model(ids, mask), None

  first, intensity = original_view()
  reduction = 'sum' if shuffled is None else 'none'
  task = supervised(first, labels, reduction)
  regression = None
  if intensity_weight:
    if intensity_targets is None:
      raise ValueError('Training with continuous supervision requires intensity targets')
    regression = F.mse_loss(intensity, intensity_targets, reduction='sum')
  kl = None
  if args.use_rdrop:
    second, second_intensity = original_view()
    task = 0.5 * (task + supervised(second, labels, reduction))
    if regression is not None:
      regression = 0.5 * (regression + F.mse_loss(second_intensity, intensity_targets, reduction='sum'))
    kl = symmetric_kl(first, second, model.loss_type).sum()

  if shuffled is not None:
    shuffled_ids, shuffled_mask, indices = shuffled
    augmented = model(shuffled_ids, shuffled_mask)
    augmented_loss = supervised(augmented, labels[indices], 'none')
    # Average the two supervised views only for augmented examples.
    task = task.sum() + 0.5 * (augmented_loss - task[indices]).sum()
  if regression is not None:
    task = task + intensity_weight * regression
  total = task if kl is None else task + args.rdrop_alpha * kl
  if return_logits:
    return total, task, kl, first.detach()
  return total, task, kl


def train(args, *, model=None, label_map=None, selection_metric='dev_accuracy'):
  from training_curves import CURVES

  if args.ap_ood['enabled']:
    raise ValueError('Set ap_ood.enabled=false for SST-5 training. Use --fit-ood to train the detector.')
  if model is not None and (getattr(args, 'init_from', None) or getattr(args, 'self_supervised', None)):
    raise ValueError('A supplied model already has its initial weights.')
  source_checkpoint = getattr(args, 'init_from', None)
  if getattr(args, 'self_supervised', None):
    if source_checkpoint:
      raise ValueError('Remove self_supervised when training.init_from names a sentiment checkpoint.')
    from pretrain_reviews import backbone_path
    path = backbone_path(args)
    if not path.is_file():
      raise FileNotFoundError(f'Missing {path}. Run pretrain_reviews.py with this config first.')
  output = Path(args.output)
  output.mkdir(parents=True, exist_ok=True)
  periodic = getattr(args, 'checkpoint_every_iterations', 0)
  iteration_path = None
  filenames = [args.checkpoint, args.log, args.metrics, 'run_config.json',
               *(f'{metric}_curve.png' for metric in CURVES)]
  if periodic or getattr(args, 'log_iteration_metrics', False):
    iteration_path = output / 'iteration_metrics.csv'
    filenames.append(iteration_path.name)
  if periodic:
    periodic_files = ['last.pt', *(f'iteration_{metric}_curve.png' for metric in CURVES)]
    if any(output / name == output / args.checkpoint for name in periodic_files):
      raise ValueError('paths.checkpoint conflicts with a periodic training artifact')
    filenames.extend(periodic_files)
  for name in filenames:
    if (output / name).exists():
      raise FileExistsError(f"Existing run at {output / name}. Choose a new paths.output in the YAML.")
  if source_checkpoint:
    model = load_sentiment_checkpoint(args, torch.device('cpu'), checkpoint_path=source_checkpoint,
                                      initialize_lora=True, initialize_auxiliary=True)

  iteration_context = (iteration_path.open('x', encoding='utf-8', newline='')
                       if iteration_path is not None else nullcontext())
  with iteration_context as iteration_file, \
       (output / args.log).open('x', encoding='utf-8') as log_file, \
       (output / args.metrics).open('x', encoding='utf-8', newline='') as metrics_file:
    def log(message):
      line = f"{datetime.now().isoformat(timespec='seconds')}  {message}"
      print(line, flush=True)
      print(line, file=log_file, flush=True)

    config_json = json.dumps(vars(args), ensure_ascii=False, sort_keys=True)
    with (output / 'run_config.json').open('x', encoding='utf-8') as config_file:
      print(json.dumps(vars(args), ensure_ascii=False, indent=2), file=config_file)
    log(config_json)
    try:
      _train(args, log, metrics_file, model=model, label_map=label_map,
             selection_metric=selection_metric, iteration_file=iteration_file)
    except Exception as error:
      log(f"Training failed: {error!r}")
      raise


def remap_labels(data, label_map):
  if label_map is None:
    return data
  try:
    mapped = []
    for sentence, label, sample_id in data:
      target = label_map[label]
      if target is not None:
        mapped.append((sentence, target, sample_id))
    return mapped
  except KeyError as error:
    raise ValueError(f"Unexpected source sentiment label: {error.args[0]}") from error


def unlabeled_text(data):
  return [(sentence, sample_id) for sentence, _, sample_id in data]


def _train(args, log, metrics_file, *, model=None, label_map=None, selection_metric='dev_accuracy',
           iteration_file=None):
  from training_curves import update_curves, update_iteration_curves

  device = get_device(args)
  train_data, num_labels = load_data(args.train, 'train')
  if label_map is not None:
    train_data = remap_labels(train_data, label_map)
    num_labels = len({label for _, label, _ in train_data})
  if num_labels != args.num_labels:
    raise ValueError(f"Expected {args.num_labels} sentiment labels, got {num_labels}")
  auxiliary = getattr(args, 'auxiliary_losses', AUXILIARY_LOSS_DEFAULTS)
  intensity_scores = None
  if auxiliary['intensity_weight']:
    from prepare_sst_intensity import load_train_scores

    intensity_scores = load_train_scores(auxiliary['intensity_scores'], train_data)
  train_dataloader = make_loader(train_data, args, shuffle=True)
  train_eval = DataLoader(train_dataloader.dataset, batch_size=args.eval_batch_size,
                          collate_fn=train_dataloader.collate_fn)
  dev_data = remap_labels(load_data(args.dev, 'valid'), label_map)
  if not dev_data:
    raise ValueError('No development examples for the selected sentiment grades')
  dev_dataloader = make_loader(dev_data, args)
  hardware = torch.cuda.get_device_name(device) if device.type == 'cuda' else str(device)
  log(f"PyTorch {torch.__version__} | {hardware} | train={len(train_data)} dev={len(dev_dataloader.dataset)}")

  if model is None:
    model = GPT2SentimentClassifier(args)
    if getattr(args, 'self_supervised', None):
      from pretrain_reviews import backbone_path, load_pretrained_backbone
      load_with_new_adapters(model.gpt, load_pretrained_backbone(args))
      log(f"Initialized GPT-2 from {backbone_path(args)}")
  elif getattr(args, 'init_from', None):
    log(f"Initialized sentiment model from {args.init_from} | starting a new optimizer")
  model.to(device)
  optimizer = AdamW((p for p in model.parameters() if p.requires_grad),
                    lr=args.learning_rate, weight_decay=args.weight_decay)
  use_amp = args.fp16 and device.type == 'cuda'
  scaler = torch.amp.GradScaler('cuda', enabled=use_amp)
  accumulation = args.gradient_accumulation_steps
  total_steps = args.epochs * math.ceil(len(train_dataloader) / accumulation)
  scheduler = None
  warmup_steps = 0
  if args.scheduler != 'none':
    warmup_steps = min(math.ceil(args.warmup_ratio * total_steps), total_steps - 1)
    scheduler = get_scheduler(args.scheduler, optimizer=optimizer, num_warmup_steps=warmup_steps,
                              num_training_steps=total_steps)

  optimizer_steps = 0
  last_learning_rate = None

  def after_optimizer_step(optimizer, _args, _kwargs):
    nonlocal optimizer_steps, last_learning_rate
    optimizer_steps += 1
    last_learning_rate = optimizer.param_groups[0]['lr']
    if scheduler is not None:
      scheduler.step()

  # GradScaler skips optimizer.step() for non-finite gradients, so the hook skips those updates too.
  optimizer.register_step_post_hook(after_optimizer_step)
  log(f"LR schedule={args.scheduler} | base LR {args.learning_rate:g} | "
      f"warmup updates {warmup_steps}/{total_steps}")
  eval_every_updates = getattr(args, 'eval_every_updates', 0)
  checkpoint_every = getattr(args, 'checkpoint_every_iterations', 0)
  checkpoint_only_metrics = getattr(args, 'iteration_metrics_at_checkpoints_only', False)
  next_checkpoint = checkpoint_every
  rng_devices = [device] if device.type == 'cuda' else []
  best_metrics = None
  history = []
  iteration_writer = None
  if iteration_file is not None:
    iteration_writer = csv.writer(iteration_file)
    iteration_writer.writerow(('iteration', 'epoch', 'batch', 'optimizer_steps', 'split', 'loss', 'accuracy'))
    iteration_file.flush()
  iteration_keys = []
  iteration_values = []
  window_totals = torch.zeros(2, device=device) if checkpoint_only_metrics else None
  window_samples = 0

  def flush_iterations():
    # Transfer a block of metrics together so logging does not synchronize every GPU batch.
    values = torch.stack(iteration_values).cpu().tolist()
    iteration_writer.writerows((*key, 'train', *value) for key, value in zip(iteration_keys, values))
    iteration_file.flush()
    iteration_keys.clear()
    iteration_values.clear()

  def evaluate_dev():
    accuracy, f1, predictions, labels, *_, loss = model_eval(dev_dataloader, model, device)
    if not math.isfinite(loss):
      raise FloatingPointError("Non-finite validation loss")
    return dict(dev_loss=loss, dev_accuracy=float(accuracy), dev_macro_f1=float(f1),
                dev_mae=float(mean_absolute_error(labels, predictions)))

  def save_if_best(metrics):
    nonlocal best_metrics
    if best_metrics is None or metrics[selection_metric] > best_metrics[selection_metric]:
      save_model(model, optimizer, args, metrics, scheduler)
      best_metrics = metrics
      log(f"Saved best checkpoint {args.checkpoint} for epoch {metrics['epoch']} "
          f"at update {metrics['optimizer_steps']}")

  def save_periodic(iteration, metrics):
    nonlocal next_checkpoint
    save_model(model, optimizer, args, dict(metrics, iteration=iteration), scheduler, filename='last.pt')
    update_iteration_curves(Path(args.output), iteration_file.name, iteration,
                            windowed_train=checkpoint_only_metrics)
    next_checkpoint = (iteration // checkpoint_every + 1) * checkpoint_every
    log(f"Saved last.pt and iteration curves at iteration {iteration}")

  log(f"Fine-tuning {sum(p.numel() for p in model.parameters() if p.requires_grad):,} parameters, "
      f"AMP={use_amp}, effective batch={args.batch_size * accumulation}")
  shuffle_probability = getattr(args, 'word_shuffle_prob', 0.0)
  shuffle_span = getattr(args, 'word_shuffle_span', 4)
  shuffle_rng = random.Random(args.seed)
  if shuffle_probability:
    log(f"Word shuffle | probability {shuffle_probability:g} | max span {shuffle_span} words")

  for epoch in range(args.epochs):
    start = time.monotonic()
    last_learning_rate = None
    if device.type == 'cuda':
      torch.cuda.reset_peak_memory_stats(device)
    log(f"Epoch {epoch + 1}/{args.epochs} started")
    model.train()
    augmented_count = 0
    if args.use_rdrop:
      component_sums = torch.zeros(2, device=device, dtype=torch.float64)
    optimizer.zero_grad(set_to_none=True)
    batches = tqdm(train_dataloader, desc=f'train-{epoch}', disable=TQDM_DISABLE)
    for step, batch in enumerate(batches):
      ids = batch['token_ids'].to(device)
      mask = batch['attention_mask'].to(device)
      labels = batch['labels'].to(device)
      intensity_options = {}
      if intensity_scores is not None:
        intensity_options['intensity_targets'] = torch.tensor(
          [intensity_scores[sample_id] for sample_id in batch['sent_ids']],
          dtype=torch.float32, device=device)

      shuffled = None
      if shuffle_probability:
        shuffled = train_dataloader.dataset.shuffled_batch(
          batch['sents'], shuffle_probability, shuffle_span, shuffle_rng, device)
        if shuffled is not None:
          augmented_count += shuffled[2].numel()

      # Normalize by the actual number of examples in this update, including the final partial group.
      if step % accumulation == 0:
        group_size = min(args.batch_size * accumulation, len(train_data) - step * args.batch_size)
      with torch.autocast(device_type=device.type, enabled=use_amp):
        if iteration_writer is None:
          total, task, kl = training_loss(model, ids, mask, labels, args, shuffled, **intensity_options)
        else:
          total, task, kl, logits = training_loss(model, ids, mask, labels, args, shuffled,
                                                  return_logits=True, **intensity_options)
        loss = total / group_size
      if args.use_rdrop:
        component_sums += torch.stack((task.detach(), kl.detach()))
      scaler.scale(loss).backward()
      end_of_epoch = step + 1 == len(train_dataloader)
      iteration = epoch * len(train_dataloader) + step + 1
      update_boundary = (step + 1) % accumulation == 0 or end_of_epoch
      checkpoint_due = checkpoint_every and update_boundary and iteration >= next_checkpoint
      dev_metrics = None
      if update_boundary:
        updates_before_step = optimizer_steps
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        eval_due = (eval_every_updates and optimizer_steps > updates_before_step
                    and optimizer_steps % eval_every_updates == 0)
        if not end_of_epoch and (eval_due or checkpoint_due):
          # DataLoader iteration consumes RNG even in eval mode.
          with torch.random.fork_rng(devices=rng_devices):
            metrics = evaluate_dev()
          metrics.update(epoch=epoch + 1, batch=step + 1, iteration=iteration, optimizer_steps=optimizer_steps,
                         learning_rate=last_learning_rate)
          log(f"Epoch {epoch + 1} | update {optimizer_steps} | dev loss {metrics['dev_loss']:.6f} "
              f"accuracy {metrics['dev_accuracy']:.6f} macro-F1 {metrics['dev_macro_f1']:.6f} "
              f"MAE {metrics['dev_mae']:.6f}")
          if not checkpoint_only_metrics or checkpoint_due:
            save_if_best(metrics)
          dev_metrics = metrics
          model.train()
      if iteration_writer is not None:
        key = (iteration, epoch + 1, step + 1, optimizer_steps)
        correct = model.decode(logits).eq(labels).sum()
        sample_count = labels.numel()
        if checkpoint_only_metrics:
          window_totals[0].add_(total.detach())
          window_totals[1].add_(correct)
          window_samples += sample_count
          if checkpoint_due:
            averages = (window_totals / window_samples).cpu().tolist()
            iteration_writer.writerow((*key, 'train', *averages))
            window_totals.zero_()
            window_samples = 0
        else:
          iteration_keys.append(key)
          iteration_values.append(torch.stack((total.detach().float(), correct.float())) / sample_count)
          if iteration == 1 or len(iteration_keys) >= 20 or end_of_epoch or dev_metrics is not None:
            flush_iterations()
        if dev_metrics is not None and (not checkpoint_only_metrics or checkpoint_due):
          iteration_writer.writerow((*key, 'dev', dev_metrics['dev_loss'], dev_metrics['dev_accuracy']))
          iteration_file.flush()
      if checkpoint_due and not end_of_epoch:
        save_periodic(iteration, dev_metrics)
      if (step + 1) % 100 == 0 or end_of_epoch:
        log(f"Epoch {epoch + 1} | batch {step + 1}/{len(train_dataloader)} | "
            f"elapsed {time.monotonic() - start:.1f}s | AMP scale {scaler.get_scale():g} | "
            f"next LR {optimizer.param_groups[0]['lr']:.6g}")

    if shuffle_probability:
      log(f"Epoch {epoch + 1} | word shuffle augmented {augmented_count}/{len(train_data)} examples")

    # Evaluate both splits with dropout disabled at the same end-of-epoch weights.
    train_acc, train_f1, train_pred, train_true, *_, train_loss = model_eval(train_eval, model, device)
    if not math.isfinite(train_loss):
      raise FloatingPointError("Non-finite training-set evaluation loss")
    dev = evaluate_dev()
    if iteration_writer is not None and (not checkpoint_only_metrics or checkpoint_due):
      iteration_writer.writerow((*key, 'dev', dev['dev_loss'], dev['dev_accuracy']))
      iteration_file.flush()
    metrics = dict(epoch=epoch + 1, train_loss=train_loss, train_accuracy=float(train_acc),
                   train_macro_f1=float(train_f1), dev_loss=dev['dev_loss'],
                   dev_accuracy=dev['dev_accuracy'], dev_macro_f1=dev['dev_macro_f1'],
                   train_mae=float(mean_absolute_error(train_true, train_pred)),
                   dev_mae=dev['dev_mae'],
                   optimizer_steps=optimizer_steps, learning_rate=last_learning_rate,
                   epoch_seconds=time.monotonic() - start,
                   peak_gpu_memory_mib=(torch.cuda.max_memory_allocated(device) / 2**20
                                        if device.type == 'cuda' else None))
    if args.use_rdrop:
      # These averages include dropout and evolving weights, unlike train_loss.
      task_mean, kl_mean = (component_sums / len(train_data)).tolist()
      objective = task_mean + args.rdrop_alpha * kl_mean
      if not math.isfinite(objective):
        raise FloatingPointError("Non-finite R-Drop objective")
      metrics.update(online_task_loss=task_mean, online_symmetric_kl=kl_mean,
                     online_objective=objective)
      log(f"Epoch {epoch + 1} | R-Drop task {task_mean:.6f} symmetric KL {kl_mean:.6f} "
          f"alpha {args.rdrop_alpha} objective {objective:.6f}")
    if epoch == 0:
      writer = csv.DictWriter(metrics_file, fieldnames=metrics.keys())
      writer.writeheader()
    writer.writerow(metrics)
    metrics_file.flush()
    log(f"Epoch {epoch + 1} | train loss {train_loss:.6f} accuracy {train_acc:.6f} macro-F1 {train_f1:.6f}"
        f" MAE {metrics['train_mae']:.6f} | dev loss {dev['dev_loss']:.6f} accuracy {dev['dev_accuracy']:.6f}"
        f" macro-F1 {dev['dev_macro_f1']:.6f} MAE {dev['dev_mae']:.6f}")
    if not checkpoint_only_metrics or checkpoint_due:
      save_if_best(metrics)
    if checkpoint_due or (checkpoint_every and not checkpoint_only_metrics and epoch + 1 == args.epochs):
      save_periodic(iteration, metrics)
    if not checkpoint_only_metrics:
      history.append(metrics)
      update_curves(Path(args.output), history)
  if best_metrics is None:
    log("Training complete before the first configured checkpoint")
    return
  log(f"Training complete | best epoch {best_metrics['epoch']} | "
      f"best dev accuracy {best_metrics['dev_accuracy']:.6f} | best update {best_metrics['optimizer_steps']}")
  if selection_metric != 'dev_accuracy':
    log(f"Checkpoint selection | {selection_metric} {best_metrics[selection_metric]:.6f}")


def sentiment_extensions(settings):
  encoder = settings.get('bidirectional_encoder', BIDIRECTIONAL_DEFAULTS)
  auxiliary = settings.get('auxiliary_losses', AUXILIARY_LOSS_DEFAULTS)
  return {
    'context_encoder': encoder if encoder['enabled'] else None,
    'intensity_head': auxiliary['intensity_hidden_size'] if auxiliary['intensity_weight'] else None,
  }


def load_sentiment_checkpoint(args, device, *, checkpoint_path=None, expected_args=None,
                              initialize_lora=False, initialize_auxiliary=False):
  if checkpoint_path is None:
    checkpoint_path = Path(args.output) / args.checkpoint
  saved = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
  fields = ['num_labels', 'loss', 'max_length', 'pooling', 'classifier']
  if args.classifier == 'mlp':
    fields.append('mlp_hidden_size')
  if args.pooling == 'heinsen':
    fields.extend(ROUTING_DEFAULTS)
  if 'model_size' in saved['args']:
    fields.append('model_size')
  saved_lora = saved['args'].get('fine_tune_mode') == 'lora'
  target_lora = args.fine_tune_mode == 'lora'
  if saved_lora and not target_lora:
    raise ValueError(f"LoRA checkpoint {checkpoint_path} requires fine_tune_mode: lora")
  if target_lora and not saved_lora and not initialize_lora:
    raise ValueError(f"Dense checkpoint {checkpoint_path} must be used as training.init_from to initialize LoRA")
  if saved_lora:
    fields.extend(('lora_rank', 'lora_alpha'))
  expected = {field: getattr(args, field) for field in fields}
  expected.update(expected_args or {})
  for field, value in expected.items():
    if value != saved['args'].get(field):
      raise ValueError(f'Sentiment checkpoint {checkpoint_path} is incompatible with {field}')
  source_extensions = sentiment_extensions(saved['args'])
  target_extensions = sentiment_extensions(vars(args))
  new_modules = []
  for name, target in target_extensions.items():
    source = source_extensions[name]
    if source != target:
      if initialize_auxiliary and source is None and target is not None:
        new_modules.append(name + '.')
      else:
        raise ValueError(f'Sentiment checkpoint {checkpoint_path} is incompatible with {name}')
  model = GPT2SentimentClassifier(args)
  state = saved['model']
  if new_modules:
    new_prefixes = tuple(new_modules)
    if any(name.startswith(new_prefixes) for name in state):
      raise ValueError(f'Sentiment checkpoint {checkpoint_path} has unexpected extension weights')
    initialized = {name: tensor for name, tensor in model.state_dict().items()
                   if name.startswith(new_prefixes)}
    state = {**state, **initialized}
  if target_lora and not saved_lora:
    load_with_new_adapters(model, state)
  else:
    model.load_state_dict(state)
  del saved
  return model.to(device).eval()


def sentiment_digest(args):
  with (Path(args.output) / args.checkpoint).open('rb') as stream:
    return hashlib.file_digest(stream, 'sha256').hexdigest()


def fit_ood(args, *, snapshot=None):
  from ood import calibrate_detector, load_aux_data, make_detector, train_detector

  options = args.ap_ood
  if not options['enabled']:
    raise ValueError('Set ap_ood.enabled=true before fitting or calibrating AP-OOD')
  test_path = Path(args.test).resolve()
  if test_path in (Path(filename).resolve() for filename in (args.train, args.dev, *options['aux_train'])):
    raise ValueError('The test file cannot be used to train or calibrate AP-OOD')
  if {Path(args.train).resolve(), Path(args.dev).resolve()} & {
      Path(filename).resolve() for filename in options['aux_train']}:
    raise ValueError('AUX training files must be separate from SST train and dev')
  batch_size = options['batch_size']
  train_data, _ = load_data(args.train, 'train')
  dev_data = load_data(args.dev, 'valid')
  if len(train_data) < 2 or not dev_data:
    raise ValueError('AP-OOD requires at least two training examples and a nonempty dev set')
  id_loader = make_loader(unlabeled_text(train_data), args, shuffle=snapshot is None, labeled=False,
                          batch_size=batch_size)
  dev_loader = make_loader(unlabeled_text(dev_data), args, labeled=False, batch_size=batch_size)
  aux_loader = None
  if snapshot is None and options['aux_train'] and options['aux_weight']:
    aux_data = load_aux_data(options['aux_train'])
    aux_loader = make_loader(aux_data, args, batch_size=batch_size, shuffle=True, labeled=False)

  device = get_device(args)
  model = load_sentiment_checkpoint(args, device).requires_grad_(False)
  detector = make_detector(model, options, device)
  digest = sentiment_digest(args)
  if snapshot is not None:
    saved = torch.load(snapshot, map_location='cpu', weights_only=True)
    if 'epoch' not in saved or 'threshold' in saved:
      raise ValueError('Use an uncalibrated detector-epoch-*.pt snapshot')
    if saved['sentiment_sha256'] != digest:
      raise ValueError('AP-OOD snapshot was fitted using a different sentiment checkpoint')
    for field in ('num_heads', 'num_queries', 'beta'):
      if saved['options'][field] != options[field]:
        raise ValueError(f'AP-OOD snapshot is incompatible with ap_ood.{field}')
    detector.load_state_dict(saved['detector'])
    source_epoch = saved['epoch']
    del saved
  output = Path(args.output) / options['output']
  output.mkdir(parents=True, exist_ok=False)
  (output / 'run_config.json').write_text(json.dumps(vars(args), ensure_ascii=False, indent=2) + '\n',
                                          encoding='utf-8')

  def save_detector(filename, **metadata):
    temporary = output / f'{filename}.tmp'
    torch.save(dict(detector=detector.state_dict(), options=options,
                    sentiment_sha256=digest, **metadata), temporary)
    temporary.replace(output / filename)

  if snapshot is None:
    with (output / 'training.csv').open('x', encoding='utf-8', newline='') as metrics_file:
      writer = csv.writer(metrics_file)
      writer.writerow(['epoch', 'train_objective'])
      for epoch, objective in train_detector(detector, model.gpt, id_loader, aux_loader, options, device):
        filename = f'detector-epoch-{epoch:03d}.pt'
        save_detector(filename, epoch=epoch, train_objective=objective)
        writer.writerow([epoch, objective])
        metrics_file.flush()
        print(f'AP-OOD epoch {epoch}/{options["epochs"]} | train objective {objective:.6f} '
              f'| saved uncalibrated {filename}', flush=True)
    source_epoch = options['epochs']
  else:
    print(f'AP-OOD calibrating epoch {source_epoch} snapshot {snapshot}', flush=True)

  id_reference_loader = (id_loader if snapshot is not None else
                         DataLoader(id_loader.dataset, batch_size=batch_size, collate_fn=id_loader.collate_fn))
  threshold, accepted = calibrate_detector(detector, model.gpt, id_reference_loader,
                                           dev_loader, options, device)
  save_detector('detector.pt', threshold=threshold, epoch=source_epoch)
  print(f'AP-OOD threshold {threshold:.6g} | dev ID accepted {accepted}/{len(dev_data)} | saved {output}')


@torch.no_grad()
def test(args):
  """Only run predictions when explicitly requested, using the best local checkpoint."""
  device = get_device(args)
  output_dir = Path(args.output)
  model = load_sentiment_checkpoint(args, device)
  detector = threshold = None
  if args.ap_ood['enabled']:
    from ood import load_detector

    output_dir = output_dir / args.ap_ood['output']
    detector, threshold = load_detector(output_dir, model, args.ap_ood, sentiment_digest(args), device)

  compare = detector is not None and args.ap_ood.get('decision_rule') == 'lower_ambiguity'
  dev_ambiguity, test_ambiguity = ([], []) if compare else (None, None)
  dev_loader = make_loader(load_data(args.dev, 'valid'), args)
  dev_acc, dev_f1, dev_pred, _, _, dev_ids, dev_loss = model_eval(dev_loader, model, device,
                                                               detector, threshold,
                                                               ap_ood_options=args.ap_ood,
                                                               ambiguity_rows=dev_ambiguity)
  print(f"Dev loss {dev_loss:.4f} accuracy {dev_acc:.4f} macro-F1 {dev_f1:.4f}")
  if detector is not None:
    print(f'Dev ID rejected: {dev_pred.count(-1)}/{len(dev_pred)} at threshold {threshold:.6g}')
    if compare:
      print(f'Comparing ambiguity with AP-OOD distance scale {args.ap_ood["ambiguity_band"]:g} '
            f'and sentiment margin scale {args.ap_ood["sentiment_min_margin"]:g}')
    elif args.ap_ood['ambiguity_band']:
      print(f'AP-OOD ambiguity band: ±{args.ap_ood["ambiguity_band"]:g}; '
            f'minimum sentiment probability margin: {args.ap_ood["sentiment_min_margin"]:g}')
  test_loader = make_loader(load_data(args.test, 'test'), args, labeled=False)
  test_pred, _, test_ids = model_test_eval(test_loader, model, device, detector, threshold,
                                         ap_ood_options=args.ap_ood, ambiguity_rows=test_ambiguity)
  for filename, sent_ids, predictions, details in ((args.dev_out, dev_ids, dev_pred, dev_ambiguity),
                                                   (args.test_out, test_ids, test_pred, test_ambiguity)):
    path = output_dir / filename
    with path.open('w', encoding='utf-8', newline='') as stream:
      writer = csv.writer(stream, delimiter='\t')
      writer.writerow(['id', 'Predicted_Sentiment'])
      writer.writerows(zip(sent_ids, predictions))
    if details is not None:
      report = path.with_name(f'{path.stem}-uncertainty.csv')
      with report.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['id', 'Predicted_Sentiment', 'ap_ood_score', 'ap_ood_would_reject',
                         'sentiment_margin', 'ap_ood_ambiguity', 'sentiment_ambiguity',
                         'decision_source'])
        writer.writerows((sample_id, prediction, *row)
                         for sample_id, prediction, row in zip(sent_ids, predictions, details, strict=True))
      chosen = [row[-1] for row in details]
      print(f'{filename} | ID {len(predictions) - predictions.count(-1)} | OOD {predictions.count(-1)} '
            f'| AP-OOD chosen {chosen.count("ap_ood")} | sentiment chosen {chosen.count("sentiment")} '
            f'| invalid scores {chosen.count("invalid")} | uncertainty report {report}')


def get_args():
  parser = argparse.ArgumentParser()
  parser.add_argument('--config', help='Path to the experiment YAML')
  mode = parser.add_mutually_exclusive_group()
  mode.add_argument('--predict', action='store_true', help='Predict using the saved checkpoint')
  mode.add_argument('--fit-ood', action='store_true', help='Fit AP-OOD on a saved sentiment checkpoint')
  mode.add_argument('--calibrate-ood', metavar='SNAPSHOT',
                    help='Calibrate an AP-OOD epoch snapshot into a new ap_ood.output directory')
  cli = parser.parse_args()
  args = load_experiment(cli.config)
  args.predict = cli.predict
  args.fit_ood = cli.fit_ood
  args.calibrate_ood = cli.calibrate_ood
  return args


if __name__ == "__main__":
  args = get_args()
  seed_everything(args.seed)
  if args.predict:
    test(args)
  elif args.fit_ood:
    fit_ood(args)
  elif args.calibrate_ood:
    fit_ood(args, snapshot=args.calibrate_ood)
  else:
    train(args)
