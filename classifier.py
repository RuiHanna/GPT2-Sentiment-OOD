#!/usr/bin/env python3

"""SST-5 sentiment classification with the course GPT-2 implementation."""

import argparse
import csv
from datetime import datetime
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
from transformers import GPT2Tokenizer
from sklearn.metrics import f1_score, accuracy_score, mean_absolute_error

from config import load_experiment
from models.gpt2 import GPT2Model
from modules.attention_pooling import AttentionPooling
from modules.coral import CoralHead, coral_decode, coral_loss
from modules.rdrop import symmetric_kl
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
  """Classify the last valid token or an attention-weighted GPT-2 representation."""

  def __init__(self, config):
    super().__init__()
    self.num_labels = config.num_labels
    self.loss_type = config.loss
    self.gpt = GPT2Model.from_pretrained(model=config.pretrained, local_files_only=True)
    if config.max_length > self.gpt.config.max_position_embeddings:
      raise ValueError("max_length exceeds the GPT-2 position embedding table")
    self.frozen = config.fine_tune_mode == 'last-linear-layer'
    self.gpt.requires_grad_(not self.frozen)
    self.gpt.config.gradient_checkpointing = config.gradient_checkpointing
    hidden_size = self.gpt.config.hidden_size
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
    self.pooling = AttentionPooling(hidden_size) if config.pooling == 'attention' else None
    self.train()

  def train(self, mode=True):
    super().train(mode)
    if self.frozen:
      self.gpt.eval()
    return self

  def forward(self, input_ids, attention_mask, return_features=False):
    """Return K class or K-1 cumulative logits, optionally with token features."""
    features = self.gpt(input_ids, attention_mask)
    pooled = features['last_token']
    if self.pooling is not None:
      pooled = self.pooling(features['last_hidden_state'], attention_mask)
    logits = self.classifier(self.dropout(pooled))
    if return_features:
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
    encoding = self.tokenizer(sents, return_tensors='pt', padding=True,
                              truncation=True, max_length=self.p.max_length)
    return encoding['input_ids'], encoding['attention_mask']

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
    with open(filename, encoding='utf-8', newline='') as fp:
      for record in csv.DictReader(fp, delimiter='\t'):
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
def model_eval(dataloader, model, device):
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

    logits = model(b_ids, b_mask)
    total_loss += model.compute_loss(logits, b_labels.to(device), reduction='sum').item()
    preds = model.decode(logits).cpu().tolist()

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
def model_test_eval(dataloader, model, device):
  model.eval()  # Switch to eval model, will turn off randomness like dropout.
  y_pred = []
  sents = []
  sent_ids = []
  for step, batch in enumerate(tqdm(dataloader, desc=f'eval', disable=TQDM_DISABLE)):
    b_ids, b_mask, b_sents, b_sent_ids = batch['token_ids'], batch['attention_mask'], \
                                         batch['sents'], batch['sent_ids']

    b_ids = b_ids.to(device)
    b_mask = b_mask.to(device)

    logits = model(b_ids, b_mask)
    preds = model.decode(logits).cpu().tolist()

    y_pred.extend(preds)
    sents.extend(b_sents)
    sent_ids.extend(b_sent_ids)

  return y_pred, sents, sent_ids


def get_device(args):
  if args.device == 'auto':
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
  return torch.device(args.device)


def make_loader(data, args, *, shuffle=False, labeled=True):
  if labeled and any(not 0 <= label < args.num_labels for _, label, _ in data):
    raise ValueError(f"Sentiment labels must be between 0 and {args.num_labels - 1}")
  dataset = (SentimentDataset if labeled else SentimentTestDataset)(data, args)
  batch_size = args.batch_size if shuffle else args.eval_batch_size
  return DataLoader(dataset, shuffle=shuffle, batch_size=batch_size, collate_fn=dataset.collate_fn)


def save_model(model, optimizer, args, metrics):
  filepath = Path(args.output) / args.checkpoint
  filepath.parent.mkdir(parents=True, exist_ok=True)
  temporary = filepath.with_suffix(filepath.suffix + '.tmp')
  torch.save({'model': model.state_dict(), 'optim': optimizer.state_dict(),
              'args': vars(args), 'epoch': metrics['epoch'], 'metrics': metrics}, temporary)
  temporary.replace(filepath)


def training_loss(model, ids, mask, labels, args):
  """Return batch sums. The caller normalizes by the actual accumulation group size."""
  first = model(ids, mask)
  task = model.compute_loss(first, labels, reduction='sum')
  if not args.use_rdrop:
    return task, task, None

  second = model(ids, mask)
  task = 0.5 * (task + model.compute_loss(second, labels, reduction='sum'))
  kl = symmetric_kl(first, second, model.loss_type).sum()
  return task + args.rdrop_alpha * kl, task, kl


def train(args):
  output = Path(args.output)
  output.mkdir(parents=True, exist_ok=True)
  for name in (args.checkpoint, args.log, args.metrics):
    if (output / name).exists():
      raise FileExistsError(f"Existing run at {output / name}. Choose a new paths.output in the YAML.")
  with (output / args.log).open('w', encoding='utf-8') as log_file, \
       (output / args.metrics).open('w', encoding='utf-8', newline='') as metrics_file:
    def log(message):
      line = f"{datetime.now().isoformat(timespec='seconds')}  {message}"
      print(line, flush=True)
      print(line, file=log_file, flush=True)

    log(json.dumps(vars(args), ensure_ascii=False, sort_keys=True))
    try:
      _train(args, log, metrics_file)
    except Exception as error:
      log(f"Training failed: {error!r}")
      raise


def _train(args, log, metrics_file):
  device = get_device(args)
  train_data, num_labels = load_data(args.train, 'train')
  if num_labels != args.num_labels:
    raise ValueError(f"Expected {args.num_labels} sentiment labels, got {num_labels}")
  train_dataloader = make_loader(train_data, args, shuffle=True)
  train_eval = DataLoader(train_dataloader.dataset, batch_size=args.eval_batch_size,
                          collate_fn=train_dataloader.collate_fn)
  dev_dataloader = make_loader(load_data(args.dev, 'valid'), args)
  hardware = torch.cuda.get_device_name(device) if device.type == 'cuda' else str(device)
  log(f"PyTorch {torch.__version__} | {hardware} | train={len(train_data)} dev={len(dev_dataloader.dataset)}")

  model = GPT2SentimentClassifier(args).to(device)
  optimizer = AdamW((p for p in model.parameters() if p.requires_grad),
                    lr=args.learning_rate, weight_decay=args.weight_decay)
  use_amp = args.fp16 and device.type == 'cuda'
  scaler = torch.amp.GradScaler('cuda', enabled=use_amp)
  accumulation = args.gradient_accumulation_steps
  best_dev_acc = -1.0
  best_epoch = None
  log(f"Fine-tuning {sum(p.numel() for p in model.parameters() if p.requires_grad):,} parameters, "
      f"AMP={use_amp}, effective batch={args.batch_size * accumulation}")

  for epoch in range(args.epochs):
    start = time.monotonic()
    log(f"Epoch {epoch + 1}/{args.epochs} started")
    model.train()
    if args.use_rdrop:
      component_sums = torch.zeros(2, device=device, dtype=torch.float64)
    optimizer.zero_grad(set_to_none=True)
    batches = tqdm(train_dataloader, desc=f'train-{epoch}', disable=TQDM_DISABLE)
    for step, batch in enumerate(batches):
      ids = batch['token_ids'].to(device)
      mask = batch['attention_mask'].to(device)
      labels = batch['labels'].to(device)

      # Normalize by the actual number of examples in this update, including the final partial group.
      if step % accumulation == 0:
        group_size = min(args.batch_size * accumulation, len(train_data) - step * args.batch_size)
      with torch.autocast(device_type=device.type, enabled=use_amp):
        total, task, kl = training_loss(model, ids, mask, labels, args)
        loss = total / group_size
      if args.use_rdrop:
        component_sums += torch.stack((task.detach(), kl.detach()))
      scaler.scale(loss).backward()
      if (step + 1) % accumulation == 0 or step + 1 == len(train_dataloader):
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
      if (step + 1) % 100 == 0 or step + 1 == len(train_dataloader):
        log(f"Epoch {epoch + 1} | batch {step + 1}/{len(train_dataloader)} | "
            f"elapsed {time.monotonic() - start:.1f}s | AMP scale {scaler.get_scale():g}")

    # Evaluate both splits with dropout disabled at the same end-of-epoch weights.
    train_acc, train_f1, train_pred, train_true, *_, train_loss = model_eval(train_eval, model, device)
    dev_acc, dev_f1, dev_pred, dev_true, *_, dev_loss = model_eval(dev_dataloader, model, device)
    if not (math.isfinite(train_loss) and math.isfinite(dev_loss)):
      raise FloatingPointError("Non-finite evaluation loss")
    metrics = dict(epoch=epoch + 1, train_loss=train_loss, train_accuracy=float(train_acc),
                   train_macro_f1=float(train_f1), dev_loss=dev_loss, dev_accuracy=float(dev_acc),
                   dev_macro_f1=float(dev_f1),
                   train_mae=float(mean_absolute_error(train_true, train_pred)),
                   dev_mae=float(mean_absolute_error(dev_true, dev_pred)),
                   optimizer_steps=optimizer.state[next(model.classifier.parameters())]['step'])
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
        f" MAE {metrics['train_mae']:.6f} | dev loss {dev_loss:.6f} accuracy {dev_acc:.6f}"
        f" macro-F1 {dev_f1:.6f} MAE {metrics['dev_mae']:.6f}")
    if dev_acc > best_dev_acc:
      best_dev_acc = dev_acc
      best_epoch = epoch + 1
      save_model(model, optimizer, args, metrics)
      log(f"Saved best checkpoint {args.checkpoint} for epoch {best_epoch}")
  log(f"Training complete | best epoch {best_epoch} | best dev accuracy {best_dev_acc:.6f}")


@torch.no_grad()
def test(args):
  """Only run predictions when explicitly requested, using the best local checkpoint."""
  device = get_device(args)
  output_dir = Path(args.output)
  saved = torch.load(output_dir / args.checkpoint, map_location='cpu', weights_only=True)
  if args.loss != saved['args']['loss']:
    raise ValueError("Use the same loss and decoding rule for prediction as for training")
  if args.max_length != saved['args']['max_length']:
    raise ValueError("Use the same max_length for prediction as for training")
  if args.pooling != saved['args']['pooling']:
    raise ValueError("Use the same pooling mode for prediction as for training")
  if args.classifier != saved['args']['classifier'] or (
      args.classifier == 'mlp' and args.mlp_hidden_size != saved['args']['mlp_hidden_size']):
    raise ValueError("Use the same classifier type and hidden size for prediction as for training")
  model = GPT2SentimentClassifier(args)
  model.load_state_dict(saved['model'])
  del saved
  model.to(device)

  dev_loader = make_loader(load_data(args.dev, 'valid'), args)
  dev_acc, dev_f1, dev_pred, _, _, dev_ids, dev_loss = model_eval(dev_loader, model, device)
  print(f"Dev loss {dev_loss:.4f} accuracy {dev_acc:.4f} macro-F1 {dev_f1:.4f}")
  test_loader = make_loader(load_data(args.test, 'test'), args, labeled=False)
  test_pred, _, test_ids = model_test_eval(test_loader, model, device)
  for filename, sent_ids, predictions in ((args.dev_out, dev_ids, dev_pred),
                                          (args.test_out, test_ids, test_pred)):
    with (output_dir / filename).open('w', encoding='utf-8', newline='') as stream:
      writer = csv.writer(stream, delimiter='\t')
      writer.writerow(['id', 'Predicted_Sentiment'])
      writer.writerows(zip(sent_ids, predictions))


def get_args():
  parser = argparse.ArgumentParser()
  parser.add_argument('--config', help='Path to the experiment YAML')
  parser.add_argument('--predict', action='store_true', help='Predict using the saved checkpoint')
  cli = parser.parse_args()
  args = load_experiment(cli.config)
  args.predict = cli.predict
  return args


if __name__ == "__main__":
  args = get_args()
  seed_everything(args.seed)
  if args.predict:
    test(args)
  else:
    train(args)
