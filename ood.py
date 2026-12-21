"""Train and calibrate the AP-OOD head on fixed GPT-2 token features."""

import csv
import math
import sys
from pathlib import Path

import torch
from tqdm import tqdm

from modules.ap_ood import APOOD


def load_aux_data(paths):
  data = []
  for filename in paths:
    path = Path(filename)
    with path.open(encoding='utf-8-sig', newline='') as stream:
      extension = path.suffix.lower()
      if extension == '.txt':
        sentences = stream
      elif extension in ('.csv', '.tsv'):
        rows = csv.DictReader(stream, delimiter=',' if extension == '.csv' else '\t')
        if 'sentence' not in (rows.fieldnames or []):
          raise ValueError(f'{path} must have a sentence column')
        sentences = (row['sentence'] or '' for row in rows)
      else:
        raise ValueError(f'Unsupported AUX format: {path}. Use .csv, .tsv or .txt')
      start = len(data)
      for index, sentence in enumerate(sentences, 1):
        sentence = sentence.strip().lower()
        if sentence:
          data.append((sentence, f'{path.name}:{index}'))
      if len(data) == start:
        raise ValueError(f'No usable AUX sentences in {path}')
  return data


def make_detector(model, options, device):
  return APOOD(model.gpt.config.hidden_size, options['num_heads'], options['num_queries'],
               options['beta']).to(device)


@torch.no_grad()
def token_features(gpt, batch, device):
  mask = batch['attention_mask'].to(device)
  tokens = gpt(batch['token_ids'].to(device), mask)['last_hidden_state']
  return tokens, mask


def train_detector(detector, gpt, id_loader, aux_loader, options, device):
  optimizer = torch.optim.Adam(detector.parameters(), lr=options['learning_rate'])
  epochs = options['epochs']
  show_progress_bar = sys.stderr.isatty()
  for epoch in range(1, epochs + 1):
    auxiliary_batches = iter(aux_loader) if aux_loader is not None else None
    objective_sum = 0.0
    sample_count = 0
    batches = tqdm(id_loader, desc=f'AP-OOD epoch {epoch}/{epochs}', unit='batch',
                   disable=not show_progress_bar)
    for step, batch in enumerate(batches, 1):
      aux = None
      count = len(batch['token_ids'])
      if auxiliary_batches is not None:
        aux_batch = next(auxiliary_batches, None)
        if aux_batch is None:
          auxiliary_batches = iter(aux_loader)
          aux_batch = next(auxiliary_batches)
        aux = token_features(gpt, aux_batch, device)
        count += len(aux[0])
      optimizer.zero_grad(set_to_none=True)
      loss = detector.training_objective(*token_features(gpt, batch, device), aux=aux,
                                         aux_weight=options['aux_weight'])
      value = loss.item()
      if not math.isfinite(value):
        raise FloatingPointError('Non-finite AP-OOD training objective')
      loss.backward()
      optimizer.step()
      objective_sum += value * count
      sample_count += count
      objective = objective_sum / sample_count
      if show_progress_bar:
        batches.set_postfix(objective=f'{objective:.6f}', refresh=False)
      elif step == 1 or step % 100 == 0:
        print(f'AP-OOD epoch {epoch}/{epochs} | batch {step}/{len(id_loader)} | '
              f'train objective {objective:.6f}', flush=True)
    yield epoch, objective_sum / sample_count


@torch.no_grad()
def calibrate_detector(detector, gpt, id_loader, dev_loader, options, device):
  detector.eval()
  for batch in id_loader:
    detector.update_reference(*token_features(gpt, batch, device))
  scores = torch.cat([detector(*token_features(gpt, batch, device)).cpu() for batch in dev_loader])
  if not torch.isfinite(scores).all():
    raise FloatingPointError('Non-finite AP-OOD calibration scores')
  threshold = options['threshold']
  if threshold is None:
    # Choose the smallest observed cutoff accepting at least the requested fraction of dev ID.
    rank = math.ceil(options['id_acceptance'] * scores.numel())
    threshold = scores.kthvalue(rank).values.item()
  return threshold, int((scores <= threshold).sum())


def load_detector(output, model, options, sentiment_digest, device):
  saved = torch.load(output / 'detector.pt', map_location='cpu', weights_only=True)
  if saved['sentiment_sha256'] != sentiment_digest:
    raise ValueError('AP-OOD detector was fitted using a different sentiment checkpoint')
  # Use the fitted architecture and temperature. The YAML can override the cutoff.
  detector = make_detector(model, saved['options'], device)
  detector.load_state_dict(saved['detector'])
  threshold = options['threshold'] if options['threshold'] is not None else saved['threshold']
  return detector.eval(), threshold
