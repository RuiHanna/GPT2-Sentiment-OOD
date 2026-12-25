"""Update the experiment plots without opening a desktop window."""

import csv

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator


CURVES = {'loss': 'Loss', 'accuracy': 'Accuracy'}


def _write_curves(output, series, xlabel, prefix='', title=None):
  for metric, label in CURVES.items():
    figure = Figure(figsize=(7, 4), layout='constrained')
    FigureCanvasAgg(figure)
    axes = figure.subplots()
    for name, xs, ys, style in series(metric):
      axes.plot(xs, ys, label=name, **style)
    axes.set(xlabel=xlabel, ylabel=label, title=title)
    axes.xaxis.set_major_locator(MaxNLocator(integer=True))
    if metric == 'accuracy':
      axes.set_ylim(0, 1)
    axes.grid(alpha=0.25)
    axes.legend()
    filename = output / f'{prefix}{metric}_curve.png'
    temporary = filename.with_suffix('.png.tmp')
    figure.savefig(temporary, format='png', dpi=140)
    temporary.replace(filename)
    figure.clear()


def update_curves(output, history):
  epochs = [row['epoch'] for row in history]

  def series(metric):
    for split, name in (('train', 'Train'), ('dev', 'Validation')):
      yield name, epochs, [row[f'{split}_{metric}'] for row in history], {'marker': 'o'}

  _write_curves(output, series, 'Epoch')


def update_iteration_curves(output, metrics_file, iteration, *, windowed_train=False):
  splits = {'train': [], 'dev': []}
  with open(metrics_file, encoding='utf-8', newline='') as stream:
    for row in csv.DictReader(stream):
      splits[row['split']].append(row)

  def series(metric):
    train_label = 'Train (window mean)' if windowed_train else 'Train (per batch)'
    train_style = {'linewidth': 0.8, 'alpha': 0.55}
    if windowed_train:
      train_style.update(alpha=0.7, marker='o', markersize=3)
    for split, name, style in (
        ('train', train_label, train_style),
        ('dev', 'Validation', {'marker': 'o', 'markersize': 3}),
    ):
      rows = splits[split]
      yield name, [int(row['iteration']) for row in rows], [float(row[metric]) for row in rows], style

  _write_curves(output, series, 'Iteration (training batch)', 'iteration_', f'Through iteration {iteration:,}')
