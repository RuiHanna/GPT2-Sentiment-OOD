"""Update the experiment plots without opening a desktop window."""

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator


CURVES = {'loss': 'Loss', 'accuracy': 'Accuracy'}


def update_curves(output, history):
  epochs = [row['epoch'] for row in history]
  for metric, label in CURVES.items():
    figure = Figure(figsize=(7, 4), layout='constrained')
    FigureCanvasAgg(figure)
    axes = figure.subplots()
    for split, name in (('train', 'Train'), ('dev', 'Validation')):
      axes.plot(epochs, [row[f'{split}_{metric}'] for row in history], marker='o', label=name)
    axes.set(xlabel='Epoch', ylabel=label)
    axes.xaxis.set_major_locator(MaxNLocator(integer=True))
    if metric == 'accuracy':
      axes.set_ylim(0, 1)
    axes.grid(alpha=0.25)
    axes.legend()
    filename = output / f'{metric}_curve.png'
    temporary = filename.with_suffix('.png.tmp')
    figure.savefig(temporary, format='png', dpi=140)
    temporary.replace(filename)
    figure.clear()
