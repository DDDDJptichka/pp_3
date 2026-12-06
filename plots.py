from pathlib import Path
import csv
import matplotlib.pyplot as plt
import numpy as np
from experiment import NAMES, STEPS, rate

folder = Path(__file__).resolve().parent

with (folder / 'history.csv').open() as f:
    history = list(csv.DictReader(f))

colors = ['#21558a', '#a94712', '#16745d']
styles = ['-', '--', '-.']
fig, axes = plt.subplots(2, 1, figsize=(7.1, 6.0), layout='constrained')
steps = np.arange(STEPS)

for name, color, style in zip(NAMES, colors, styles):
    axes[0].plot(steps + 1, [rate(name, t) for t in steps], style, color=color, label=name)
    curves = np.array([float(r['validation_loss']) for r in history if r['schedule'] == name]).reshape(-1, 101)
    axes[1].plot(np.arange(0, STEPS+1, 10), curves.mean(axis=0), style, color=color, label=name)

axes[0].set(xlabel='Номер обновления весов', ylabel='Скорость обучения', ylim=(-0.012, 0.222))
axes[1].set(xlabel='Число выполненных обновлений', ylabel='Validation loss (лог. шкала)', yscale='log')
axes[1].set_yticks([0.1, 0.2, 0.4, 0.8, 1.6, 2.4], ['0,1', '0,2', '0,4', '0,8', '1,6', '2,4'])

for ax in axes:
    ax.set_xlim(0, STEPS)
    ax.grid(alpha=.22)
    ax.legend(frameon=False)
    ax.spines[['top','right']].set_visible(False)

fig.savefig(folder / 'curves.png', dpi=210)

