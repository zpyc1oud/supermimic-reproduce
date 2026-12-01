"""Build the report's vector figures from the archived evaluation records."""
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT.parent / 'results'
NAVY, TEAL, RUST, GRAY = '#182e43', '#166b70', '#a45137', '#748491'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'pdf.fonttype': 42,
                     'axes.labelcolor': NAVY, 'text.color': NAVY,
                     'xtick.color': NAVY, 'ytick.color': NAVY, 'axes.edgecolor': GRAY})


def finish(fig, axes, name):
    for ax in axes:
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', color='#dde5e9', linewidth=.6)
        ax.set_axisbelow(True)
    fig.savefig(ROOT / (name + '.pdf'), bbox_inches='tight', pad_inches=.05)
    plt.close(fig)


with (RESULTS / 'lafan1/checkpoint_summary.csv').open(newline='') as fp:
    rows = list(csv.DictReader(fp))
hours = [float(r['train_seconds']) / 3600 for r in rows]
fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.03), layout='constrained')
for ax in axes:
    ax.axvline(1.2, color=GRAY, linestyle=':', linewidth=1)
    ax.set(xlim=(0, 3.06), xlabel='Training time (h)')
axes[0].axhline(.82, color=RUST, linestyle='--', linewidth=1, label='Paper target: 0.82')
axes[0].plot(hours, [float(r['mean_return']) for r in rows], 'o-', ms=3, lw=1.5, color=TEAL)
axes[0].set(ylabel='Mean normalized return', ylim=(0, 1))
axes[0].legend(loc='lower right', frameon=False, fontsize=8)
axes[1].plot(hours, [int(r['failures']) for r in rows], 'o-', ms=3, lw=1.5, color=NAVY)
axes[1].set(ylabel='Early terminations (of 40)', ylim=(-2, 42))
finish(fig, axes, 'learning_curve')

rows = [json.loads(p.read_text()) for p in sorted((RESULTS / 'gradient').glob('[0-9]*.json'))]
groups = {(r['seed'], r['arm']): r for r in rows}
seeds = sorted({r['seed'] for r in rows})
fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.13), layout='constrained')
for ax, metric, ylabel in zip(axes, ('imagined_objective', 'mean_return'),
                              ('Imagined objective', 'MuJoCo normalized return'), strict=True):
    values = np.array([[groups[(seed, arm)][metric] for arm in ('no_update', 'scrambled', 'bptt')]
                       for seed in seeds])
    for v in values:
        ax.plot(range(3), v, 'o-', color=GRAY, linewidth=.8, markersize=3, alpha=.7)
    ax.plot(range(3), values.mean(axis=0), 'D-', color=TEAL, markersize=5, linewidth=1.7)
    ax.set(xticks=range(3), xticklabels=('No update', 'Scrambled', 'BPTT'), ylabel=ylabel, xlim=(-.24, 2.24))
    ax.yaxis.set_major_locator(MaxNLocator(5))
finish(fig, axes, 'gradient_ablation')
