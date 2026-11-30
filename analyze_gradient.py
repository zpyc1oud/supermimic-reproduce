"""Summarize matched intervention results without treating clips as independent seeds."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def analyze(directory: Path, output: Path) -> None:
    rows = [json.loads(p.read_text()) for p in sorted(directory.glob('[0-9]*.json'))]
    arms = ('no_update', 'scrambled', 'bptt')
    groups = {(row['seed'], row['arm']): row for row in rows}
    seeds = sorted({row['seed'] for row in rows})
    if len(seeds) != 3 or len(groups) != 9 or any(len(row['clips']) != 40 for row in rows):
        raise ValueError('Expected three complete seeds, three arms, and 40 clips per arm')
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout='constrained')
    lines = ['# Gradient-direction ablation', '',
             '| Metric | Seed | No update | Scrambled | BPTT | BPTT − scrambled |',
             '| --- | ---: | ---: | ---: | ---: | ---: |']
    for axis, metric, title in zip(axes, ('imagined_objective', 'mean_return'),
                                   ('Held-out imagined objective', 'Full-clip simulator return'), strict=True):
        values = np.array([[groups[(seed, arm)][metric] for arm in arms] for seed in seeds])
        for seed, (baseline, random, exact) in zip(seeds, values, strict=True):
            lines.append(f'| {title} | {seed} | {baseline:.5f} | {random:.5f} | {exact:.5f} | {exact-random:+.5f} |')
        differences = values[:, 2] - values[:, 1]
        lines.append(f'| {title} | Mean | {values[:,0].mean():.5f} | {values[:,1].mean():.5f} | {values[:,2].mean():.5f} | {differences.mean():+.5f} |')
        for row in values:
            axis.plot(range(3), row, 'o-', alpha=.42, color='#587680')
        axis.plot(range(3), values.mean(axis=0), 'D-', color='#133e5b', linewidth=2)
        axis.set(xticks=range(3), xticklabels=('No update', 'Scrambled', 'BPTT'), title=title)
        axis.grid(axis='y', alpha=.2)
    lines += ['', 'Each line in the figure is one paired seed. The same initial actor, frozen world model and critic, replay batches, horizon, and Euclidean step size are used in both update arms. Only gradient signs differ.', '',
              'This is a local intervention at one checkpoint. It tests whether the exact gradient direction helps short-horizon policy improvement under this experimental setup. It does not estimate all sources of the end-to-end speedup over PPO or test generalization to unseen motions.']
    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output / 'gradient_ablation.png', dpi=180)
    (output / 'gradient_analysis.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('directory', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    analyze(args.directory, args.output)
