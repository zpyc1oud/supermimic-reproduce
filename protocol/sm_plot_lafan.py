import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt


def plot(summary: Path, destination: Path) -> None:
    with summary.open(newline='') as fp:
        rows = list(csv.DictReader(fp))
    rows.sort(key=lambda row: float(row['train_seconds']))
    hours = [float(row['train_seconds']) / 3600 for row in rows]
    scores = [float(row['mean_return']) for row in rows]
    failures = [int(row['failures']) for row in rows]

    fig, (reward_axis, failure_axis) = plt.subplots(
        2, 1, layout='constrained', sharex=True, figsize=(8, 5.3),
        gridspec_kw={'height_ratios': [2, 1]},
    )
    reward_axis.plot(hours, scores, '.-', color='#146467', label='Reproduction')
    reward_axis.axhline(0.82, linestyle='--', linewidth=1, color='#a34f28',
                        label='Paper reference (0.82)')
    reward_axis.legend(loc='lower right', frameon=False)
    reward_axis.set(title='SuperMimic on LAFAN1 (40 motions, one H100)',
                    ylabel='Mean normalized return')
    failure_axis.plot(hours, failures, '.-', color='#146467')
    failure_axis.set(xlabel='Training time (hours)', ylabel='Failed motions', ylim=(-1, 41))
    for axis in (reward_axis, failure_axis):
        axis.axvline(1.2, linestyle=':', linewidth=1, color='#a34f28')
        axis.spines[['top', 'right']].set_visible(False)
        axis.grid(axis='y', alpha=0.18)
    fig.savefig(destination, dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('summary', type=Path)
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    plot(args.summary, args.destination)
