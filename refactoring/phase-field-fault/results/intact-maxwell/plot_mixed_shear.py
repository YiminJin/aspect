"""Plot the independent and observed mixed directions in the cut ridge cell."""
import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('ridge_growing', type=Path)
    parser.add_argument('figure', type=Path)
    args = parser.parse_args()
    points = {0: [], 1: []}
    for shard in sorted(args.ridge_growing.glob('native-*.csv')):
        with shard.open() as stream:
            for row in csv.DictReader(stream):
                x, y = float(row['x']), float(row['y'])
                if .25 < x < .375 and .375 < y < .5:
                    points[int(row['strip'])].append((y, float(row['mixed_rate'])))
    if not all(points.values()):
        parser.error('Both sides of the first strip boundary must contribute')

    y = np.linspace(.375, .5, 401)
    phase = .2 * (1 - 8 * abs(y - .5))**2
    compliance = 4 * phase * (1 + phase) / (1 - phase)**2
    independent_rate = compliance / (1 + compliance) * (y - .5)
    fig, ax = plt.subplots(figsize=(6.0, 3.55), layout='constrained')
    ax.plot(y, independent_rate, color='#334555', label='Independent integral')
    for strip, marker, color in [(0, 'o', '#146076'), (1, '+', '#aa481c')]:
        coords, rate = np.array(points[strip]).T
        ax.plot(coords, rate, marker=marker, linestyle='none', markerfacecolor='none',
                markersize=8 if strip == 0 else 7, color=color, label=f'Strip {strip}, native quadrature')
    ax.set(xlabel='Height in cut cell (m)', ylabel='Engineering slip-rate derivative (s⁻¹)',
           xticks=[.375, .400, .425, .450, .475, .500])
    ax.grid(axis='y', alpha=.25)
    ax.legend(frameon=False, fontsize=9, loc='lower left')
    fig.savefig(args.figure, dpi=180)


if __name__ == '__main__':
    main()
