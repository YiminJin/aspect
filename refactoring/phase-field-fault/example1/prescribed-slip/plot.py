"""Plot final ordinary and diagnostic junction profiles from the four fresh replays."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from crop import profile, VP


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(8, 3.5), layout="constrained")
    for ax, mesh in zip(axes, ("coarse", "fine")):
        for case, color, title in (("A", "#276594", "All stations free"), ("B", "#b95215", "Prescribed deep creep")):
            name = f"{case}-{mesh}"
            reference, data = [profile(folder/name/"output", 8) for folder in (args.archive, args.replay)]
            j = len(data)//2
            x = data[:, 1]-data[j, 1]
            keep = abs(x) <= 65.
            ax.plot(x[keep], data[keep, 4]/VP, "o-", lw=1.6, ms=4.5, color=color, label=title)
            ax.plot(x[keep], reference[keep, 4]/VP, "+", color="black", ms=5., mew=.75,
                    label="Archived solve" if case == "B" else None)
        ax.axvline(0, color=".55", lw=.8, ls="--")
        ax.set(title=f"{mesh.capitalize()} grid, {x[j]-x[j-1]:.2f} m station spacing",
               xlabel="Distance down dip from junction (m)", xlim=(-62, 28), ylim=(.923,1.008))
        ax.grid(axis="y", alpha=.2)
    axes[0].set_ylabel("Slip speed / plate speed")
    axes[0].legend(loc="upper left", fontsize=8)
    fig.savefig(args.output, dpi=200)


if __name__ == "__main__":
    main()
