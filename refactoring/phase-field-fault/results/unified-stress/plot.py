"""Plot the final shear transect and slip profile from the two BP3 runs."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tables", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    shear = np.genfromtxt(args.tables/"shear.csv", delimiter=",", names=True)
    speed = np.genfromtxt(args.tables/"speed.csv", delimiter=",", names=True)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.3), layout="constrained")
    # Separate patch traces; join the two samples only within their patch.
    for target, scale, old_name, new_name, xlabel, ylabel, data in (
            (axes[0], 1.e-3, "reference_xy_Pa", "canonical_xy_Pa",
             "Horizontal position at y = 62.5 m (m)", "Shear stress perturbation (kPa)", shear),
            (axes[1], 1.e9, "reference_m_s", "canonical_m_s",
             "Distance down dip (m)", "Fault slip rate (nm/s)", speed)):
        x = data["x_m"] if target == axes[0] else data["station_m"]
        old, new = data[old_name]*scale, data[new_name]*scale
        if target == axes[0]:
            # Two samples per patch, with NaNs preventing across-face joins.
            old_x = np.insert(x.reshape(-1,2), 2, np.nan, axis=1).ravel()
            old_y = np.insert(old.reshape(-1,2), 2, np.nan, axis=1).ravel()
        else:
            old_x, old_y = x, old
        target.plot(old_x, old_y, color="#305673", lw=1.6, label="Previous transport-on run")
        target.plot(x, new, "o", ms=3.2, mew=.8, mfc="none", mec="#b44f14", label="Unified SSPRK3 input")
        target.set(xlabel=xlabel, ylabel=ylabel)
        target.spines[["top", "right"]].set_visible(False)
    axes[1].legend(frameon=False, fontsize=8)
    fig.suptitle(f"BP3 contact crop after two restarts · {speed['time_s'][0]:,.3f} s")
    fig.savefig(args.output, dpi=180)


if __name__ == "__main__":
    main()
