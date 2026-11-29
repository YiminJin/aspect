#!/usr/bin/env python3
"""Plot common-clock sliding and the fixed-phase storage traction."""
import argparse
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def select(rows, case, route):
    return [r for r in rows if r["case"]==case and r["route"]==route]


def values(records, field):
    return np.array([float(row[field]) for row in records])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv")
    parser.add_argument("figure")
    args = parser.parse_args()
    with open(args.csv) as stream:
        data = list(csv.DictReader(stream))
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.6), layout="constrained")
    colors = {"mature":"#176292", "growing":"#b14725"}
    for route in colors:
        color = colors[route]
        rows = select(data,"uniform-8",route)
        duration = float(rows[0]["time_s"])
        t = values(rows,"time_s") - (duration/2 if route=="growing" else 0.)
        axes[0].plot(t*1000, values(rows,"mean_rate_m_s"), "o-", color=color,
                     ms=3, label="Mature endpoint" if route=="mature" else "Growing midpoint")
        excess = values(rows,"assembled_shear_work_Pa_m2") - values(rows,"resistance_Pa")
        axes[1].plot(t*1000, excess, "o-", color=color, ms=3)
        spacing, rates = [], []
        for n in (4,8,16):
            ridge = select(data,f"ridge-{n}",route)[-1]
            spacing.append(1/n)
            rates.append(float(ridge["mean_rate_m_s"]))
        axes[2].plot(spacing, rates, "o-", color=color, ms=4)
    axes[0].set(xlabel="Physical rate clock (ms)", ylabel="Mean fault speed (m/s)",
                title="Uniform band")
    axes[0].legend(fontsize=8)
    axes[1].set(xlabel="Mechanical evaluation clock (ms)", ylabel="Shear traction − resistance (Pa)",
                title="Uniform band")
    axes[2].set(xlabel="Bulk cell width (m)", ylabel="Mean rate for final step (m/s)",
                xticks=[.25,.125,.0625], title="Compact AT1 ridge at 25 ms")
    axes[2].invert_xaxis()
    for ax in axes:
        ax.spines[["right","top"]].set_visible(False)
        ax.grid(axis="y",color=".9")
    fig.savefig(args.figure,dpi=170)


if __name__ == "__main__":
    main()
