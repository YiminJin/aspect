"""Plot the five accepted rates and the production Newton action checks."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def plot(results, out):
    fig, (rates, action) = plt.subplots(1,2, figsize=(9.2,3.8), layout="constrained")
    for tag, label, style, color in (("picard","Picard","-","#264f73"),
                                      ("newton-from-picard","Coupled Newton","o","#c56d12")):
        rows = read(results/tag/"output/material-2-surface-0.csv")
        rates.plot([float(r["x"]) for r in rows], [float(r["V_m_s"]) for r in rows],
                   style, label=label, color=color, markerfacecolor="none", markersize=7)
    rates.set_title("Accepted endpoint at 25 ms")
    rates.set_xlabel("Material vertex x (m)")
    rates.set_ylabel("Slip speed (m/s)")
    rates.legend(frameon=False)
    data = read(results/"jacobian-2/output/coupled-actions.csv")
    directions = ["velocity","pressure","slip","mixed","recovered","floor"]
    x = np.arange(len(directions))
    for offset, block, label, marker in ((-.13,"bulk","Momentum","o"),(.13,"section","Fault force","s")):
        ratios=[]
        for name in directions:
            row, = [r for r in data if r["direction"]==name and float(r["h"])==1e-4]
            ratios.append(float(row[block+"_error"])/float(row[block+"_action"]))
        action.scatter(x+offset,ratios,label=label,marker=marker,facecolors="none",
                       edgecolors="#264f73" if block=="bulk" else "#c56d12")
    action.set_yscale("log")
    action.set_xticks(x,directions,rotation=23)
    action.set_title("Two-rank directional differences")
    action.set_ylabel("Error / tangent action")
    action.legend(frameon=False)
    for ax in (rates, action):
        ax.grid(axis="y",alpha=.22)
        ax.spines[["right","top"]].set_visible(False)
    fig.savefig(out,dpi=180)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    plot(args.results,args.output)
