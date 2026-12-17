"""Plot accepted endpoint speeds and paired control differences."""
import csv
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np


def figure(path):
    def read(name,law,n):
        with (path/(name+".csv")).open() as stream:
            return [r for r in csv.DictReader(stream)
                    if r["law"]==law and int(r["n"])==n and int(r["refine"])==4]

    plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False,
                         "axes.labelcolor":"#243847","axes.edgecolor":"#9aa6aa",
                         "xtick.color":"#293d49","ytick.color":"#293d49"})
    fig,axes = plt.subplots(3,2,figsize=(9.5,8.2),sharex="col",layout="constrained")
    colors = ("#b64f26","#006b72")
    for col,law in enumerate(("weak","strength")):
        speed,travel,energy = axes[:,col]
        speed.set_title(("Velocity weakening","Velocity strengthening")[col],loc="left",weight="bold",pad=10)
        for n,color in zip((8,16),colors):
            grid = f"{n} × {4*n}"
            rows = read("trajectory",law,n)
            x = [float(r["q"]) for r in rows]
            speed.semilogy(x,[1.e3*float(r["Vpeak"]) for r in rows],color=color,label=grid,lw=2)
            speed.semilogy(x,[1.e3*float(r["fixed_V"]) for r in rows],color=color,lw=1,ls="--")
            pairs = read("mechanism",law,n)
            times = [float(r["q"]) for r in pairs]
            travel.semilogy(times,[float(r["du"])*1.e6 for r in pairs],color=color,lw=1.4,marker="o",ms=4)
            energy.plot(times,[100*float(r["dGamma"])/float(r["locked_cost"]) for r in pairs],
                        color=color,lw=1.4,marker="o",ms=4)
        for ax in axes[:,col]:
            ax.grid(axis="y",color="#d8e0e4",lw=.6)
            if col:
                ax.axvline(4.,ls=":",color="#667681",lw=1)
        energy.set_xlabel("Physical time  t / D")
        energy.set_ylim(bottom=0)
    axes[0,0].legend(loc="upper left",frameon=False)
    axes[0,0].set_ylabel("Endpoint speed (mm/s)")
    axes[1,0].set_ylabel("Extra travel at initial leader (µm)")
    axes[2,0].set_ylabel("Extra fracture cost (%)")
    fig.savefig(path/"ramp.png",dpi=175)


if __name__=="__main__":
    figure(Path(sys.argv[1]))
