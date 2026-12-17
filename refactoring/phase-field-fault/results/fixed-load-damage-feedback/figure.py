"""Display the actual incoming leader through the matched hold."""
import csv
from pathlib import Path
import sys

import matplotlib.pyplot as plt


def figure(folder):
    with (folder/"trajectory.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    with (folder/"native_speeds.csv").open() as stream:
        native = list(csv.DictReader(stream))
    plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False,
                         "axes.labelcolor":"#243847","axes.edgecolor":"#9aa6aa",
                         "xtick.color":"#293d49","ytick.color":"#293d49"})
    fig,axes = plt.subplots(2,2,figsize=(9,6),layout="constrained")
    for col,law in enumerate(("weak","strength")):
        speed,damage = axes[:,col]
        speed.set_title(("Velocity weakening","Velocity strengthening")[col],loc="left",weight="bold",pad=10)
        for n,style in ((16,"-"),(8,"--")):
            for mode,color in (("coupled","#006b72"),("frozen","#b64f26")):
                selected = [r for r in rows if int(r["n"])==n and r["mode"]==mode and r["law"]==law]
                if not selected:
                    continue
                t = [float(r["elapsed_s"])*1.e6 for r in selected]
                V = [float(r["V"])*1.e3 for r in selected]
                d = [float(r["d"])*1.e3 for r in selected]
                label = f"{mode.capitalize()}   {n} × {4*n}"
                speed.plot(t,V,style,color=color,lw=1.8,label=label)
                damage.plot(t,d,style,color=color,lw=1.8)
                if n==16:
                    points = [r for r in native if r["mode"]==mode]
                    speed.scatter([1.e6*float(r["elapsed_s"]) for r in points],
                                  [1.e3*float(r["after"]) for r in points],
                                  marker="o",s=27,edgecolor=color,facecolor="white",zorder=4)
        for ax in (speed,damage):
            ax.grid(axis="y",color="#d8e0e4",lw=.6)
            ax.set_xlabel("Elapsed hold time (µs)")
        speed.legend(loc="best",frameon=False,fontsize=8)
    axes[0,0].set_ylabel("Speed at initial leader (mm/s)")
    axes[1,0].set_ylabel("Local phase increment (× 10⁻³)")
    fig.savefig(folder/"hold.png",dpi=175)


if __name__=="__main__":
    figure(Path(sys.argv[1]))
