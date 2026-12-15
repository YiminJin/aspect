"""Drive of the stationary Bernstein test versus the physical front position."""
from pathlib import Path
import csv
import sys

import matplotlib.pyplot as plt
import numpy as np


def values(folder, name):
    with (folder/(name+".csv")).open() as stream:
        return list(csv.DictReader(stream))


def array(rows, key):
    return np.array([float(r[key]) for r in rows])


def plot(root):
    ref = values(root,"unsplit")
    rows = [r for r in values(root,"inside") if r["order"]=="8" and r["split"]=="0"]
    x = array(ref,"z")
    y = array(rows,"drive")
    covered = array(rows,"sampled")==1
    orange,teal,navy,gray = "#b44a1c","#007670","#16364e","#647788"
    fig,(q1,col) = plt.subplots(2,1,sharex=True,figsize=(9.4,6.1),layout="constrained")
    for ax in (q1,col):
        ax.set(xlim=(0,1),ylim=(.18,1.63),ylabel="Normalized drive")
        ax.set_xticks(np.arange(11)/10.)
        ax.set_yticks([.25,.5,.75,1,1.25,1.5])
        ax.grid(axis="x",alpha=.15)
        ax.spines[["right","top"]].set_visible(False)
        ax.axhline(1.,ls=":",color=gray)
        ax.text(.99,1.025,"Opening threshold",ha="right",va="bottom",color=gray,fontsize=9)
        ax.axhline((95/85)**2,color=teal,label="Local or exact split",lw=1.6)
    q1.set_title("A    Unsplit linear element",loc="left",fontweight="bold",color=navy)
    q1.plot(x,array(ref,"drive"),color=navy,lw=2.,label="Exact moments")
    q1.plot(x,array(ref,"four"),".",ms=4,color=orange,label="4 × 8 stations")
    q1.scatter([.75],[.62819079],color=navy,s=24)
    q1.annotate("0.628 at 0.75 m",(.75,.62819079),(.58,.32),
                arrowprops=dict(arrowstyle="->",color=navy),color=navy)
    q1.legend(ncol=3,loc="upper center",frameon=False)
    col.set_title("B    Local transfer at eight bulk columns",loc="left",fontweight="bold",color=navy)
    col.scatter(x[covered],y[covered],color=navy,s=12,label="Test contains a sample",zorder=3)
    col.scatter(x[~covered],y[~covered],facecolor="white",edgecolor=orange,s=20,
                label="Between samples",zorder=3)
    col.text(.44,.48,"All 11 sign errors occur between samples.",color=orange)
    col.legend(ncol=3,loc="upper center",frameon=False)
    col.set_xlabel("Front position z on the unit element (m)")
    fig.savefig(root/"drive.png",dpi=180)
    plt.close(fig)


if __name__=="__main__":
    plot(Path(sys.argv[1]))
