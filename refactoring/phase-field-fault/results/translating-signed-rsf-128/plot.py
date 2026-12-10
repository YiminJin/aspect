"""Plot native rigid-midpoint errors at 5 ms from the one-rank exports."""
from pathlib import Path
import argparse
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

def plot(root, dest):
    fig, axes = plt.subplots(1,2,figsize=(9,3.7),sharex=True,sharey=True,layout="constrained")
    for nx,ax in zip((64,128),axes):
        x,y,parent,returned = np.loadtxt(root/f"moving-{nx}-r1/output/trial-0.csv",delimiter=",",
                                          skiprows=1,usecols=(2,3,6,9),unpack=True)
        err = (parent+returned)/2-2500
        inside = (x>.65)&(x<1.23)&(y>.26)&(y<.74)
        sc = ax.scatter(x[inside],y[inside],c=err[inside],s=4 if nx==64 else 1,
                        cmap="RdBu_r",norm=Normalize(-700,700),linewidths=0,rasterized=True)
        i = np.argmax(abs(err))
        ax.plot(x[i],y[i],"o",ms=7,mfc="none",mec="black")
        ax.set(aspect="equal",title=f"{nx} × {nx//2}",xlabel="x (m)")
    axes[0].set_ylabel("y (m)")
    fig.colorbar(sc,ax=axes,label="Rigid midpoint stress − 2500 Pa (Pa)")
    fig.savefig(dest,dpi=170)

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    plot(a.root,a.dest)
