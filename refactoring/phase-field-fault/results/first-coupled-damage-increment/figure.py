"""Draw the strip profiles and temporal convergence from the archived tables."""
from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator, ScalarFormatter
import numpy as np


def plot(data,output):
    def table(name):
        return np.genfromtxt(data/(name+".csv"),delimiter=",",names=True,dtype=None,encoding="utf8")
    cells,cut,profile,paths = [table(k) for k in ("map","cut","profile","paths")]
    ink,blue,red = "#172E43","#087D85","#B34029"
    plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,"axes.titleweight":"bold",
                        "axes.titlelocation":"left","font.size":10,"axes.titlepad":10,
                        "text.color":ink,"axes.labelcolor":ink,"axes.edgecolor":"#8597A3",
                        "xtick.color":ink,"ytick.color":ink,"legend.frameon":False})
    fig,axes = plt.subplots(2,2,figsize=(11,7.2))
    fig.subplots_adjust(left=.09,right=.97,bottom=.12,top=.83,hspace=.52,wspace=.28)
    fig.text(.045,.946,"Damage and shear redistribution in the first load increment",
             fontsize=17,weight="bold")
    fig.text(.045,.904,"Fixed strip   /   61.035 µs from transfer   /   final load factor 0.0140625",fontsize=11)
    field,local,station,work = axes.flat
    fine = cells[cells["nx"]==16]
    image = field.imshow(1.e4*fine["mean"].reshape(64,16),extent=(0,1,-.25,.25),origin="lower",
                         aspect="auto",interpolation="nearest",cmap="viridis",vmin=0)
    field.set(title="A    Cell mean Δd, ×10⁻⁴   (16 × 64)",xlabel="Along strike, x (m)",
              ylabel="Normal distance, r (m)",yticks=[-.25,-.125,0,.125,.25])
    fig.colorbar(image,ax=field,pad=.03)
    field.axvline(cut["x"][cut["nx"]==16][0],color="white",lw=1,ls="--")
    local.set(title="B    Local changes at a locked station",xlabel="Normal distance, r (m)",
              ylabel="Recoverable shear change (µstrain)")
    local.axhline(0,color="#93A5AE",lw=.8)
    station.set(title="C    Locked reaction along strike",xlabel="Along strike, x (m)",ylabel="Reaction (MPa)")
    work.set(title="D    Cumulative work imbalance",xlabel="Equal subdivisions to the same load",
             ylabel="Magnitude (µJ/m)",xscale="log",yscale="log")
    for n,color,marker in [(8,red,"o"),(16,blue,"s")]:
        tag = f"{n} × {4*n}"
        line = cut[cut["nx"]==n]
        local.plot(line["r"],line["shear"]*1.e6,color=color,lw=1.1,marker=marker,ms=2,
                   label=f"{tag}, x = {line['x'][0]:.4f} m")
        force = profile[profile["nx"]==n]
        station.plot(force["x"],force["force_Pa"]*1.e-6,color=color,lw=1.5,marker=marker,
                     ms=3,markevery=n//2,label=tag)
        selected = paths[(paths["nx"]==n)&(paths["mode"]=="weak")]
        work.plot(selected["parts"],-1.e6*selected["defect"],lw=1.6,marker=marker,ms=6 if n==8 else 4,
                  color=color,mfc="white" if n==8 else color,label=tag)
    work.plot([1,8],[.7,.7/64],"--",color=ink,lw=1.1,label="Quadratic decay")
    work.xaxis.set_minor_locator(NullLocator())
    work.set_xticks([1,2,4,8],labels=["1","2","4","8"])
    work.set_yticks([.01,.1,1])
    work.yaxis.set_major_formatter(ScalarFormatter())
    for ax in [local,station,work]:
        ax.legend(fontsize=8.5,loc="best")
        ax.grid(axis="y",alpha=.18)
    fig.text(.045,.025,"A–C show the locked control. Panel D shows weakening RSF. The other two histories agree at this scale.",
             fontsize=9)
    fig.savefig(output,dpi=175)
    plt.close(fig)


if __name__=="__main__":
    root = Path(__file__).resolve().parent
    folder,destination = sys.argv[1:] if len(sys.argv)>1 else (root/"data",root/"first-increment.png")
    plot(Path(folder),destination)
