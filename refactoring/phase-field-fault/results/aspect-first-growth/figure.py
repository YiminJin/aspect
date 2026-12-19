"""Plot accepted native C++ fields at both fronts, in physical units."""
from pathlib import Path
import argparse
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
from check20a import FullSearch, inputs, read


def main(folder, destination):
    o = FullSearch(inputs("3_f_0_split")).o
    times, formed, grants, slip = [], [], [], []
    ids = np.array([184,192,200])
    for step in range(109):
        pair = read(folder/f"step{step:04d}.bin",o)
        end = pair.end.state
        times.append(float(end.time*1.e6))
        formed.append(len(pair.end.labels))
        if len(pair.pending):
            grants.append(times[-1])
        values = np.full(o.ns,np.nan)
        values[pair.end.labels] = end.slip[pair.end.labels]*1.e6
        slip.append(values)
    slips = np.array(slip)
    colors = ["#00766d","#ae4a19","#60489e"]
    ink = "#192e41"
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                         "axes.labelcolor":ink, "text.color":ink, "axes.edgecolor":ink})
    fig = plt.figure(figsize=(10.2,6.3),layout="constrained")
    grid = fig.add_gridspec(2,2,width_ratios=[1,1.24])
    ax, bx, cx = fig.add_subplot(grid[0,0]),fig.add_subplot(grid[1,0]),fig.add_subplot(grid[:,1])
    ax.set_title("A   Formation on the supplied line",loc="left",weight="bold",fontsize=11)
    ax.step(times,formed,where="post",color=ink,lw=2)
    ax.set(xlim=(0,8.2),ylim=(56,123),yticks=[64,80,96,112],ylabel="Formed stations",xlabel="Time (µs)")
    for k,t in enumerate(grants):
        ax.axvline(t,color="#b44354",ls="--",lw=1)
        ax.text(t-.14,117,f"{t:.4f}",ha="right",va="center",color="#b44354")
        bx.axvline(t,color="#b44354",ls="--",lw=1)
    bx.set_title("B   Slip after permission",loc="left",weight="bold",fontsize=11)
    for k,c in zip(ids,colors):
        bx.plot(times,slips[:,k],color=c,lw=2,label=f"{k} / {303-k}")
        bx.plot(times,slips[:,303-k],"o",color=c,ms=4,mfc="white",mew=1.1)
    bx.set(xlim=(5.55,8.1),ylim=(-.015,1.02),ylabel="Signed slip (µm)",xlabel="Time (µs)")
    bx.legend(frameon=False,loc="upper left",title="Right / left ID",fontsize=9,title_fontsize=9)
    for axis in [ax,bx]:
        axis.set_axisbelow(True)
        axis.grid(axis="y",color="#dce3ec")
    # Pixel centers inside each cell retain both one-sided DG traces.
    t = (np.arange(24)+.5)/24
    N = np.array([(1-t)**2,2*t*(1-t),t**2]).T
    d = np.asarray(end.d,float).reshape(o.ny,o.nx,3,3)
    field = np.einsum("pi,yxij,qj->ypxq",N,d,N).reshape(24*o.ny,-1)
    cx.set_title("C   Damage at 8 µs",loc="left",weight="bold",fontsize=11)
    image = cx.imshow(field,origin="lower",extent=(-.375,.375,-.25,.25),interpolation="nearest",
                      cmap="cividis",norm=PowerNorm(.33,vmin=0,vmax=.21))
    cx.set(xlim=(-.17,.17),ylim=(-.15,.15),xlabel="Along guide x (m)",ylabel="Normal coordinate y (m)")
    cx.axhline(0,color="white",lw=.6,alpha=.8)
    for k,c in zip(ids,colors):
        cx.scatter(o.x.x[[303-k,k]],[0,0],s=34,c=c,edgecolors="white",lw=.9)
    cb = fig.colorbar(image,ax=cx,orientation="horizontal",fraction=.045,pad=.05,
                      ticks=[0,.001,.01,.05,.1,.2])
    cb.set_label("Phase d (dimensionless)")
    fig.savefig(destination,dpi=160)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("destination",type=Path)
    args = parser.parse_args()
    main(args.folder,args.destination)
