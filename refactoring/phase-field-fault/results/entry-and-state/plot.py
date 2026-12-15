"""Render both comparisons from the recorded data."""
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

from audit import read
from front import law

navy,teal,orange,grey = "#19354c","#007f7a","#bc501f","#62707d"
plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                     "axes.labelcolor":navy,"text.color":navy,"axes.titleweight":"bold",
                     "axes.titlelocation":"left","legend.frameon":False,"legend.fontsize":9})


def front(root):
    fig,((ramp,jump),(drive,area)) = plt.subplots(2,2,figsize=(10,6.4),layout="constrained")
    profiles = list(read(root,"profiles"))
    for ax,field,label in ((ramp,"ramp","A   Return of a prescribed ramp"),
                           (jump,"jump","B   Forward projection of a step")):
        ax.axvspan(.625,.875,color="#e6ecef")
        ax.axvline(1.,color=grey,lw=1,ls=":")
        ax.axhline(0.,color=grey,lw=.65)
        if field=="ramp":
            x = np.r_[0,1,1+np.geomspace(1.e-11,1.,200)]
            ax.plot(x,law(1.e-6*np.maximum(x-1,0.))/1.e6,color=navy,ls="--",label="Local")
            ax.set_ylabel("Resistance (MPa)")
        else:
            ax.plot([0,1,1,2],[0,0,1,1],color=navy,ls="--",label="Input")
            ax.set_ylabel("Slip rate (μm/s)")
        for n,color in ((1,orange),(8,teal)):
            p = [r for r in profiles if r["field"]==field and r["n"]==n]
            y = [r["f"]/1.e6 if field=="ramp" else r["V"]*1.e6 for r in p]
            ax.plot([r["x"] for r in p],y,"o-",color=color,ms=3.5,label=f"h = {1/n:g} m")
        ax.set(xlim=(-.02,2.02),xlabel="Along strike (m)",title=label)
        ax.legend(loc="upper left")
    rows = [r for r in read(root,"front") if r["field"]=="ramp" and r["geometry"]=="full"]
    h = [r["n"] for r in rows]
    for ax in (drive,area):
        ax.set_xscale("log",base=2)
        ax.set_xticks(h,labels=[str(int(v)) for v in h])
        ax.set_xlabel("Line elements per metre")
        ax.grid(axis="y",alpha=.25)
    drive.axhline(1,color=grey,ls=":",label="Opening threshold")
    drive.axhline((95/85)**2,color=navy,ls="--",label="Local")
    for k,label,color in (("fixed","Fixed test",teal),("near","Following front",orange)):
        drive.plot(h,[r[k] for r in rows],"o-",label=label,color=color,ms=4)
    drive.set(ylabel="Normalized drive",title="C   Intact phase test",ylim=(.50,1.4))
    drive.legend(loc="lower center",ncol=2)
    area.set_yscale("log")
    area.plot(h,[r["leakage"]*1.e-6 for r in rows],"o-",color=teal,ms=4)
    area.set(ylabel="Stationary side ∫ |f| ds (MPa m)",title="D   Integrated resistance from the ramp")
    fig.savefig(root/"front.png",dpi=170)
    plt.close(fig)


def holds(root):
    fig,(bars,detail) = plt.subplots(1,2,figsize=(10,4),width_ratios=(1.45,1),layout="constrained")
    ref = list(read(root,"reference"))
    tests = list(read(root,"midpoint"))
    def sample(law,clock,pause,dwell=100.,cap=None):
        return next(r["shift"] for r in (ref if cap is None else tests)
                    if r["law"]==law and r["clock"]==clock and r["pause"]==pause and
                    r["dwell"]==dwell and (r.get("tol")==2.e-12 if cap is None else r["cap"]==cap))
    pos = np.arange(3)
    for i,(law,clock,color) in enumerate((("A","formation",orange),("B","formation",teal),
                                         ("A","delay",orange),("B","delay",teal))):
        y = [sample(law,clock,p) for p in (80,125,129)]
        x = pos+(i-1.5)*.19
        bars.bar(x,y,width=.16,label=law+" at "+("formation" if i<2 else "0.5 nm"),
                 color=color if i<2 else "white",hatch="" if i<2 else "////",edgecolor=color)
        bars.plot(x,y,"_",color=color,ms=10)
    bars.set_xticks(pos,labels=["80","125","129"])
    bars.set(title="A   After a 100 s hold",xlabel="Locked stress during hold (MPa)",
             ylabel="Peak change (MPa)",ylim=(-.1,5.7))
    bars.annotate("0.780 kPa",xy=(1.095,.02),xytext=(.84,1.35),
                  arrowprops=dict(arrowstyle="->",color=grey))
    bars.legend(loc="upper left")
    t = [1.,10.,100.]
    detail.plot(t,[1000*sample("A","delay",125.,s) for s in t],"o-",color=navy,label="Reference")
    detail.plot(t,[1000*sample("A","delay",125.,s,.0125) for s in t],"o",mfc="none",ms=10,
                color=orange,label="Finest M")
    detail.set(xscale="log",yscale="log",ylim=(.002,2.),title="B   Delayed A at 125 MPa",
               xlabel="Hold duration (s)",ylabel="Peak change (kPa)")
    detail.set_xticks(t,labels=["1","10","100"])
    detail.grid(axis="y",alpha=.25)
    detail.legend()
    fig.savefig(root/"holds.png",dpi=170)
    plt.close(fig)


if __name__=="__main__":
    front(Path(sys.argv[1]))
    holds(Path(sys.argv[1]))
