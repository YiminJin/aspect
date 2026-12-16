"""Rebuild the two review figures from compact measurements alone."""
import csv
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

folder = Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent


def table(file,**filters):
    with (folder/"data"/(file+".csv")).open() as stream:
        rows = [row for row in csv.DictReader(stream) if all(row[k]==str(v) for k,v in filters.items())]
    return lambda key: np.array([float(row[key]) for row in rows])


plt.rcParams.update({"font.size":9,"axes.spines.right":False,"axes.spines.top":False,
                     "axes.titlelocation":"left","axes.titleweight":"bold","axes.labelcolor":"#273849",
                     "axes.edgecolor":"#89929a","xtick.color":"#273849","ytick.color":"#273849",
                     "legend.frameon":False,"lines.linewidth":1.8})
navy,red,teal,gold = "#19395B","#B74431","#00877F","#B27903"


def reversal():
    fig,axes = plt.subplots(1,3,figsize=(11,3.65),layout="constrained")
    ax,travel,error = axes
    for policy,name,color,fmt in [("continuous","Radau",navy,"-"),("endpoint","Endpoint pilot",teal,"--"),
                                  ("midpoint","Midpoint pilot",red,"o:")]:
        values = table("wall",policy=policy)
        t = np.r_[0,values("t_s")]
        ax.plot(t,np.r_[48.44761593,values("slip_um")],fmt,label=name,c=color,ms=4)
        travel.plot(t,np.r_[0,values("travel_um")],fmt,c=color,ms=4)
    for a,title,unit in [(ax,"Signed slip","U (µm)"),(travel,"Additional travel","Travel (µm)")]:
        a.axvline(.25,c="#abb5c0",lw=.8,zorder=-1)
        a.set(xlabel="Elapsed time (s)",ylabel=unit,title=title,xticks=np.arange(5)/8)
        a.grid(axis="y",alpha=.2)
    ax.legend(loc="lower left",fontsize=8)
    fixed = table("scalar",name="reversal",policy="fixed")
    error.loglog(fixed("calls"),abs(fixed("work_error_J_m2")),"o-",c=navy,label="Uniform",ms=4)
    for policy,name,color in [("endpoint","Endpoint pilot",teal),("doubling","Doubling pilot",gold)]:
        v = table("scalar",name="reversal",policy=policy)
        error.loglog(v("calls"),abs(v("work_error_J_m2")),"D",c=color,label=name,ms=6)
    error.set(title="Error in dissipated work",xlabel="Local returns",ylabel="Absolute error (J/m²)")
    error.legend(fontsize=8)
    error.grid(axis="y",alpha=.2)
    fig.suptitle("Linear reversal at 0.25 s  /  Frozen section, a = 0.009",x=.01,ha="left",fontweight="bold")
    fig.savefig(folder/"reversal.png",dpi=175)


def sliding():
    fig,axes = plt.subplots(2,2,figsize=(10,6.8),layout="constrained")
    (ax,peak),(refine,release) = axes
    selections = [("coarse16","8 × 32",navy,"--"),("fine16","16 × 64",navy,"-"),
                  ("weak16","8 × 32",red,"--"),("weakFine","16 × 64",red,"-")]
    for case,label,color,style in selections:
        exponent = "0.009" if color==red else "0.0137"
        data = table("stations",case=case,time_D="13.0")
        ax.plot(data("x_m"),data("slip_um"),style,color=color,label=f"{label},  a = {exponent}")
        data = table("intervals",case=case)
        peak.plot(data("time_D"),data("end_um_s"),style,color=color)
        data = table("reduced",nx=label.split()[0],ny=label.split()[-1],a=exponent)
        refine.plot(data("split"),data("work_J_m"),style,color=color,ms=4,marker=".")
    for case,_,color,_ in selections:
        data = table("runs",case=case)
        refine.plot(data("split"),data("work_J_m"),"o",mec=color,mfc="none",ms=7)
    for case,color in [("coarse4",navy),("coarse8",navy),("weak4",red),("weak8",red)]:
        data = table("runs",case=case)
        refine.plot(data("split"),data("work_J_m"),"o",mec=color,mfc="none",ms=7)
    ax.set(title="Final signed slip increment",ylabel="Slip (µm)",xlabel="x (m)")
    ax.legend(fontsize=8,loc="upper right")
    peak.set(title="Instantaneous endpoint peak",ylabel="max |Vₑ| (µm/s)",xlabel="Time (D)",xlim=(0,13))
    refine.set(title="Work through unloading",xlabel="Steps per D",ylabel="Dissipation (J/m)")
    refine.set_xscale("log",base=2)
    refine.set_xticks([4,8,16,32,64],labels=["4","8","16","32","64"])
    refine.text(.05,.5,"○ ASPECT      · Mixed reference",transform=refine.transAxes)
    for axis in (ax,peak,refine):
        axis.grid(axis="y",alpha=.2)
    with np.load(folder/"data/residual.npz") as fields:
        # A single cell color is the strongest releasing test, over its nine rows.
        field = fields["weakFine"][2].reshape(64,3,16,3).min(axis=(1,3))
    color = release.pcolormesh(np.linspace(0,1,17),np.linspace(-.25,.25,65),np.maximum(0,-field),
                               shading="flat",cmap="magma_r")
    release.set(title="Suppressed growth at 9D, 16 × 64, a = 0.009",xlabel="x (m)",ylabel="r (m)")
    fig.colorbar(color,ax=release,label="Max scaled negative row")
    fig.suptitle("Nonuniform sliding  /  D = 1/1024 s, histories at D/16",x=.01,ha="left",fontweight="bold")
    fig.savefig(folder/"sliding.png",dpi=175)


if __name__=="__main__":
    reversal()
    sliding()
