"""Figures from the archived scalar ledgers. Times in microseconds."""
import csv
from pathlib import Path
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

colors = {"A":"#165583","B":"#B74D1D","C":"#087962"}
styles = {"A":"-","B":(0,(2,2)),"C":"-."}
labels = {"A":"A   36 × 24","B":"B   36 × 24, finer time","C":"C   48 × 32"}


def values(path,run,side=None):
    with path.open() as f:
        rows = [r for r in csv.DictReader(f) if r["run"]==run and (side is None or int(r["side"])==side)]
    return {k:np.array([float(r[k]) for r in rows]) for k in rows[0] if k not in
            ("run","grant","capacity","full","trace002","trace020","joint","signed","travel")
            or k=="signed" and path.stem=="history"}


def finish(fig,path,axes,caption):
    for ax in np.ravel(axes):
        ax.spines[["right","top"]].set_visible(False)
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.grid(axis="y",color="#d9e1e6",lw=.7)
        ax.set_axisbelow(True)
    key = [Line2D([],[],lw=2.3,color=colors[r],ls=styles[r],label=labels[r]) for r in colors]
    fig.legend(handles=key,loc="upper center",ncol=3,frameon=False,bbox_to_anchor=(.51,.95))
    fig.text(.075,.024,caption,color="#304452",size=9)
    fig.subplots_adjust(left=.09,right=.97,bottom=.12,top=.84,wspace=.23,hspace=.40)
    fig.savefig(path,dpi=180,facecolor="white")
    plt.close(fig)


def fronts(data,out):
    fig,axes = plt.subplots(3,2,figsize=(11,9.1),sharex="row")
    fig.suptitle("Advance along the stationary guide",x=.075,y=.99,ha="left",size=17,weight="bold")
    for i,side in enumerate((-1,1)):
        tip,new,detail = axes[:,i]
        tip.set_title("Left tip" if side<0 else "Right tip",loc="left",weight="bold")
        for x in (2.25,2.5,2.75):
            tip.axhline(x,lw=.8,color="#748696")
        for name in colors:
            trace = values(data/"traces.csv",name,side)
            point = values(data/"new.csv",name,side)
            style = dict(color=colors[name],ls=styles[name],lw=1.7)
            tip.plot(trace["us"],trace["s020"],**style)
            new.plot(point["us"],point["slip_um"],**style)
            new.scatter(point["us"][np.flatnonzero(point["age"]>0)[0]],0,s=28,color=colors[name],
                        edgecolors="white",zorder=5)
            detail.plot(trace["us"],trace["s020"],**style)
        tip.axvline(8,lw=1,color="#687786")
        tip.text(8.6,1.18,"walls stop",size=9)
        tip.set(xlim=(0,44),ylim=(.65,2.9),yticks=[1,1.5,2,2.5])
        new.axhline(1,lw=.8,color="#748696")
        new.set(xlim=(14,44.25),ylim=(-.18,5.3))
        detail.axhline(2.50,lw=.9,color="#748696")
        detail.set(xlim=(39.5,40.6),ylim=(2.44,2.56),xlabel="Physical time (µs)")
        for panel in (tip,new):
            panel.set_xlabel("Physical time (µs)")
    for ax,label in zip(axes[:,0],("Connected distance / ℓ","Outward slip (µm)","Distance / ℓ near 2.50")):
        ax.set_ylabel(label)
    finish(fig,out/"fronts.png",axes,
           "Both DG traces must reach d ≥ 0.020 from the center. Dots mark the first positive capacity at the outward station for 2.50ℓ.\n"
           "The close-up shows the trace threshold. Joint passage also requires signed slip ≥ 0.01 µm and travel ≥ 1 µm.")


def energy(data,out):
    fig,axes = plt.subplots(3,2,figsize=(10.9,8.9),sharex=True)
    fig.suptitle("Energy changes after the walls stop",x=.075,y=.99,ha="left",size=17,weight="bold")
    for ax,key,label in zip(axes.flat,("bulk","spring","fracture","friction","radiation","signed"),
                            ("Rock storage","Spring storage","Fracture storage",
                             "Frictional dissipation","Radiation damping","Signed integration defect")):
        ax.set_title(label,loc="left",weight="bold")
        for name in colors:
            t = values(data/"history.csv",name)
            i, = np.flatnonzero(abs(t["us"]-8)<1.e-9)
            dy = t[key][i:]-t[key][i]
            ax.plot(t["us"][i:],dy,color=colors[name],ls=styles[name],lw=1.65)
        ax.set_xlim(8,44)
        ax.set_xticks([8,14,20,26,32,38,44])
        ax.set_ylabel("Change (J/m)")
    for ax in axes[-1]:
        ax.set_xlabel("Physical time (µs)")
    finish(fig,out/"energy.png",axes,
           "All changes are relative to 8 µs. Prescribed wall work stays constant. Each accepted increment contributes once.\n"
           "The defect is the work left after storage and dissipation. The independent polarization check is reported separately.")


def clocks(data,out):
    fig,axes = plt.subplots(1,2,figsize=(11.5,4.6))
    for ax,name in zip(axes,("A","B")):
        with (data/("shift-"+name+".csv")).open() as stream:
            records = [r for r in csv.DictReader(stream) if r["stage"]=="end"][1:]
        time = [float(r["time"])*1.e6 for r in records]
        observed = [float(r["observed_Pa"]) for r in records]
        shifted = [float(r["shifted_Pa"]) for r in records]
        ax.set_title(labels[name],loc="left",weight="bold")
        ax.axhline(0,color="#748696",lw=.7)
        if name=="A":
            for limit in (-1,1):
                ax.axhline(limit,color="#8f4352",ls="--",lw=.9)
        ax.plot(time,observed,color=colors[name],label="Observed",lw=1.6)
        ax.scatter(time,shifted,marker="o",s=38,edgecolors="#182c40",facecolors="white",
                   zorder=4,label="Grant time changed in Python")
        ax.set(xlabel="Shared physical time (µs)",ylabel="Change in resistance (Pa)")
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.spines[["right","top"]].set_visible(False)
        ax.grid(axis="y",lw=.5,color="#d9e1e6")
        ax.legend(frameon=False,loc="lower right",fontsize=8)
    fig.suptitle("Sensitivity to the time of the penultimate grant",ha="left",x=.075,y=.98,
                 size=16,weight="bold",color="#132f43")
    fig.subplots_adjust(left=.08,right=.97,top=.8,bottom=.25,wspace=.29)
    fig.text(.075,.044,"Station 231 at x = 0.187086 m. Lines show ASPECT minus the independent trajectory at shared endpoints.\n"
             "Circles isolate the grant time using two independent solves from one parent. Dashed lines show ±1 Pa. Vertical scales differ.",
             color="#304452",size=9)
    fig.savefig(out/"clocks.png",dpi=180)
    plt.close(fig)


if __name__=="__main__":
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.titlesize":11,
                         "text.color":"#132f43","axes.labelcolor":"#132f43"})
    data,out = map(Path,sys.argv[1:3])
    fronts(data,out)
    energy(data,out)
    clocks(data,out)
