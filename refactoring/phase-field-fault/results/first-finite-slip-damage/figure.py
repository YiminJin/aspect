"""Plot the paired response and spatial profiles using only the compact CSVs."""
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

cases = (("strength","Strengthening   ·   a = 0.0137"),("weak","Weakening   ·   a = 0.009"))
colors = ("#155D82","#B74824","#087965")
grids = ((8,"8 × 32","--"),(16,"16 × 64","-"))


def subset(data,**filters):
    for key,value in filters.items():
        data = data[data[key]==value]
    return data


def axes(labels,height):
    fig,ax = plt.subplots(len(labels),2,figsize=(10.4,height),layout="constrained",sharey="row")
    for row,label in zip(ax,labels):
        row[0].set_ylabel(label)
        for panel in row:
            panel.grid(axis="y",color="#dde5e8",linewidth=.8)
            panel.spines[["right","top"]].set_visible(False)
            panel.spines[["bottom","left"]].set_color("#829399")
            panel.set_axisbelow(True)
            panel.tick_params(length=3)
            panel.yaxis.set_major_locator(MaxNLocator(5))
    for panel,(_,title) in zip(ax[0],cases):
        panel.set_title(title,loc="left",fontsize=13,pad=13,fontweight=700)
    return fig,ax


def plot(root):
    def data(name):
        return np.genfromtxt(root/f"data/{name}.csv",delimiter=",",names=True,dtype=None,encoding="utf8")
    pairs = subset(data("paired"),pre=1,parts=128)
    budget = subset(data("budget"),pre=1,branch="coupled")
    stations = data("cuts")
    fig,ax = axes(["Extra travel (nm)","Extra surface energy (mJ/m)","Work error (J/m)"],8.2)
    for col,(law,_) in enumerate(cases):
        for n,grid,style in grids:
            series = subset(pairs,nx=n,law=law)
            for idx,(signal,scale) in enumerate([("dtravel_m",1.e9),("dGamma_J_m",1.e3)]):
                panel = ax[idx,col]
                panel.plot(np.r_[3.5,series["q"]],np.r_[0.,series[signal]*scale],
                           style,color=colors[n//8-1],marker="o" if n==8 else "s",ms=4,label=grid)
                panel.set_xticks([3.5,3.5625,3.625,3.6875,3.75],["3.5","3.5625","3.625","3.6875","3.75"])
                panel.set_xlabel("Time t / D")
            rows = subset(budget,nx=n)
            rows = subset(rows,law=law)
            for key,marker,name in [("rhs","o","Product-rule defect"),("max_identity","s","Largest balance error")]:
                ax[2,col].plot(rows["parts"],abs(rows[key]),style,color=colors[n//8-1],
                               marker=marker,mfc="white" if key=="max_identity" else None,ms=7 if n==8 else 4,
                               label=name if n==16 else None)
        ax[2,col].set_yscale("log")
        ax[2,col].set_xscale("log",base=2)
        ax[2,col].set_xticks([32,64,128],["32","64","128"])
        ax[2,col].set_xlabel("Steps per D after the fork")
        ax[0,col].legend(loc="upper left",frameon=False)
    ax[2,0].legend(frameon=False,fontsize=9)
    fig.savefig(root/"feedback.png",dpi=170)
    plt.close(fig)

    fig,ax = axes(["Added travel (nm)","Frictional work (mJ/m²)","Age loss (ms)","Phase difference (×10⁻⁶)"],9.6)
    for col,(law,_) in enumerate(cases):
        for n,grid,style in grids:
            r = subset(stations,nx=n,law=law)
            x = (r["x_m"]-.5)*1.e3
            for idx,(key,scale) in enumerate([("added_m",1.e9),("local_work_J_m2",1.e3),("rest_loss_s",1.e3)]):
                for case,color in zip(["coupled","frozen"],colors):
                    ax[idx,col].plot(x,r[case+"_"+key]*scale,style,lw=1.6,color=color,
                                     label=f"{grid}  {case}")
            ax[3,col].plot(x,1.e6*(r["coupled_phase"]-r["locked_phase"]),style,
                           lw=1.6,color=colors[2],label=grid)
        for panel in ax[:,col]:
            panel.set_xlim(-155,155)
            panel.set_xticks([-150,-75,0,75,150])
        ax[3,col].set_xlabel("Along strike s (mm)")
    ax[0,0].legend(frameon=False,loc="upper left",fontsize=8)
    ax[3,0].legend(frameon=False,loc="upper left",fontsize=9)
    fig.savefig(root/"profiles.png",dpi=170)
    plt.close(fig)


if __name__=="__main__":
    plot(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent)
