"""Plot directly from the tabulated increments, in nm."""
from pathlib import Path
import sys

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from contrast import primary, wide_box, read

ink, blue, red = "#203442", "#006f7c", "#c15124"


def save_plot(data, output):
    pairs = {(r["grid"],r["sign"]):r for r in read(data/"paired.csv")
             if r["field"]=="W" and r["tag"]=="u60_70"}
    fig, axes = plt.subplots(2,2,figsize=(10,6))
    fig.subplots_adjust(top=.78,bottom=.16,left=.14,right=.976,wspace=.26,hspace=.42)
    for i,(sign,age) in enumerate((("-","0.1"),("+","10"))):
        for j,(suffix,title) in enumerate((("_M_nm","Matched strip"),("_nm","Withheld wake"))):
            ax = axes[i,j]
            for y,(mode,color) in enumerate((("P",red),("I",blue))):
                x = np.array([float(pairs[g,sign][mode+suffix]) for g in primary])
                ax.plot([x.min(),x.max()],[y,y],lw=4,color=color,alpha=.5,solid_capstyle="round")
                ax.scatter(x[1:],y+np.array([-.13,-.065,0,.065,.13]),s=28,facecolor="white",
                           edgecolor=color,linewidth=1.4,zorder=3)
                ax.scatter(x[0],y,color=color,marker="D",s=44,zorder=4)
            ax.set(ylim=(-.42,1.42),yticks=[0,1],yticklabels=["P","I"])
            ax.ticklabel_format(useOffset=False,axis="x")
            ax.margins(x=.12)
            ax.grid(axis="x",alpha=.23)
            if not i:
                ax.set_title(title,fontsize=13,pad=12)
            if not j:
                ax.set_ylabel(f"{age} s target",labelpad=12)
    fig.suptitle("Two slip increments at 60–70 µm core slip",fontsize=17,y=.98)
    fig.text(.55,.885,"6 × 4 half-box    /    I varies birth age    /    P varies persistent friction",ha="center")
    fig.text(.55,.08,"Added travel (nm)",ha="center",fontsize=11)
    fig.legend(handles=[Line2D([],[],lw=4,c=ink,alpha=.5,label="Range over six variants"),
                        Line2D([],[],marker="D",color=ink,ls="none",label="Grid 3"),
                        Line2D([],[],marker="o",mfc="white",color=ink,ls="none",label="Other variants")],
               loc="lower center",ncols=3)
    fig.savefig(output/"increments.png",dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(1,2,figsize=(10,5.3),sharey=True)
    fig.subplots_adjust(top=.76,bottom=.19,left=.21,right=.975,wspace=.15)
    labels = []
    for k,grid in enumerate(primary+wide_box):
        labels.append(("6 × 4" if grid in primary else "8 × 4")+"     "+grid.strip("w"))
        for sign,color,d in (("-",blue,.12),("+",red,-.12)):
            row = pairs[grid,sign]
            y = -k+d
            axes[0].scatter(float(row["E_nm"]),y,c=color,s=25)
            x,xp = float(row["D_nm"]),float(row["corrected_nm"])
            axes[1].plot([x,xp],[y,y],color=color,lw=1.5)
            axes[1].scatter(x,y,c=color,s=25)
            axes[1].scatter(xp,y,edgecolor=color,facecolor="none",marker="s",s=50)
    for ax,title in zip(axes,("Strip mismatch E (nm)","Wake difference D (nm)")):
        ax.set(yticks=-np.arange(len(labels)),yticklabels=labels,ylim=(-7.5,.5))
        ax.axhline(-5.5,c="#a2a9b2",lw=.9)
        ax.axvline(0,c=ink,lw=.9)
        ax.grid(axis="x",alpha=.2)
        ax.set_title(title,pad=10)
        ax.margins(x=.09)
    axes[0].set_ylabel("Half-box     Grid",labelpad=10)
    fig.suptitle("Persistent coefficient minus initial age",y=.98,fontsize=16)
    fig.text(.56,.876,"Frozen offsets    /    60–70 µm core slip    /    h indicates half steps",ha="center")
    fig.legend(handles=[Line2D([],[],marker="o",color=c,ls="none",label=name) for c,name in
                        ((blue,"0.1 s target"),(red,"10 s target"))]+[
                        Line2D([],[],marker="s",mfc="none",color=ink,ls="none",label="Corrected wake D − sE")],
               loc="lower center",ncols=3)
    fig.savefig(output/"residuals.png",dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    mpl.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,"axes.spines.left":False,
                         "axes.axisbelow":True,"ytick.major.size":0,"legend.frameon":False,
                         "text.color":ink,"axes.labelcolor":ink})
    save_plot(*map(Path,sys.argv[1:3]))
