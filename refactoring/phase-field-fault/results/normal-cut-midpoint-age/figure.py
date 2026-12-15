"""Render the fixed-space time comparisons and the two one-sided spatial traces."""
import csv
import gzip
from pathlib import Path
import sys
import matplotlib.pyplot as plt
import numpy as np

out=Path(sys.argv[1])
plt.rcParams.update({"font.size":9.5,"axes.spines.right":False,"axes.spines.top":False,
                     "axes.titlelocation":"left","axes.titleweight":"bold","axes.titlepad":9})
rust="#b74818"
blue="#006485"
gray="#546576"


def read(name,**filters):
    path=out/name
    with (gzip.open(path,"rt") if path.suffix==".gz" else path.open()) as f:
        return [row for row in csv.DictReader(f) if all(row[k]==v for k,v in filters.items())]


def array(rows,column):
    return np.array([float(row[column]) for row in rows])


def temporal():
    fig,axes=plt.subplots(2,2,figsize=(10,6.8),layout="constrained")
    for j,load in enumerate(("55","110")):
        ax=axes[0,j]
        for rule,color in [("old",rust),("new",blue)]:
            data=read("temporal.csv",mesh=load+"-offset",rule=rule,cap="0")
            data=[d for d in data if int(d["count"])>=512]
            for kind,style in [("peak","o-"),("rms","s--")]:
                ax.loglog(array(data,"count"),array(data,kind+"_U_um"),style,color=color,
                          label=rule+" "+kind,markersize=4)
        ax.set(xticks=[512,1024,2048,4096],xticklabels=["512","1024","2048","4096"],
               xlabel="Uniform steps in 0.5 s",ylabel="Slip error (µm)",title=load+" MPa  ·  fixed Q4 mesh")
        ax.minorticks_off()
        ax.grid(axis="y",alpha=.22)
        if j==0:
            ax.legend(ncols=2,frameon=False,fontsize=8)
    ax=axes[1,0]
    ax.axhline(0,color=gray,lw=.8)
    for rule,color in [("old",rust),("new",blue)]:
        data=read("oscillation.csv",count="32",rule=rule)
        ax.plot(array(data,"t_s"),array(data,"error_um"),"o-",label=rule,color=color,
                markerfacecolor="none" if rule=="old" else color,markersize=6 if rule=="old" else 3)
    ax.set(title="55 MPa  ·  coarse transient at x = 0.62066 m",xlabel="Endpoint time (s)",
           ylabel="Signed slip error (µm)")
    ax.legend(frameon=False)
    ax=axes[1,1]
    for rule,col in [("old",rust),("new",blue)]:
        for cap,ls in (("25","-"),("10","--")):
            data=read("endpoints.csv.gz",case="joint"+cap+"-"+rule)
            ax.plot(array(data,"t_s"),abs(array(data,"error_um")),ls,color=col,
                    label=rule+"  0."+cap+r" $D_c$",lw=1.4)
    ax.set(title="55 MPa  ·  Simulator at accepted times",xlabel="Endpoint time (s)",
           ylabel="Largest cut slip error (µm)",xlim=(.115,.5))
    ax.legend(ncols=2,frameon=False,fontsize=8)
    fig.savefig(out/"time.png",dpi=180)
    plt.close(fig)


def spatial():
    fig,axes=plt.subplots(2,2,figsize=(10,6),layout="constrained",width_ratios=[1.5,1])
    edge=.6875
    for row,q in enumerate(("4","8")):
        data=read("traces.csv",q=q)
        for j,ax in enumerate(axes[row]):
            for k,item in enumerate((data[:80],data[80:160])):
                pos=(array(item,"x_m")-edge)*1.e3
                for key,label,color in [("poly_MPa","cut polynomial",rust),("passive_MPa","passive station",blue)]:
                    ax.plot(pos,array(item,key),color=color,lw=1.8,label=label if not k else None)
            ax.axvline(0,color=gray,ls=":",lw=1)
            ax.set(ylabel="Reaction (MPa)",xlabel="Distance from x = 0.6875 m (mm)")
            if j:
                ax.set(xlim=(-3,6),ylim=(51,62) if row==0 else (52,58),
                       title="Q"+q+"  ·  one-sided traces")
            else:
                ax.set(title="Q"+q+"  ·  0.23046875 s")
                ax.legend(frameon=False,loc="lower left")
    fig.savefig(out/"space.png",dpi=180)
    plt.close(fig)


temporal()
spatial()
