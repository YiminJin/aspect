"""Generate the comparison figure from the measured tables."""
import csv
from pathlib import Path
import sys
import matplotlib.pyplot as plt
import numpy as np

folder = Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent/"data"


def values(file, x, y, **filters):
    with (folder/(file+".csv")).open() as f:
        data = [(float(r[x]),float(r[y])) for r in csv.DictReader(f)
                if all(r[k].startswith(v) for k,v in filters.items())]
    return np.array(data).T


navy, orange, green, gray = "#154E80", "#B54919", "#007C69", "#728296"
plt.rcParams.update({"font.size":10, "axes.titleweight":"bold", "text.color":"#163148",
                     "axes.labelcolor":"#163148", "axes.spines.top":False, "axes.spines.right":False,
                     "axes.edgecolor":"#adbcc8", "legend.frameon":False, "legend.fontsize":9,
                     "xtick.color":"#374e62", "ytick.color":"#374e62"})
fig, ((a,b),(c,d)) = plt.subplots(2,2,figsize=(11,7.85))
fig.subplots_adjust(left=.088, bottom=.088, top=.94, right=.97, hspace=.42, wspace=.25)
for ax,title in zip((a,b,c,d), ("A   Equal peaks, different supports", "B   Slip control and irreversible damage",
                               "C   Phase balance after transfer", "D   When does damage resume?")):
    ax.set_title(title,loc="left",pad=11,fontsize=12)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e1e8ed", lw=.8)

r, unloaded = values("profiles","r_mm","relaxed_plus")
_, loaded = values("profiles","r_mm","Q2_plus")
a.plot(r,loaded,color=navy,lw=2.3,label="Loaded section")
a.plot(r,unloaded,color=green,lw=2.3,label="Unloaded minimum")
a.plot(r,.25*np.maximum(0.,1-(r/62.5)**2)**2,"--",color=gray,lw=1.6,label="Initial lower bound")
for edge, color in ((62.5,gray),(78.125,green),(119.140625,navy)):
    a.plot(edge,0.,'o',color=color,ms=5)
a.legend(loc="upper right")
a.set(xlim=(0,132),ylim=(-.008,.27),xlabel="Distance from center (mm)",ylabel="Phase φ")
u,T = values("loading","U_um","T_MPa",name="Q2-")
b.plot(np.r_[0,u],np.r_[85,T],color=navy,lw=2.2,label="Loading from intact")
v,R = values("cycle","U_um","T_MPa",name="Q2-")
b.plot(np.r_[u[-1],v[:6]],np.r_[T[-1],R[:6]],color=green,lw=2.1,marker="o",ms=4,label="Unload and reload")
b.plot(u[-1],T[-1],"o",color=orange,ms=7)
b.annotate("48.45 µm, 57.02 MPa", (u[-1],T[-1]), (47,75), ha="right",color=orange,
           arrowprops={"arrowstyle":"-","color":orange,"shrinkB":7})
b.legend(loc="lower right")
b.set(xlabel="Recoverable slip U (µm)",ylabel="Reaction T (MPa)",ylim=(-2,90),xlim=(-1,52))

for name,color,label,marker in (("uniform",orange,"Rebalance stress only","s"),("Q2",navy,"Matched Q2 history","o")):
    n,R = values("projection","n","R",space=name)
    c.loglog(n,-R,color=color,lw=2,marker=marker,ms=5,label=label)
    delta,row = values("center","offset_nm","center",case="matched" if name=="Q2" else "projected")
    d.plot(delta,row*1.e6,lw=2.2,color=color,label=label)
    d.plot(np.interp(0,-row,delta),0,marker=marker,color=color,ms=6)
c.axhline(1.e-10,lw=1.2,ls="--",color=gray)
c.text(9,1.55e-10,"Row tolerance",color=gray,fontsize=9)
c.set(xticks=[8,16,32,64,128,256],xticklabels=["8","16","32","64","128","256"],
      xlabel="Cells per ℓ",ylabel="Largest wrong-sign row (J/m²)",ylim=(8.e-13,2))
c.minorticks_off()
c.legend(loc="upper right")
d.axhline(0,color=gray,lw=.9,zorder=0)
d.axhspan(-230,0,color="#fcf1e9",zorder=-2)
d.set(xlabel="Slip relative to prior maximum (nm)",ylabel="Center phase row (µJ/m²)",
      xlim=(-.125,.075),ylim=(-230,222),xticks=[-.1,-.05,0,.05])
d.text(-.117,-190,"Growth required",color=orange,fontsize=10)
d.annotate("−0.063 nm",(-.063,0),(-.119,-75),color=orange,arrowprops={"arrowstyle":"-","color":orange})
d.annotate("0 nm",(0,0),(.019,66),color=navy,arrowprops={"arrowstyle":"-","color":navy})
fig.savefig(folder.parent/"comparison.png",dpi=170,facecolor="white")
