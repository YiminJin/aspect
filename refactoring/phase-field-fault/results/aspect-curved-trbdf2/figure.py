"""Rebuild the review figure from the two portable FE records."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from verify import history, rows

base = Path(__file__).resolve().parent
blue,red,green,dark = "#115887","#bd4a2f","#027568","#203343"
plt.rcParams.update({"font.size":10,"axes.labelcolor":dark,"text.color":dark,
                     "axes.edgecolor":"#98a8b3","axes.spines.top":False,"axes.spines.right":False,
                     "legend.frameon":False,"axes.titleweight":"bold"})
fig,grid = plt.subplots(2,2,figsize=(11,7.5),layout="constrained")
fig.suptitle("First curved activation   /   held reactions after the force oscillation subsides",
             fontsize=15,fontweight="bold")
ax = grid[0,0]
ax.set_title("A    Signed force on ray 1304",loc="left")
a = history("e16")
with np.load(base.parent/"aspect-curved-activation/data/traces/fe-e16.npz") as data:
    old = data["trace"][1::2,4,list(data["keys"]).index(1304)]
ax.axhline(0,color="#c8d2db",lw=.8)
ax.plot((a.t[1::2]-a.start)*1.e9,old,"o-",color=red,ms=4,label="Midpoint endpoint")
for j,marker,color,label in ((0,"x",green,"TR-BDF2 internal"),(1,"o",blue,"TR-BDF2 endpoint")):
    ax.plot((a.t[j::2]-a.start)*1.e9,a.x[j::2,5,1304-1056],marker+"-",ms=4,lw=1,color=color,label=label)
ax.set(yscale="symlog",xlabel="Time from permission (ns)",ylabel="Force (Pa, symmetric log scale)")
ax.legend(loc="lower left",fontsize=9)

ax = grid[0,1]
ax.set_title("B    Two distinct changes on the fixed parent",loc="left")
a = history("other16")
for j,color,label in ((4007,green,"4007 releases"),(3689,blue,"3689 stops")):
    times = (a.t-5.7429e-6)*1.e12
    y = np.array([r[f"r{j}"] for r in a.rows])
    bracket, = [r for r in a.brackets() if r["row"]==j]
    ax.axvline((bracket["end"]-5.7429e-6)*1.e12,ls="--",color=color,lw=1)
    ax.plot(times,y*1.e10,color=color,lw=1.5,label=label)
ax.set(xlabel="Time after 5.7429 µs (ps)",ylabel="Normalized phase reaction (10⁻¹⁰)")
ax.legend(loc="upper center",fontsize=9)

ax = grid[1,0]
ax.set_title("C    The same held row at 5.742906026 µs",loc="left")
bars = []
for name,ref in (("e32-7","other16"),("other16","e32-7")):
    r = next(x for x in rows("witness") if (x["run"],x["other"],x["row"])==(name,ref,4007))
    bars.append([r[k]*1.e11 for k in ("margin","after")])
for j,color,label in ((0,blue,"Own forces"),(1,red,"Swapped forces")):
    bars_at = ax.bar(np.arange(2)+(j-.5)*.29,np.array(bars)[:,j],width=.26,color=color,label=label)
    ax.bar_label(bars_at,fmt="%.3f",padding=3)
ax.axhline(0,color=dark,lw=.9)
ax.set(xticks=[0,1],xticklabels=["Split trajectory","Refined trajectory"],ylim=(-.85,5.15),
       ylabel="Row 4007 reaction (10⁻¹¹)")
ax.legend(loc="upper left",fontsize=9)

ax = grid[1,1]
ax.set_title("D    Sensitivity at shared clocks",loc="left")
series = [("u32","edge","Free 32"),("v64","edge","Free 64 shifted"),
          ("v64-4","edge","Free 64 shifted, split"),("e32-4","corner","Fixed 32, split"),
          ("e64-4","cparent","Fixed 64, split"),("e32-7","other16","Fixed 32, deeper split")]
clock = rows("differences")
values = [max(r["margin"] for r in clock if (r["run"],r["other"])==(n,s)) for n,s,_ in series]
pos = np.arange(len(series))
ax.barh(pos,values,color=[red if x>=.5 else green for x in values],height=.55)
ax.axvline(.5,color=dark,ls="--",lw=1.3)
ax.set(xscale="log",xlim=(.012,12),yticks=pos,yticklabels=[n for _,_,n in series],
       xlabel="Largest |reaction change| / held reaction")
ax.invert_yaxis()
for j,v in enumerate(values):
    ax.text(v*1.10,j,f"{v:.3g}",va="center",fontsize=9)
for ax in grid.ravel():
    ax.grid(axis="y",color="#d6dfe4",lw=.55)
    ax.set_axisbelow(True)
fig.savefig(base/"response.png",dpi=170)
