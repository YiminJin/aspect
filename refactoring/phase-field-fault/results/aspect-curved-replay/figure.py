"""Plot the archived observations directly. All axes show physical units."""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from reduce import signals, table

here = Path(__file__).resolve().parent
data = here/"data"
blue, rust, green, ink = "#115b8e", "#b64318", "#007464", "#172e40"
plt.rcParams.update({"font.size":10, "axes.spines.top":False, "axes.spines.right":False,
                     "axes.titleweight":"bold", "axes.titlepad":12, "text.color":ink,
                     "axes.labelcolor":ink, "axes.edgecolor":"#aebac4", "legend.frameon":False})
fig, axes = plt.subplots(2, 2, figsize=(11.5, 6.9), layout="constrained")
fig.get_layout_engine().set(w_pad=.14, h_pad=.16, wspace=.05, hspace=.04)
for ax in axes.flat:
    ax.set_axisbelow(True)
    ax.grid(True, color="#e3e8eb", lw=.7)

a, b = axes[0]
a.set_title("A    Release of the four leading rows", loc="left")
ranks = table(data/"declining.csv.gz")
for level, name in enumerate(("iDeep", "iAll")):
    picks = [r for r in ranks if r["run"]==name and r["solver"]=="native"][:4]
    lo, hi = [(float(picks[0][k])-float(picks[0]["start"]))*1.e12 for k in ("last_hold", "first_move")]
    delay = float(picks[0]["delay"])*1.e12
    a.plot([lo,hi],[level]*2,"|-",color=blue,ms=17,lw=3, label="First growth bracket" if not level else None)
    a.scatter(delay,level,marker="D",s=50,color=rust,zorder=3,label="Secant estimate" if not level else None)
    a.text(delay, level+.14, f"{delay:.2f} ps", ha="center", color=rust)
a.set(yticks=[0,1], yticklabels=["iDeep","iAll"], ylim=(-.7,1.45), xlim=(324.5,337.5),
      xlabel="Elapsed time from 5.34912109375 µs (ps)")
a.legend(loc="lower center", ncols=2, fontsize=9)

b.set_title("B    Inherited rate difference at section 1154", loc="left")
x,y = [signals(data,name) for name in ("iAll","iDeep")]
i, = np.flatnonzero(x["keys"]==1154)
t = (x["time"][1:,0]-x["time"][1,0])*1.e12
u, v = x["V"][1:,:,i], y["V"][1:,:,i]
b.plot(t,(u[:,0]-v[:,0])*1.e6,color=blue,lw=2,label="ASPECT")
b.plot(t,(u[:,1]-v[:,1])*1.e6,"o",mfc="none",ms=6,color=rust,label="Python")
b.plot(t,(1.e-8+1.e-4*np.maximum(abs(u[:,0]),abs(v[:,0])))*1.e6,ls="--",color=green,label="Mixed limit")
b.set(xlim=(298,342.5), ylim=(-.055,1.14), xlabel="Elapsed time from 5.34912109375 µs (ps)",
      ylabel="V(iAll) − V(iDeep) (µm/s)")
b.legend(loc="upper left",fontsize=9)

c,d = axes[1]
c.set_title("C    Growth overlaps at both tips", loc="left")
events = table(data/"events.csv")
for level, n in enumerate((64,32)):
    e = next(r for r in events if r["run"]=="active"+str(n))
    ticks = [(float(e[k])-5.7428e-6)*1.e12 for k in ("release_lo","release_hi","stop_lo","stop_hi")]
    for l, r, label, color in zip(ticks,ticks[1:],("Release","Overlap","Stop"),(blue,green,rust)):
        c.barh(level,r-l,left=l,height=.23,color=color,label=label if not level else None)
    c.text((ticks[1]+ticks[2])/2,level+.19,f"≥ {np.floor(100*(ticks[2]-ticks[1]))/100:.2f} ps",ha="center",color=green)
c.set(yticks=[0,1], yticklabels=["64","32"], ylim=(-.7,1.5), xlim=(-20,9),
      ylabel="Nominal grid", xlabel="Time relative to 5.7428 µs (ps)")
c.legend(ncols=3,loc="lower center",fontsize=9)

d.set_title("D    Signed section rates at 5.75 µs", loc="left")
s = signals(data,"active64")
sections = table(data/"sections.csv")
position = np.array([float(sections[k]["x_m"])*1.e3 for k in s["keys"]])
assert (s["V"][-1]>0).all()
for k, group in enumerate((slice(0,98), slice(98,162), slice(162,None))):
    d.semilogy(position[group],s["V"][-1,0,group],color=blue,lw=2,label="ASPECT" if not k else None)
    d.semilogy(position[group],s["V"][-1,1,group],"o",mfc="none",color=rust,ms=4,
               markevery=3,label="Python" if not k else None)
d.set(xlabel="Section foot x (mm)", ylabel="V (m/s)", ylim=(1.e-47,1.e5), xlim=(-110,110),
      yticks=[1.e-40,1.e-30,1.e-20,1.e-10,1.])
d.text(0,1.e-7,"64 established",ha="center",color=blue)
d.text(0,1.e-30,"98 new on each side",ha="center",color=blue)
d.legend(loc="center",ncols=2,fontsize=9)
fig.savefig(sys.argv[1] if len(sys.argv)>1 else here/"replay.png", dpi=160)
