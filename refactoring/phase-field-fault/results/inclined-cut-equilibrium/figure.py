"""Render from the archived CSV files alone."""
import csv
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

data = Path(sys.argv[1])
blue,red,gold,gray = "#096484","#bd371b","#ac6506","#44576c"


def read(name,**select):
    with (data/(name+".csv")).open() as stream:
        rows = [row for row in csv.DictReader(stream)
                if all(row[key]==value for key,value in select.items())]
    return {k:np.array([r[k] for r in rows],float) for k in rows[0] if k!="case"}


plt.rcParams.update({"font.size":10,"axes.titlelocation":"left","axes.titleweight":"bold",
                     "axes.spines.top":False,"axes.spines.right":False,"axes.labelcolor":gray,
                     "legend.frameon":False,"legend.fontsize":9,"text.color":"#172c40"})
fig,axes = plt.subplots(2,2,figsize=(11.2,7.1),layout="constrained")
fig.get_layout_engine().set(w_pad=.17,h_pad=.15,wspace=.045,hspace=.075)

ax = axes[0,0]
ax.set(title="A    The first hold step exceeds the cap",xlabel="Attempt midpoint (ms)",
       ylabel=r"Peak travel / $D_c$",xlim=(0,13),ylim=(-.018,.37))
a = read("attempts",case="serial")
t = 500*(a["parent"]+a["end"])
ok = a["veto"]==0
ax.axvspan(8*500/512,9*500/512,color="#e6eff2")
ax.axhline(.25,color=gray,ls="--",lw=1)
ax.plot(t[ok],a["ratio"][ok],"o-",ms=5,color=blue,label="Accepted")
ax.plot(t[~ok],a["ratio"][~ok],"x",mew=2,ms=9,color=red,label="Rejected")
ax.text(12.8,.263,"Cap 0.25",ha="right",color=gray)
ax.annotate("Retry 0.216",xy=(t[9],a["ratio"][9]),xytext=(4.15,.18),color=blue,
            arrowprops={"arrowstyle":"->","color":blue})
ax.legend(loc="upper left")

ax = axes[0,1]
ax.set(title="B    Cross-rank action needs the age derivative",xlabel="Centered perturbation factor",
       ylabel="Relative action error",xscale="log",yscale="log",ylim=(1.e-11,1.))
a = read("derivatives",case="parallel",other_owner="1")
ax.plot(a["eps"],a["omit_age"],"x-",color=red,label="Omit age derivative")
ax.plot(a["eps"],a["error"],"o-",color=blue,label="Complete tangent")
ax.axhline(1.e-8,color=gray,ls="--",lw=1,label="Action threshold")
ax.legend(loc="center left")
ax.set_xticks(a["eps"])

ax = axes[1,0]
ax.set(title="C    Final slip at common Q16 locations",xlabel="Distance along fault (m)",
       ylabel="Signed slip (µm)",ylim=(-.035,.62),xlim=(-.38,.38))
a = read("profile")
ax.plot(a["s"],a["sim_Q16_um"],color=blue,lw=2,label="Simulator path")
ax.plot(a["s"],a["Q16_um"],"o",mfc="white",markevery=12,ms=4,color=gold,label="Reduced Q16")
ax.legend(loc="upper left")

ax = axes[1,1]
ax.set(title="D    Time refinement increases frictional work",xlabel="Substeps per accepted interval",
       ylabel="Total work (J/m)",xscale="log",ylim=(3.105,3.365),xlim=(.88,36))
for order,style,color in [("8","o-",blue),("16","x",gold)]:
    a = read("refinement",order=order)
    ax.plot(a["split"],a["work"],style,color=color,ms=7,label="Reduced Q"+order)
ax.set_xticks(a["split"],[str(int(n)) for n in a["split"]])
ax.axhline(read("adaptive",cap="0.1")["work"][0],color=gray,ls="--",lw=1,label="Fresh clock, cap 0.10")
ax.legend(loc="lower right")
for ax in axes.flat:
    ax.grid(axis="y",color="#dce2ea",lw=.7)
    ax.set_axisbelow(True)
fig.savefig(data/"equilibrium.png",dpi=165)
