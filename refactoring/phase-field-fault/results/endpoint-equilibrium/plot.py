"""Hold motion and work at fixed physical durations. Read only retained tables."""
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

from audit import rows

folder = Path(sys.argv[1])
fig,axes = plt.subplots(2,2,figsize=(10.4,6.7),layout="constrained")
blue,red,green,gray = "#14567e","#b44222","#00806a","#59626e"
for ax in axes.flat:
    ax.spines[["top","right"]].set_visible(False)
    ax.grid(axis="y",alpha=.18)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=9)
for axis,title in zip(axes.flat,("A   Elastic wall hold","B   Elastic ramp work",
                                  "C   Signed hold travel","D   Signed friction work")):
    axis.set_title(title,loc="left",weight="bold",fontsize=12,pad=9)
a,b,c,d = axes.flat
# Measured cumulative four-step travel from the same wall control.
old = [r for r in rows(folder/"reflected.csv") if r["control"]=="midpoint"]
new = [r for r in rows(folder/"quiet.csv") if r["cells"]==2048 and r["mode"]=="wall"
       and r["unloads"]==1 and r["holds"]==4]
elastic = [r for r in rows(folder/"elastic.csv") if r["cells"]==2048]
for data,label,color,style in ((old,"Reflected",red,"o-"),(new,"Endpoint",blue,"s-")):
    a.plot([r["n"] for r in data],[1.e9*r["travel"] for r in data],style,c=color,label=label)
a.set_ylabel("Four-step station travel (nm)")
a.legend(frameon=False)
a.set_yscale("symlog",linthresh=1)
a.set_yticks([0,1,10,100,300],["0","1","10","100","300"])
for data,field,label,color in ((old,"ramp_defect","Reflected midpoint",red),
                               (elastic,"trapezoid","Endpoint trapezoid",blue),
                               (elastic,"simpson","Simpson + host",green)):
    b.plot([r["n"] for r in data],[abs(r[field]) for r in data],"o-",ms=4,color=color,label=label)
b.set_ylabel("Absolute work residual (J/m²)")
b.set_yscale("log")
b.legend(frameon=False,fontsize=9)
for ax in (a,b):
    ax.set_xscale("log",base=2)
    ax.set_xticks([6,12,24,48,96],["6","12","24","48","96"])
    ax.set_xlabel("Ramp increments in 1 s")

ref = next(r for r in rows(folder/"oracle.csv") if r["profile"]=="original" and
           r["law"]=="signed" and r["part"]=="hold" and r["tol"]==1.e-11)
for axis,field,label in ((c,"travel","Absolute station travel (μm)"),
                         (d,"fric","Friction work (μJ/m²)")):
    for method,col,symbol in (("M",blue,"o-"),("TR",red,"s-")):
        data = [r for r in rows(folder/"fixed.csv") if r["profile"]=="original" and
                r["law"]=="signed" and r["path"]=="common" and r["method"]==method]
        axis.plot([r["n"] for r in data],[1.e6*r[field] for r in data],symbol,c=col,label=method)
    axis.axhline(1.e6*ref[field],color=green,lw=1.6,ls="--",label="Reference")
    axis.set_yscale("log")
    axis.set_xscale("log",base=4)
    ticks = [4,16,64,256,1024]
    axis.set_xticks(ticks,list(map(str,ticks)))
    axis.set_xlabel("Hold increments in 1 s")
    axis.set_ylabel(label)
    axis.legend(frameon=False,fontsize=9)
fig.savefig(folder/"holds.png",dpi=165)
