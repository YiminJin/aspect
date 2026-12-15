"""Regenerate the signed hold and endpoint comparison from retained data."""
from pathlib import Path
import sys
import numpy as np
import matplotlib.pyplot as plt

folder = Path(sys.argv[1])
data = np.genfromtxt(folder/"steps.csv",names=True,delimiter=",",dtype=None,encoding="utf8")
holds = np.genfromtxt(folder/"holds.csv",names=True,delimiter=",",dtype=None,encoding="utf8")
plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                     "axes.titlelocation":"left","axes.titleweight":"bold",
                     "axes.labelcolor":"#183349","axes.titlecolor":"#183349",
                     "axes.edgecolor":"#718495","legend.frameon":False})
blue,red,green = "#175481","#b5451b","#007468"
fig,(a,b,c) = plt.subplots(1,3,figsize=(12.6,3.8),layout="constrained")
for ax in (a,b,c):
    ax.set_axisbelow(True)
    ax.grid(axis="y",color="#e0e8ee")
for ax in (a,b):
    ax.axhline(0,color="#8093a1",lw=1)
    ax.set_xticks([.25,.5,.75,1])
    ax.set_xlabel("Time in hold (s)")
a.set(title="A   Signed slip",ylabel="Increment ΔU (nm)")
b.set(title="B   Endpoint error",ylabel="Near-center shear error (%)")
for label,title,color,marker in (("wall-1-4-midpoint","Wall",blue,"o"),
                                 ("slip-1-4-midpoint","Slip",green,"s"),
                                 ("wall-1-4-damped","Wall, first θ = 0.75",red,"^")):
    trace = data[(data["space"]=="Q2")&(data["label"]==label)&(data["stage"]=="hold")&(data["du"]==.1)]
    t = np.cumsum(trace["dt"])
    a.plot(t,1.e9*trace["change"],marker=marker,color=color,lw=1.8,label=title)
    b.plot(t,trace["center"],marker=marker,color=color,lw=1.6,ls=":" if color==green else "-",
           ms=4 if color==green else 7,mfc="white" if color==blue else color)
a.legend(fontsize=8,ncol=2,loc="lower left",bbox_to_anchor=(0,-.01))
a.set_ylim(-145,100)
c.set(title="C   Ramp refinement",
      ylabel="Wall-hold line travel (nm)")
main = holds[(holds["space"]=="Q2")&(holds["name"]=="fine-2048")&
             (holds["mode"]=="wall")&(holds["control"]=="midpoint")&(holds["unloads"]==1)]
for test,title,color in ((main["holds"]==4,"4 hold steps",blue),
                         (np.isclose(main["du"]*main["holds"],.6),"Matched step sizes",red)):
    values = main[test]
    c.loglog(values["du"],values["travel"]*1.e9,"o-",color=color,label=title)
c.set_xticks(values["du"],[".1",".05",".025",".0125",".00625"])
c.set_xlabel("Ramp increment Δu")
c.legend(fontsize=9)
fig.savefig(folder/"hold.png",dpi=170)
