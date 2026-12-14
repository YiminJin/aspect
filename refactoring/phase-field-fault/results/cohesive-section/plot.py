"""Render the retained stationary data with no dependency on the reference script."""
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np


def read(name):
    return np.genfromtxt(folder/(name+".csv"),delimiter=",",names=True,dtype=None,encoding="utf8")


folder = Path(sys.argv[1])
branch = read("base-2048")
curve = read("walls")
profile = read("profile")
errors = read("errors")
reference = errors[errors["quantity"]=="r"]
blue,green,red,gray = "#175481","#087265","#BD471B","#5D6670"

plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                     "axes.titlelocation":"left","axes.titleweight":"bold",
                     "axes.labelcolor":"#233849","axes.edgecolor":"#778793",
                     "axes.titlecolor":"#183349","legend.frameon":False})
fig,axes = plt.subplots(2,2,figsize=(10.5,7),layout="constrained")
for ax in axes.flat:
    ax.set_axisbelow(True)
    ax.grid(axis="y",color="#e5ebed")
    ax.margins(x=.02,y=.05)

a,b,c,d = axes.flat
u = np.r_[0.,branch["u"]]
r = np.r_[1.,branch["r"]]
a.set(title="A   Slip control",xlabel="Recoverable slip U (mm)",ylabel="Traction t (kPa)")
a.plot(u,r,color=blue,lw=2.4,label="DGQ2 section")
a.plot(reference["u"],reference["continuum"],"o",mfc="white",mec=red,ms=5,label="Continuum")
a.plot([1.8,0],[branch["r"][branch["u"]==1.8][0],0],"--",color=gray,label="Fixed damage")
a.legend()

b.set(title="B   Wall control",xlabel="Wall offset Δ (mm)",ylabel="Traction t (kPa)")
for length,color in ((.5,green),(2.,red)):
    data = curve[curve["length"]==length]
    b.plot([0,length],[0,1],":",color=color,lw=1.5)
    b.plot(np.r_[length,data["v"]],r,color=color,lw=2.3,label=f"L = {length:g} m")
    if length==2.:
        i = np.argmin(data["v"])
        b.plot(data["v"][i],data["r"][i],"o",color=red,ms=5)
        b.annotate("Fold",xy=(data["v"][i],data["r"][i]),xytext=(2.22,.72),
                   arrowprops=dict(arrowstyle="->",color=red),color=red)
b.plot([],[],":",color=gray,label="Intact")
b.legend(loc="upper right")

c.set(title="C   Work and storage",xlabel="Recoverable slip U (mm)",ylabel="Energy per area (J/m²)")
for key,label,color in (("total","Total",blue),("surface","Surface",green),("spring","Spring",red)):
    c.plot(u,np.r_[0.,branch[key]],color=color,lw=2.2,label=label)
c.plot(branch["u"][::9],branch["work"][::9],"o",mfc="white",mec=gray,ms=4,label="Work")
c.legend(loc="upper left")

x = profile["x"]
d.set(title="D   Concentration and local unloading",xlabel="Distance |z| / ℓ",ylabel="Engineering shear a")
for key,color in (("90",blue),("95",red)):
    d.plot(x,profile["a"+key],color=color,lw=2.3,label="D = 0."+key)
d.set_xlim(0,.25)
matched = read("redistribution")
d.axvline(matched["crossing"][matched["name"]=="base-2048"].item(),color=gray,ls=":",lw=1.4)
d.fill_between(x,profile["a90"],profile["a95"],where=profile["delta"]<0,color=blue,alpha=.18)
d.legend(loc="upper left",bbox_to_anchor=(.28,1))
inset = d.inset_axes([.62,.5,.34,.44])
for key,color in (("90",blue),("95",red)):
    inset.plot(x,profile["d"+key],color=color,lw=1.7)
inset.set(xlim=(0,2),ylim=(0,1),xticks=(0,1,2),yticks=(0,1),xlabel="|z| / ℓ",ylabel="Phase d")
inset.tick_params(labelsize=8)
fig.savefig(folder/"section.png",dpi=180)
