"""Replot the native reference, two signed phase defects and frozen reload."""
from pathlib import Path
import csv
import sys

import matplotlib.pyplot as plt
import numpy as np
from fixtures import Profile, m

folder = Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent
data = folder/"data"
blue, amber, green, gray = "#22548c", "#ae411b", "#00766c", "#475764"
plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                     "axes.spines.left":False,"axes.spines.bottom":False,"axes.titleweight":"bold",
                     "text.color":"#172e40","axes.labelcolor":gray,"xtick.color":gray,"ytick.color":gray})
fig, axes = plt.subplots(2,2,figsize=(11,7.4),layout="constrained")


def read(file):
    with (data/(file+".csv")).open() as stream:
        return list(csv.DictReader(stream))


for ax in axes.flat:
    ax.grid(axis="y",color="#dde5ed")
    ax.tick_params(length=0, pad=5)
    ax.set_axisbelow(True)
a,b,c,d = axes.flat
a.set_title("A   Matched Q2 section",loc="left",pad=14)
s = Profile(64,"Q2",8)
with np.load(Path(__file__).resolve().parent.parent/"phase-equilibrium-handoff/data/Q2.npz") as source:
    phi = s.P@source["D"]
    H = m*phi*(1+phi)/(1-phi)**2
    r = source["r"]*1000
    a.plot(r,phi,color=blue,lw=2,label="Phase φ")
    a.plot(r,H/(1+H),color=green,lw=2,ls="--",label="Fraction F")
a.set(xlabel="Normal position r (mm)",ylabel="Dimensionless",xlim=(-250,250),ylim=(-.01,.27))
a.legend(loc="upper right",frameon=False)

b.set_title("B   Rebalanced uniform donor",loc="left",pad=14)
b.axhline(0,color=gray,lw=.8)
rows = read("free_rows")
for middle, label, color in [(True,"Middle",green),(False,"Face traces",amber)]:
    group = [r for r in rows if (int(r["row"])%3==1)==middle]
    b.scatter([float(r["r_mm"]) for r in group],[float(r["R_J_m2"])*1.e6 for r in group],
              color=color,label=label,s=10)
b.set(xlabel="Free control position r (mm), right half",ylabel="Phase residual (µJ/m²)")
b.legend(frameon=False,loc="upper right")

c.set_title("C   Sensitivity of the most negative row",loc="left",pad=14)
equilibrium = {r["case"]:r for r in read("equilibrium")}
x = np.arange(4)
cases = ["matched64","rounded","rule64","converted64"]
for dx,column,label,color,marker in [(-.09,"min_J_m2","C++",blue,"o"),(.09,"min_15D","15D replay",amber,"D")]:
    c.scatter(x+dx,[-float(equilibrium[k][column]) for k in cases],color=color,label=label,s=38,marker=marker)
c.set_yscale("log")
c.axhline(1.e-10,color=gray,lw=1,ls="--")
c.text(3.36,1.6e-10,"Threshold",ha="right",color=gray)
c.set(xticks=x,xticklabels=["Matched","Rounded φ","Q8 → Q4","Rebalanced"],
      xlim=(-.5,3.5),ylim=(6.e-13,.001),ylabel="−min R (J/m²)")
c.legend(frameon=False,loc="upper left")

d.set_title("D   Signed perturbation after the hold",loc="left",pad=14)
history = [r for r in read("history") if r["case"]=="matched64" and int(r["step"])<=6]
for key,label,color,marker in [("travel_m","Travel",blue,"s"),("slip_m","Signed slip",amber,"o")]:
    changes = [0]+[(float(r[key])-float(history[0][key]))*1.e9 for r in history]
    d.plot(np.arange(7)/4,changes,label=label,color=color,lw=2,marker=marker,ms=5)
d.set(xlabel="Time since transfer (s)",ylabel="Change from transfer (nm)",xticks=np.arange(7)/4)
d.axvspan(0,1,color="#eaf2f4",zorder=-2)
d.text(.5,15,"Fixed walls",color=gray,ha="center")
d.legend(frameon=False,loc="upper left")
fig.savefig(folder/"transfer.png",dpi=160)
