"""Recreate the Stage 18H comparison from the compact exports."""
import csv
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

folder, output = map(Path,sys.argv[1:])
def read(name):
    with (folder/(name+".csv")).open() as stream:
        return list(csv.DictReader(stream))

blue,teal,red,ink = "#285591","#00867c","#bc4a29","#1f3044"
plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                     "axes.edgecolor":"#bcc9cf","axes.labelcolor":ink,"text.color":ink,
                     "xtick.color":ink,"ytick.color":ink,"axes.titleweight":"bold"})
fig,axes = plt.subplots(2,2,figsize=(12,7.2))
fig.subplots_adjust(left=.115,right=.97,bottom=.1,top=.812,hspace=.57,wspace=.4)
fig.text(.04,.94,"Internal slip and displacement across the fault",fontsize=19,weight="bold")
fig.text(.04,.889,"6 × 4 specimen   /   8 µs ramp and fixed walls   /   ℓ = 62.5 mm",fontsize=11)

a,b = axes[0]
a.set_title("A    Unit control at 60–70 µm core slip",loc="left",pad=12)
internal = next(r for r in read("internal") if r["grid"] == "3" and r["model"] == "base")
unit = [r for r in read("signals") if (r["grid"],r["model"],r["trigger"]) == ("3","base","internal")]
for field,label,color,dx in (("M","Strip mean",blue,-.18),("W","Wake",teal,.18)):
    values = [float(internal[field])*1.e6]+[float(r[field])/1000 for r in unit]
    a.bar(np.arange(5)+dx,values,width=.34,color=color,label=label)
a.set_xticks(range(5),["Slip","0.5 ℓ","1 ℓ","1.5 ℓ","Wall"])
a.set_ylabel("Increment (µm)")
a.set_ylim(0,6.25)
a.legend(frameon=False,loc="upper right")
a.text(4,.16,"0",ha="center")

pairs = [r for r in read("pairs") if (r["box"],r["field"],r["h"]) == ("6x4","W","1")]
def values(trigger,side,field):
    return np.array([float(r[field]) for r in pairs if r["trigger"] == trigger and r["side"] == side])


def interval(ax,row,v,color):
    ax.plot([min(v),max(v)],[row,row],color=color,lw=3,solid_capstyle="round")
    ax.scatter(v,np.full_like(v,row),s=36,color=color,edgecolors="white",linewidths=.6,zorder=3)


b.set_title("B    Wake difference at h = ℓ",loc="left",pad=12)
b.axvline(0,lw=1,color=ink)
for i,(trigger,quantity) in enumerate((("internal","D"),("axis","D"),("axis","C"))):
    for side,color,offset in (("-",blue,.13),("+",red,-.13)):
        interval(b,2-i+offset,values(trigger,side,quantity),color)
b.set_yticks([2,1,0],["Core trigger\nUnmatched","Axis trigger\nRaw","Axis trigger\nCorrected"])
b.set_ylim(-.4,2.65)
b.set_xlim(-5.5,5.5)
b.set_xlabel("Persistent minus initial (nm)")
for x,color,label in ((-4.9,blue,"0.1 s target"),(1.3,red,"10 s target")):
    b.text(x,2.43,label,color=color,weight="bold")

for ax,side,title in zip(axes[1],("-","+"),("C    0.1 s target","D    10 s target")):
    ax.set_title(title+"   /   axis trigger",loc="left",pad=12)
    w = values("axis",side,"WI")
    p = values("axis",side,"WP")
    q = p-values("axis",side,"leak")
    for y,v,color in ((2,w,blue),(1,p,teal),(0,q,red)):
        interval(ax,y,v,color)
    lo,hi = max(min(w),min(q)),min(max(w),max(q))
    if hi > lo:
        ax.axvspan(lo,hi,color=ink,alpha=.10,lw=0)
    label = f"Overlap  {hi-lo:.3f} nm" if hi > lo else f"Gap  {lo-hi:.3f} nm"
    ax.text(.02,.91,label,transform=ax.transAxes,weight="bold",color=red)
    ax.set_yticks([2,1,0],["Initial","Persistent","Corrected\npersistent"])
    ax.set_ylim(-.42,2.65)
    ax.set_xlabel("Wake increment (nm)")
    ax.ticklabel_format(useOffset=False,axis="x")
for ax in axes.flat:
    ax.set_axisbelow(True)
    ax.grid(axis="y" if ax is a else "x",color="#e0e7ea",lw=.8)
    ax.tick_params(length=0,pad=6)
fig.savefig(output/"gauges.png",dpi=180)
