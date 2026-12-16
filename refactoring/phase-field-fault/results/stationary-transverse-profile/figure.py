"""One figure from the committed histories. No ASPECT or pilot input."""
from pathlib import Path
import csv
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from mechanics import fraction

here = Path(__file__).resolve().parent
data = Path(sys.argv[1]) if len(sys.argv)>1 else here/"data"


def rows(name):
    with (data/f"{name}.csv").open() as stream:
        return list(csv.DictReader(stream))


def curve(records, profile, x, y):
    return np.array([(float(row[x]), float(row[y])) for row in records if row["profile"]==profile]).T


plt.rcParams.update({"font.size":10, "axes.spines.top":False, "axes.spines.right":False,
                     "axes.edgecolor":"#9caebb", "axes.titleweight":"bold",
                     "axes.labelcolor":"#183043", "text.color":"#183043",
                     "xtick.color":"#294151", "ytick.color":"#294151", "legend.frameon":False})
fig, ((a, b), (c, d)) = plt.subplots(2, 2, figsize=(11.4, 7.8))
fig.subplots_adjust(left=.085, right=.978, bottom=.09, top=.87, hspace=.43, wspace=.23)
for ax in (a,b,c,d):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e1e8ed", lw=.85)
    ax.tick_params(length=3)
pal = [("flat", "Flat", "#1a528b", "-"), ("taper", "Taper", "#c24f14", "-"),
       ("control", "Second-moment control", "#00866b", "--")]
history = rows("history")
locations = rows("locations")
elastic = [r for r in rows("weighting") if r["n"]=="96" and r["zone"]=="patch"]
for ax, title in zip((a,b,c,d), ("A   Same integrated shear fraction", "B   Locked response at 4D",
                                 "C   Slip across the band length at 13D", "D   Work during loading and unloading")):
    ax.set_title(title, loc="left", pad=10)
lines = []
for profile, label, color, style in pal:
    args = dict(color=color, linestyle=style, lw=2.1)
    r = np.linspace(-75,75,1201)
    line, = a.plot(r, fraction(profile,r/62.5), label=label, **args)
    lines.append(line)
    x, stress = curve(elastic, profile, "scale_m", "locked_MPa")
    _, weighted = curve(elastic, profile, "scale_m", "intact_MPa")
    b.plot(x*1000, stress, marker="o", **args)
    b.plot(x*1000, weighted, marker="o", ls="none", markerfacecolor="white", color=color, ms=5)
    b.vlines(x*1000, weighted, stress, color=color, lw=.9)
    x, slip = curve(locations, profile, "s_m", "slip_um")
    c.plot(x*1000, slip, **args)
    x, work = curve(history, profile, "end_D", "work")
    d.plot(np.r_[0,x], np.r_[0,work], **args)
    offset = {"flat":6, "taper":0, "control":-6}[profile]
    d.annotate(f"{work[-1]:.2f}", (13,work[-1]), xytext=(5,offset), textcoords="offset points",
               color=color, va="center", fontsize=9)
a.set(xlabel="Normal coordinate r  (mm)", ylabel="F  (dimensionless)", xlim=(-75,75),
      ylim=(-.01,.41), xticks=[-62.5,-30,0,30,62.5])
b.set(xlabel="Normal load scale  (mm)", ylabel="Central mean traction  (MPa)",
      xlim=(77,123), xticks=[80,100,120], ylim=(50,59))
b.legend(handles=[Line2D([],[],marker="o",mfc=fill,ls="",color="#536375",label=label)
                  for fill,label in (("white","Intact field"),("#536375","Locked solve"))],
         loc="upper right",fontsize=9,ncol=2,columnspacing=1,handletextpad=.25)
c.set(xlabel="Along-fault position s  (mm)", ylabel="Signed slip  (µm)",
      xlim=(-375,375), xticks=np.arange(-375,376,125), ylim=(-.35,16.8))
d.axvspan(8,9,color="#e5ebed",zorder=-2)
d.axvline(4,color="#98aab3",lw=.8,zorder=0)
d.text(8.5,120,"Hold",rotation=90,va="center",ha="center",color="#475868",fontsize=9)
d.set(xlabel="Time / D",ylabel="Cumulative work  (J/m)",xlim=(0,15),ylim=(-7,245),
      xticks=[0,2,4,6,8,9,11,13])
fig.legend(handles=lines, loc="upper center", ncol=3, handlelength=3, fontsize=11, bbox_to_anchor=(.51,.99))
fig.savefig(data.parent/"profiles.png", dpi=165, facecolor="white")
