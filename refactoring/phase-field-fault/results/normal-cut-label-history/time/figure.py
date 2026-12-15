"""Plot the archived 55 MPa comparison at N16 Q4 and 256 labels."""
import csv
from pathlib import Path
import sys
import matplotlib.pyplot as plt
import numpy as np

folder = Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent


def read(name):
    with open(folder/(name+".csv")) as src:
        return list(csv.DictReader(src))


def values(rows, key):
    return np.array([float(row[key]) for row in rows])


series, stages, errors = [read(name) for name in ("series","cut31","errors")]
ink, red, teal = "#1a3553","#b54716","#037c73"
plt.rcParams.update({"font.size":10, "axes.spines.right":False, "axes.spines.top":False,
                     "axes.edgecolor":"#9eadbb", "axes.labelcolor":ink, "text.color":ink,
                     "xtick.color":ink, "ytick.color":ink, "legend.frameon":False})
fig, axes = plt.subplots(2,2,figsize=(11.5,7.8))
fig.subplots_adjust(left=.085,right=.969,bottom=.092,top=.86,wspace=.25,hspace=.43)
fig.suptitle("Station history and midpoint error at 55 MPa",x=.085,y=.976,
             ha="left",fontsize=17,weight="bold")
fig.text(.085,.908,"48 mechanical cuts    /    256 material stations    /    1 µm slip distance",color="#516475")
for ax in axes.flat:
    ax.grid(axis="y",color="#dde5eb")
    ax.set_axisbelow(True)
    ax.tick_params(length=3)
    ax.minorticks_off()
for ax,kind in zip(axes[0],["polynomial","station"]):
    data = [r for r in series if r["case"]==f"55-{kind}"]
    ax.set_yscale("log")
    ax.set(xlim=(.123,.254),ylim=(.01,3500),xlabel="Physical time (s)",ylabel="Peak absolute speed (mm/s)")
    ax.set_yticks([.01,.1,1,10,100,1000],["0.01","0.1","1","10","100","1000"])
    ax.minorticks_off()
    ax.set_title("A    Interpolated old response" if kind=="polynomial" else "B    Station elastic history",
                 loc="left",weight="bold",pad=9)
    ax.plot(values(data,"t"), values(data,"all_mm_s"),color=red,lw=2.3,label="All stations")
    ax.plot(values(data,"t"), values(data,"used_mm_s"),color=teal,lw=1.9,ls="--",label="Stations sampled at cuts")
    ax.plot(values(data,"t"), values(data,"cut_mm_s"),color=ink,lw=1.6,label="Mechanical cuts")
    if kind=="station":
        ax.legend(loc="upper left",fontsize=9)
        ax.annotate("1.244 mm/s",xy=(.14077,1.244),xytext=(.171,5),
                    arrowprops=dict(arrowstyle="-",color=red),color=red)
    else:
        ax.annotate("973 mm/s",xy=(.2307,973),xytext=(.176,1450),
                    arrowprops=dict(arrowstyle="-",color=red),color=red)
left, right = axes[1]
left.set_title("C    Signed slip error at x = 0.62066 m",loc="left",weight="bold",pad=9)
left.axhline(0,color="#98a4b1")
for kind,color,label in [("polynomial",red,"Interpolated"),("station",teal,"Station")]:
    data=[row for row in stages if row["case"]==f"55-{kind}-32"]
    own = kind=="station"
    left.plot(values(data,"t"),values(data,"error_um"),marker="o",mfc=color if own else "white",
              color=color,ms=4 if own else 8,ls="--" if own else "-",lw=1.4,label=label)
    samples=[row for row in errors if row["case"].startswith(f"55-{kind}-") and row["case"].split("-")[-1].isdigit()]
    counts=[int(r["case"].split("-")[-1]) for r in samples]
    right.loglog(counts, values(samples,"peak_U_um"),color=color,marker="o",lw=1.7,label=label)
left.set(xlabel="Endpoint time (s)",ylabel="32 steps minus time limit (µm)",xlim=(.12,.26),ylim=(-5.,5.5))
left.legend(loc="upper right",fontsize=9)
right.set_title("D    Maximum slip error across cuts and time",loc="left",weight="bold",pad=9)
right.set(xlabel="Uniform midpoint steps in 0.5 s",ylabel="Peak absolute error (µm)",ylim=(.014,13))
right.set_xticks(counts, [str(n) for n in counts])
right.set_yticks([.03,.1,.3,1,3,10],["0.03","0.1","0.3","1","3","10"])
right.minorticks_off()
right.legend(loc="lower left",fontsize=9)
fig.savefig(folder/"time.png",dpi=160)
