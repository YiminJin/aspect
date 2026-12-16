"""Rebuild the review figure from the compact evidence only."""
import csv
from pathlib import Path
import sys
import matplotlib.pyplot as plt
import numpy as np

root = Path(sys.argv[1])
blue, orange, green, gray = "#14598c", "#c04718", "#087766", "#495766"


def records(pattern):
    for p in sorted(root.glob(pattern+".csv")):
        with p.open() as f:
            yield from csv.DictReader(f)


plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                     "axes.titleweight":"bold","axes.titlelocation":"left","axes.titlepad":12})
fig,axs = plt.subplots(2,2,figsize=(11,7.3),layout="constrained")
for ax in axs.ravel():
    ax.grid(True,axis="y",color="#dfe4e9",lw=.7)
    ax.set_axisbelow(True)
a,b,c,d = axs.ravel()
a.set_title("A    Polynomial force on the same Q2 mesh")
for case,color,label in [("N16-a0-s1-",orange,"0° shifted"),("N16-a30-s0-",blue,"30° centered")]:
    pts = {r["rule"]:(float(r["cuts"]),float(r["relative"])) for r in records("patch")
           if r["case"].startswith(case) and r["test"]=="load"}
    x,y = zip(*sorted(v for k,v in pts.items() if k!="fitted"))
    a.semilogy(x,y,".-",color=color,label=label+", uniform")
    a.plot(*pts["fitted"],"D",color=color)
a.plot([],[],"D",color=gray,label="Fitted panels")
a.set(xlabel="Mechanical cuts",ylabel="Relative load error",ylim=(1.e-16,10))
a.legend(frameon=False,loc="center right")

b.set_title("B    Physical return at 30° over 60 ms")
cpu = {r["case"]:float(r["evaluate_s"]) for r in records("physical")}
for r in records("accuracy"):
    tag = r["case"]
    if not tag.endswith("-k128-r0"):
        continue
    method,labels = tag.split("-")[4:6]
    offset = labels!="l0"
    label = labels[1:] if offset else method.replace("fitted","Q").replace("bounded4","Q4 ≤ 1 cm")
    color = orange if offset else (green if method=="bounded4" else blue)
    x,y = cpu[tag],float(r["load"])
    b.semilogy(x,y,"^" if offset else "o",color=color)
    b.annotate(label,(x,y),xytext=(5,4),textcoords="offset points",color=color,fontsize=9)
b.set(xlabel="Evaluation CPU time (s)",ylabel="Relative correction error",ylim=(1.e-7,.065))
b.margins(x=.16)
b.plot([],[],"o",color=blue,label="Collocated")
b.plot([],[],"^",color=orange,label="Separate stations")
b.legend(frameon=False,loc="lower left")

z = np.genfromtxt(root/"profiles.csv",delimiter=",",names=True)
c.set_title("C    Slip after 20 ms at common probes")
d.set_title("D    Age reconstructed from stored stations")
c.plot(z["s"],z["exact_slip"]*1.e6,"--",color=gray,label="Analytic projection")
c.plot(z["s"],z["own_slip"]*1.e6,color=blue,label="Q2 projection")
c.set(ylabel="Signed slip (µm)",xlabel="Along-band position s (m)",xlim=(-.025,.2))
c.legend(frameon=False)
for k,color,label in [(128,orange,"128 separate"),(0,blue,"176 collocated"),(512,green,"512 separate")]:
    d.plot(z["s"],1.e3*(z["theta"+str(k)]-z["own_age"]),label=label,color=color)
d.set(xlabel="Along-band position s (m)",ylabel="Age error at 20 ms (ms)",xlim=(-.025,.2))
d.legend(frameon=False)
fig.savefig(root/"review.png",dpi=165)
