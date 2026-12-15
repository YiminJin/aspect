"""Plot signed consistency and independent spatial errors."""
import csv
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

folder=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent


def read(name):
    with (folder/name).open() as stream:
        return list(csv.DictReader(stream))


sample=read("snapshot.csv")
data=read("spatial.csv")
summary=read("resolution.csv")
cases=["16-4-128","16-4-256","16-4-512","16-8-256","32-4-256","32-8-512","48-8-512"]
colors={"cut":"#bb4a1e","own":"#007763"}
blue="#17324f"
plt.rcParams.update({"font.size":10,"axes.spines.right":False,"axes.spines.top":False,
                     "text.color":blue,"axes.labelcolor":blue,"axes.edgecolor":"#8091a0",
                     "xtick.color":"#3a5369","ytick.color":"#3a5369"})
fig=plt.figure(figsize=(11,7.3))
grid=fig.add_gridspec(2,2,left=.115,right=.97,bottom=.10,top=.86,wspace=.25,hspace=.50)
ax=fig.add_subplot(grid[0,:])
fig.text(.04,.95,"Material slip and spatial resolution",fontsize=17,weight="bold")
fig.text(.04,.91,"55 MPa triangular loading   /   0–0.5 s   /   adaptive time references",color="#50697e")
x=np.array([float(row["x_m"]) for row in sample])
ax.set_title(f"A    Station slip minus elastic inventory change at {float(sample[0]['time_s']):.4f} s",
             loc="left",weight="bold",pad=9)
for rule,label in [("cut","Reconstructed reaction"),("own","Carried reaction")]:
    delta=[(float(row[f"{rule}_integral"])-float(row[f"{rule}_inventory"]))/1000 for row in sample]
    ax.plot(x,delta,marker=".",ms=3.5,lw=1.2,color=colors[rule],label=label)
ax.legend(frameon=False,fontsize=9,loc="upper left")
ax.grid(axis="y",lw=.6,color="#d9e4e6")
ax.set_axisbelow(True)
ax.set(xlabel="Station position (m)",ylabel="Difference (mm)",xlim=(.125,.875))
for j,(key,title,units,scale) in enumerate([("f","B    Mechanical reaction","RMS error (kPa)",1000),
                                             ("age","C    Sampled age","RMS error (ms)",1000)]):
    ax=fig.add_subplot(grid[1,j])
    ax.set_title(title,loc="left",weight="bold",pad=9)
    ax.set_ylim(len(cases)-.5,-.5)
    ax.grid(axis="x",lw=.6,color="#d9e4e6")
    ax.set_axisbelow(True)
    for i,case in enumerate(cases):
        values=[]
        for rule in ("cut","own"):
            record=next(r for r in data if r["case"]==f"{rule}-{case}" and r["field"]==key
                        and r["location"]=="common")
            values.append(scale*float(record["rms"]))
        ax.plot(values,[i,i],lw=1.7,color="#b5c4d4",zorder=1)
        ax.scatter(values[0],i,s=54,facecolor="none",edgecolor=colors["cut"],lw=1.6)
        ax.scatter(values[1],i,s=23,color=colors["own"])
    ax.set_yticks(range(len(cases)),[c.replace("-"," / ") for c in cases] if j==0 else [""]*len(cases))
    ax.set_xlim(left=0)
    ax.set_xlabel(units)
    if j==0:
        ax.set_ylabel("N / order / labels")
fig.savefig(folder/"spatial.png",dpi=165,facecolor="white")
