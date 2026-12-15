"""Recreate the review figure from the two compact trajectory tables."""
import csv
from pathlib import Path
import sys
import matplotlib.pyplot as plt
import numpy as np

folder=Path(sys.argv[1])


def read(name):
    with (folder/name).open() as f:
        return list(csv.DictReader(f))


def column(rows,key):
    return np.array([float(r[key]) for r in rows])


rows=read("evolution.csv")
series=lambda case: [row for row in rows if row["case"]==case]
plt.rcParams.update({"font.size":10,"axes.spines.right":False,"axes.spines.top":False,
                     "axes.edgecolor":"#718096","axes.labelcolor":"#263c52",
                     "text.color":"#183046","ytick.color":"#41586a","xtick.color":"#41586a"})
fig,axes=plt.subplots(2,2,figsize=(11,7.4))
fig.subplots_adjust(hspace=.48,wspace=.25,left=.088,right=.973,top=.85,bottom=.09)
fig.suptitle("Triangular loading on a frozen cohesive band",x=.087,y=.982,ha="left",
             fontsize=17,weight="bold")
colors=["#a0a7b3","#7d529f","#c25c18","#087b76","#132f55"]
for ax in axes.flat:
    ax.grid(axis="y",color="#e1e7ea",lw=.7)
    ax.set_axisbelow(True)
for j,(load,names) in enumerate([(55,["history","t55-4","parallel55","t55-16","t55-32"]),
                                 (110,["t110-2","t110-4","split110","t110-16","t110-32"])]):
    ax=axes[0,j]
    ax.set_title(f"{'AB'[j]}    {load} MPa loading scale",loc="left",weight="bold",pad=8)
    for name,color,count in zip(names,colors,(2,4,8,16,32)):
        data=series(name)
        time=column(data,"t_s")
        work=column(data,"work")
        ax.plot(np.r_[0,time],np.r_[0,work],color=color,lw=1.7,marker="o",ms=3,label=f"{count} steps")
        if time[-1]<.5:
            ax.plot(time[-1],work[-1],color=color,marker="x",ms=9,mew=2)
            ax.annotate("Last accepted",(time[-1],work[-1]),xytext=(-47,65),textcoords="offset points",
                        arrowprops=dict(arrowstyle="-",color=color),color=color,fontsize=9)
    ax.set(xlim=(0,.506),xlabel="Endpoint time (s)",ylabel="Cumulative friction work (J/m)")
    ax.axvline(.25,ls=":",color="#64798c",lw=1)
fig.legend(*axes[0,0].get_legend_handles_labels(),loc="upper left",bbox_to_anchor=(.08,.942),
           frameon=False,ncol=5)
ax=axes[1,0]
ax.set_title("C    55 MPa, 32 steps",loc="left",weight="bold",pad=8)
data=series("t55-32")
end=column(data,"t_s")
for x,k,c,legend in [(end-.5*column(data,"dt"),"max_stage_m_s",colors[3],"Midpoint"),
                      (end,"max_instant_m_s",colors[2],"Instantaneous endpoint")]:
    ax.plot(x,1000*column(data,k),color=c,marker="o",ms=3,lw=1.5,label=legend)
ax.legend(frameon=False,fontsize=9)
ax.set(xlabel="Physical time (s)",ylabel="Peak absolute speed (mm/s)",xlim=(0,.5))
ax=axes[1,1]
ax.set_title("D    55 MPa, 0.203125 s",loc="left",weight="bold",pad=8)
sample=read("labels_comparison.csv")
for key,c,legend in [("age",colors[4],"Accepted"),("offgrid_age",colors[2],"Direct label check")]:
    ax.plot(column(sample,"x_m"),column(sample,key),color=c,lw=1.5,marker=".",ms=4,label=legend)
ax.set(xlim=(.354,.493),xlabel="Along-fault position (m)",ylabel="Endpoint age (s)")
ax.legend(frameon=False,fontsize=9,loc="upper right")
fig.savefig(folder/"histories.png",dpi=160)
