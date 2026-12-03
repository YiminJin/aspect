"""Plot accepted motion and the measured strip-36 obstacle balance."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("measurements",type=Path)
args = p.parse_args()
folder = args.measurements
a = np.genfromtxt(folder/"trajectory.csv",delimiter=",",names=True)
arr = np.genfromtxt(folder/"arrivals.csv",delimiter=",",names=True,dtype=None,encoding="utf-8")
a = np.atleast_1d(a)
fig, axs = plt.subplots(3,1,figsize=(9.6,8.4),layout="constrained")
fig.suptitle("Granite pulse under steady wall drive")
colors = ("#007a77","#964b30")
for level,color in zip((.001,.01),colors):
    sel = (arr["threshold_m_s"]==level) & (arr["status"]=="bracketed")
    axs[0].plot(arr["interpolated_s"][sel]*1000,arr["x_m"][sel],".-",color=color,
                label=f"First {1000*level:g} mm/s crossing")
    key = f"rightmost_{int(level*1000)}mm_s"
    active = a[key]>=0
    axs[0].plot(a["mid_s"][active]*1000,(a[key][active]+.5)*.03125,color=color,
                drawstyle="steps-post",lw=1)
axs[0].scatter(a["mid_s"]*1000,(a["fastest"]+.5)*.03125,s=2,color=".45",label="Fastest strip")
for y,label in ((1.0,"Taper"),(1.109375,"Strip 35")):
    axs[0].axhline(y,ls=":",lw=1,color=".35")
    axs[0].text(.015,y,label,transform=axs[0].get_yaxis_transform(),va="bottom",fontsize=8)
axs[0].set(xlabel="Rate midpoint (ms)",ylabel="Strip centre x (m)")
axs[0].legend(fontsize=8,loc="lower left")
for key, label, color in (("dx001_m","Connected φ = 0.01",colors[0]),("dx005_m","Connected φ = 0.05",colors[1])):
    axs[1].plot(1000*a["end_s"],1000*a[key],label=label,color=color,ls="--" if key=="dx005_m" else "-")
axs[1].set(xlabel="Accepted endpoint (ms)",ylabel="Tip displacement (mm)")
axs[1].legend(fontsize=8)
axs[2].plot(1000*a["mid_s"],a["drive_on_limiting_row_J_m"],label="Mechanical drive",color=colors[1])
axs[2].plot(1000*a["mid_s"],a["AT1_J_m"]+a["gradient_faces_J_m"],label="Fracture cost incl. faces",color=".22")
axs[2].plot(1000*a["mid_s"],a["min_row_residual_J_m"],label="Cost minus drive",color=colors[0])
axs[2].set(xlabel="Returned midpoint (ms)",ylabel="Strip 36 phase row (J/m)")
axs[2].legend(fontsize=8)
for ax in axs:
    ax.ticklabel_format(axis="x",useOffset=False)
    ax.grid(color=".9",lw=.6)
fig.savefig(folder/"pulse-and-tip.png",dpi=180)
