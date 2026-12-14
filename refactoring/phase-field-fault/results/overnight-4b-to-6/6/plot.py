"""Compare normal profiles on the finest mesh and differences between schedules over all meshes."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

here = Path(__file__).resolve().parent
read = lambda name: np.genfromtxt(here/name,delimiter=",",names=True,dtype=None,encoding="utf-8")
traces = read("sections.csv")
cases = read("cases.csv")
fig, (zero,loaded,peak) = plt.subplots(1,3,figsize=(12.2,3.7),layout="constrained")
for ax,case,title in [(zero,"raw","Zero load"),(loaded,"super","Supercritical strip")]:
    rows = traces[(traces["h_m"] == .03125)&(traces["case"]==case)]
    for key,label,color,style in [("initial","Initial","#454d5d",":"),("full","One step","#0a7580","-"),
                                  ("two","Two halves","#b34c1b","--")]:
        ax.plot(rows["y_m"]-.5,rows[key],style,color=color,label=label,lw=1.8)
    ax.set(xlabel="Normal distance (m)",ylabel="Phase",title=title)
eq = traces[(traces["h_m"] == .03125)&(traces["case"]=="equilibrium")]
zero.plot(eq["y_m"]-.5,eq["full"],"-.",color="#806593",label="Equilibrated")
zero.set_xlim(.09,.42)
zero.set_ylim(.035,.256)
zero.legend(frameon=False,fontsize=8)
loaded.axvspan(-.125,.125,color="#dedfe3",alpha=.48,zorder=-1)
loaded.legend(frameon=False,fontsize=8)
for case,label,color in [("super-second","Supercritical","#0a7580"),("raw-second","Raw seed, zero load","#b34c1b"),
                         ("equilibrium-second","Equilibrated, zero load","#806593")]:
    r = cases[cases["case"]==case]
    peak.plot(1/r["h_m"],r["pair_max"],".-",label=label,color=color)
peak.set(xticks=[4,8,16,32],xlabel="Cells across 1 m",ylabel="Max. coefficient difference",title="One step vs two halves")
peak.legend(frameon=False,fontsize=8,loc="upper right")
for ax in (zero,loaded,peak):
    ax.spines[["top","right"]].set_visible(False)
    ax.grid(axis="y",alpha=.2)
fig.savefig(here/"phase.png",dpi=130)
