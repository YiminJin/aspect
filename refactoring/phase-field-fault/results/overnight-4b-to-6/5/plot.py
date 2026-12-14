"""Plot true stage times for rates and stress and endpoint times for ages."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

here = Path(__file__).resolve().parent
records = np.genfromtxt(here/"stations.csv", delimiter=",", names=True, dtype=None, encoding="utf-8")
fig, (rates, ages, pressure) = plt.subplots(1,3,figsize=(11.8,3.6), layout="constrained")
for label,name,station,color in [("Free, ID 12","free",12,"#006880"),("Creep, ID 11","mixed",11,"#a74816")]:
    row = records[(records["case"]==name)&(records["id"]==station)]
    t = row["time_s"]/1000
    midpoint = .5*(t+np.r_[0,t[:-1]])
    rates.plot(midpoint,1.e9*row["rate_m_s"],"o-",color=color,label=label)
    ages.plot(t,row["age_s"]-8000.-1000*t,"o-",color=color,label=label)
rates.set(xlabel="Stage time (ks)",ylabel="Slip rate (nm/s)",title="Balanced loading")
rates.legend(frameon=False)
ages.set(xlabel="Accepted time (ks)",ylabel="Age − (8000 s + time) (s)",title="Slip contribution to age")
row = records[(records["case"]=="mixed")&(records["step"]==4)]
for key,label,color in [("raw_Pa","Raw","#a74816"),("filtered_Pa","Filtered","#006880")]:
    pressure.plot(row["id"],row[key]-5.e7,".-",label=label,color=color)
pressure.axvspan(9.5,15.1,color="#d9dde2",alpha=.55,zorder=-1)
pressure.axhline(0,color="#4f5866",lw=.8)
pressure.set(xticks=[0,3,6,9,12,15],xlabel="Material ID along dip",ylabel="Compression − 50 MPa (Pa)",title="Mixed creep  •  step 4")
pressure.legend(frameon=False)
for ax in (rates,ages,pressure):
    ax.spines[["top","right"]].set_visible(False)
    ax.grid(axis="y",alpha=.2)
fig.savefig(here/"crop.png",dpi=135)
