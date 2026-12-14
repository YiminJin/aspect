"""Figures from the retained observations only."""
import csv
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator

folder = Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent


def rows(name):
    with (folder/(name+".csv")).open() as stream:
        return list(csv.DictReader(stream))


def values(group,key):
    return np.array([float(r[key]) for r in group])


ink,l,r,gray = "#173247","#00776c","#be4d1e","#72639c"
plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,
    "text.color":ink,"axes.labelcolor":ink,"axes.edgecolor":"#95a5af",
    "xtick.color":ink,"ytick.color":ink,"axes.titleweight":"bold",
    "axes.titlepad":10,"axes.titlesize":12,"font.size":10,
    "lines.linewidth":1.9,"lines.markersize":5,"legend.frameon":False})
fig,grid = plt.subplots(2,3,figsize=(13.6,7.55))
fig.subplots_adjust(left=.078,bottom=.095,right=.984,top=.84,hspace=.51,wspace=.32)
fig.text(.035,.936,"Which differences disappear as the fault narrows?",fontsize=17,weight="bold")
fig.text(.035,.89,"Smooth density   /   I = 1 m   /   p = 1 m⁻¹ in the harmonic tests   /   narrower bands to the right")
first,gap,shape = grid[0]
floor,storage,power = grid[1]
exact = [v for v in rows("continuum") if v["profile"]=="smooth" and float(v["rho"])==1]
changes = rows("uncertainty")
fine = [v for v in rows("pairs") if v["test"]=="mesh" and
        any(v["n"]==t["n"] and v["s"]==t["s"] for t in changes)]
s = values(fine,"s")
uncertainty = values(changes,"estimate").reshape(-1,2).sum(axis=1)
for ax in [first,gap,shape,floor]:
    ax.set_xscale("log")
    ax.set_xlim(.67,.0007)
    ax.set_xlabel(r"Scaled width  $s=p\ell$")
for ax in grid.ravel():
    ax.grid(axis="y",color="#e1e9ee")
    ax.set_axisbelow(True)
for key,color,marker in [("L",l,"o"),("R",r,"^")]:
    first.plot(s,values(exact,"first_"+key),color=color,label=key)
    first.plot(s,(2-values(fine,"C_"+key))/s,marker,mfc="white",color=color)
first.axhline(200/231,ls=":",color=ink,label="Limit  0.8658")
first.set(title="Shared first correction",ylabel=r"$(2-C)/s$")
first.legend(loc="lower right")
J = float(exact[0]["J"])
gap.plot(s,values(exact,"gap_scaled"),color=l,label="Kernel")
gap.errorbar(s,values(fine,"gap")/s**2,yerr=uncertainty/s**2,fmt="o",capsize=3,color=l,mfc="white",label="Mixed FE")
gap.axhline(J,color=ink,ls=":",label="J  0.06769")
gap.set(title="Resistance gap",ylabel=r"$(C_R-C_L)/s^2$",ylim=(.022,.073))
gap.legend(loc="lower right")
shape.plot(s,values(exact,"rms_scaled"),color=l,label="Kernel")
shape.plot(s,values(fine,"rms")/s,"o",color=l,mfc="white",label="Mixed FE")
shape.axhline(J**.5,color=ink,ls=":",label=r"$\sqrt{J}$  0.2602")
shape.set(title="Local deformation error",ylabel=r"$\|w_L-1\|_\mu/s$",ylim=(.14,.275))
shape.legend(loc="lower right")
raw = [t for t in rows("roundoff") if t["corrections"]=="0"]
floor.plot(s,values(exact,"gap"),"o-",color=ink,label="Continuum gap")
floor.plot(s,uncertainty,"s-",color=r,label="FE uncertainty")
floor.plot(s,abs(values(raw,"work_defect")).reshape(-1,2).max(axis=1),"x--",color=gray,label="Raw work error, n=512")
floor.set(yscale="log",title="Resolution and roundoff",ylabel="Dimensionless magnitude")
floor.set_ylim(1.e-15,.02)
floor.legend(fontsize=8,loc="lower right")
for family,color,label in [("fixed",l,"Fixed gradient"),("concentrated",r,"Concentrated")]:
    tests = [v for v in rows("onset") if v["family"]==family and v["band_cells"]=="1024"]
    moving = [v for v in rows("powers") if v["family"]==family and float(v["u"])==0
              and v["order"]=="24" and v["sign"]=="1"]
    ell = values(tests,"ell")
    storage.loglog(ell,values(tests,"excess"),"o-",color=color,label=label)
    power.loglog(ell,values(moving,"extra"),"o-",color=color,label=label)
for ax in (storage,power):
    ax.set_xlim(.31,.012)
    ax.set_xlabel(r"Half-width  $\ell$ (m)")
    ax.set_xticks(ell,["¼","⅛","1/16","1/32","1/64"])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.legend(loc="upper right",bbox_to_anchor=(1,.86),fontsize=9)
storage.set(title="Excess midpoint storage",ylabel="Energy (J m⁻²)",ylim=(2.e-5,.05))
power.set(title="Redistribution at u = 0",ylabel="Virtual power (W m⁻²)",ylim=(.0025,.114))
fig.savefig(folder/"limit.png",dpi=160)

fig,axes = plt.subplots(1,2,figsize=(10.8,3.6),layout="constrained")
series = [t for t in rows("advance") if t["n"]=="128" and t["family"]=="concentrated"]
for steps,color in [(1,gray),(4,r),(16,l)]:
    chosen = [t for t in series if int(t["steps"])==steps]
    axes[0].plot(np.r_[0,values(chosen,"end")],np.r_[0,values(chosen,"wall_phase")],
                 "o-",color=color,label=str(steps)+" step"+("s" if steps>1 else ""))
axes[0].set(title="Upper wall phase",xlabel="Time (s)",ylabel="Endpoint phase")
axes[0].legend()
times = values(chosen,"end")
axes[1].plot(np.r_[0,times],np.r_[1100,values(chosen,"end_force_error")],"o-",color=r,label="Endpoint")
axes[1].plot(times-.5/32,values(chosen,"mid_force_error"),"s",color=l,label="Midpoint")
axes[1].set(title="Equilibrium test with the Q2 bubble",xlabel="Time (s)",ylabel="Residual (Pa)",ylim=(-1350,1900))
axes[1].legend(ncol=2,loc="upper center")
fig.savefig(folder/"clock.png",dpi=150)
