"""Recreate the Stage 7 figure from the verification tables."""
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

folder = Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent


def table(name):
    return np.genfromtxt(folder/(name+".csv"),delimiter=",",names=True,dtype=None,encoding="utf8")


profiles,growth,history = map(table,("profiles","growth","time"))
ink,local,shape,control = "#1e3145","#00746c","#c1541d","#5d558e"
plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,"text.color":ink,
                     "axes.labelcolor":ink,"xtick.color":ink,"ytick.color":ink,
                     "axes.edgecolor":"#9caab4","axes.titleweight":"bold","axes.titlepad":11,
                     "axes.titlesize":12,"font.size":10,"lines.linewidth":2,"legend.frameon":False})
fig,panels = plt.subplots(2,3,figsize=(13.4,7.2))
fig.subplots_adjust(left=.076,bottom=.09,right=.986,top=.84,hspace=.54,wspace=.31)
fig.text(.032,.941,"First activation on a prescribed plane",weight="bold",size=18)
fig.text(.032,.905,"Frozen section under the 600 Pa ramp   /   128 cells   /   shading marks the initially intact upper plateau",size=11)
for ax in panels.ravel():
    ax.grid(axis="y",color="#e4e8eb")
    ax.set_axisbelow(True)
stress,rate,drive = panels[0]
phase,error,remainder = panels[1]
for ax in [stress,rate,drive,phase]:
    ax.axvspan(.25,.5,color="#e7eff6",zorder=-1)
    ax.set(xlim=(-.5,.5),xticks=np.arange(-.5,.6,.25),xlabel="Transverse coordinate z (m)")
for label,color,style in [("L",local,"-"),("R",shape,"--")]:
    p = profiles[(profiles["delta_Pa"]==600)&(profiles["law"]==label)]
    for ax,key,scale in [(stress,"t_Pa",1),(rate,"q_per_s",1000),(drive,"Y_Pa",1)]:
        ax.plot(p["z_m"],scale*p[key],style,color=color,label=label)
stress.set(title="Midpoint shear traction",ylabel="t (Pa)",ylim=(320,1080))
stress.legend(handles=stress.lines,loc="upper left",labels=["L   local","R   restricted"])
rate.set(title="Local shear rate",ylabel=r"q ($10^{-3}$ s$^{-1}$)")
zoom = rate.inset_axes([.652,.54,.326,.39])
for line in rate.lines:
    zoom.plot(*line.get_data(),color=line.get_color(),ls=line.get_linestyle(),lw=1.6)
zoom.set(xlim=(.13,.238),ylim=(0,.7),xticks=[.15,.2],yticks=[0,.3,.6])
zoom.tick_params(labelsize=8)
drive.set(title="Intact plateau separates the laws",ylabel="Y (Pa)",ylim=(0,6.5))
drive.axhline(3,ls=":",color=ink,lw=1.4)
drive.text(-.46,3.25,r"$K_f$ = 3 Pa")
drive.text(.285,5.92,"L   5.68",color=local,weight="bold")
drive.text(.25,1.15,"R   0.87",color=shape,weight="bold")
z = np.linspace(-.5,.5,501)
phase.set(title="Released section after 0.5 s",ylabel="Phase (dimensionless)",ylim=(-.012,.369))
phase.plot(z,np.maximum(1-4*abs(z),0)**2/16,color=ink,ls=":",label="Seed",lw=2.5,zorder=3)
fine = growth[growth["n"]==256]
phase.plot(fine["z_m"],fine["dp"],color=local,label="L, 256 cells")
coarse = growth[growth["n"]==8]
phase.plot(coarse["z_m"],coarse["dp"],"o",color=control,mfc="white",label="L, 8 cells")
phase.legend(loc="upper left",fontsize=9)
for ax,key,title,unit in [(error,"d_error","Uniform phase error at 0.5 s",r"$|d-d_{\rm exact}|$"),
                          (remainder,"remainder","Uniform compliance remainder",r"$|\sum R_c|$ (J m$^{-3}$)")]:
    ax.loglog(history["dt_s"],abs(history[key]),"o-",color=control,ms=5)
    ax.set(xlabel="Timestep (s)",ylabel=unit,title=title)
    ax.invert_xaxis()
fig.savefig(folder/"activation.png",dpi=160)
