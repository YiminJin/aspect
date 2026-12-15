"""Render the two review figures from measured records."""
import csv
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

root=Path(sys.argv[1])
data=root/"measure"
ink,green,blue,red,gray="#162f43","#047562","#235db0","#b94828","#617688"
plt.rcParams.update({"font.size":10,"text.color":ink,"axes.labelcolor":ink,
                     "axes.titleweight":"bold","axes.titlelocation":"left",
                     "axes.spines.right":False,"axes.spines.top":False,
                     "axes.spines.left":False,"axes.edgecolor":"#b2bec4",
                     "ytick.color":ink,"xtick.color":ink,"ytick.major.size":0,
                     "legend.frameon":False,"legend.fontsize":9,"lines.linewidth":2})


def read(name,**criteria):
    with (data/(name+".csv")).open() as f:
        return [r for r in csv.DictReader(f) if all(r[k]==str(v) for k,v in criteria.items())]


def column(rows,key):
    return np.array([float(r[key]) for r in rows])


def canvas(title):
    fig,axes=plt.subplots(2,2,figsize=(11,7.6))
    fig.subplots_adjust(hspace=.55,wspace=.27,left=.09,right=.98,bottom=.09,top=.86)
    fig.suptitle(title,x=.06,y=.96,ha="left",fontsize=17,fontweight="bold")
    for ax in axes.ravel():
        ax.grid(axis="y",color="#e0e6ea")
        ax.set_axisbelow(True)
    return fig,axes.ravel()


fig,(a,b,c,d)=canvas("Stationary shear and material translation")
# The projected and native parents have the same strain before mechanics.
folder=root/"sims/compatible"
pair=[np.loadtxt(folder/name/"legs.txt",max_rows=32768) for name in ("projection","z")]
np.testing.assert_array_equal(pair[0][:,:3],pair[1][:,:3])
y=pair[0][:,1]
# Select the first horizontal abscissa by physical position.
mask=np.isclose(pair[0][:,0],pair[0][0,0],rtol=0.,atol=1.e-12)
order=np.flatnonzero(mask)[np.argsort(y[mask])]
gap=pair[0][:,11]-pair[1][:,11]
a.plot(1000*(y[order]-.25),gap[order],color=red,linewidth=1.1,marker=".",markersize=3)
a.set(xlabel="Distance from the middle (mm)",ylabel="Shear error (Pa)",xlim=(-7.,7.))
a.set_title("A    Stress projection changes the parent")
a.text(.04,.91,"Maximum %.3f Pa"%max(abs(gap)),transform=a.transAxes)
values=column(read("projection"),"both_local_m")
b.bar(range(3),values,color=[red,gray,green],width=.56)
b.set(yscale="log",ylim=(1.e-20,1.e-6),ylabel="Absolute local travel (m)",
      xticks=range(3),xticklabels=["Stress only","Native pair","Rebuild from Z"])
b.set_yticks([1.e-19,1.e-16,1.e-13,1.e-10,1.e-7])
b.axhline(1.e-12,ls="--",color=ink,linewidth=1)
b.text(1.95,2.e-12,"1 pm",ha="right")
for i,value in enumerate(values):
    b.text(i,value*1.7,f"{value:.2g}",ha="center",fontsize=9)
b.set_title("B    Two quiet elastic steps")
rows=read("endpoint",control="signed",cells=128)[1:]
t=column(rows,"step")*.25
c.axhline(0.,color=gray,linewidth=.7)
c.plot(t-.125,column(rows,"mid_m_s")*1.e6,"o-",color=blue,label="Integrated midpoint")
c.plot(t,column(rows,"end_m_s")*1.e6,"s--",color=green,label="Instantaneous endpoint")
c.set(xlabel="Time (s)",ylabel="Signed rate (µm/s)",ylim=(-125,163))
c.set_title("C    Signed hold, unload and reload")
c.legend(loc="upper center",ncol=2)
rows=read("motion",ranks=1)
t=np.arange(7)
d.plot(t,1.e9*np.r_[0,np.cumsum(column(rows,"net"))],color=green,label="Accepted path")
flux=[float(r["shear_in"] or 0.)-float(r["shear_out"] or 0.) for r in rows]
d.plot(t,1.e9*np.r_[0,np.cumsum(flux)],"o",color=blue,fillstyle="none",markersize=8,label="Inlet minus outlet")
d.set(xticks=t,xticklabels=["Start","In","Solve","Out","In","Solve","Out"],
      xlabel="Two 0.25 s steps",ylabel="Shear inventory change (nm)")
d.set_title("D    Rigid motion at 10 µm/s")
d.legend()
fig.savefig(data/"endpoint.png",dpi=165)
plt.close(fig)

fig,(a,b,c,d)=canvas("Signed reactions on the explicit trace")
for n,color in [(16,red),(32,gray),(128,green)]:
    rows=read("profile",n=n)
    x=column(rows,"s")
    if n==16:
        a.plot(x,column(rows,"reference")*1.e-6,color=ink,ls="--",label="Continuum",zorder=4,linewidth=1.3)
    a.plot(x,column(rows,"force")*1.e-6,color=color,label=f"N = {n}")
a.axhline(10.,color=ink,linewidth=.9)
a.set(xlim=(.355,.469),ylim=(-5.,32.),xlabel="Trace coordinate (m)",ylabel="Reaction (MPa)")
a.set_title("A    A 23° section, shifted grid")
a.legend(loc="upper left",ncol=2)
a.text(.36,11.,"Free decision changes here",fontsize=8)
ns=np.array([16,32,64,128])
for moving,symbol,color,desc in ((0,"o",blue,"Fixed front"),(1,"s",green,"Moving front")):
    maxima=[max(abs(column(read("crossings",n=n,moving=moving),"error_m"))) for n in ns]
    b.loglog(ns,1000*np.array(maxima),symbol+"-",color=color,label=desc)
b.set(xticks=ns,xticklabels=ns,xlabel="Cells per box side",ylabel="Maximum crossing error (mm)")
b.minorticks_off()
b.legend()
b.set_title("B    Worst of eight grid placements")
for n,color in [(32,red),(64,blue),(128,green)]:
    rows=read("sequence",n=n,ranks=1)
    c.semilogy(column(rows,"step")*.25,column(rows,"age_error_s"),"o-",color=color,label=f"N = {n}")
c.axvspan(.75,1.25,color="#d3e4e7",alpha=.6)
c.text(1.,.06,"Rest",ha="center",fontsize=9)
c.set(xlabel="Time in prescribed sequence (s)",ylabel="Maximum age error (s)")
c.legend(loc="lower right")
c.set_title("C    Persistent stations through reversal")
# Exact branch for V0=V1=0 at rounded-load accuracy. The true
# immobilized segment occupies [0,1] m. The consistent projection leaks.
x=np.linspace(0,3,1001)
table=np.loadtxt(root/"reaction/cancel-8-1/matrix.txt")
state=table[(table[:,0]==2)&(table[:,1]==1)&(table[:,2]==0)][0]
force=np.interp(x,np.arange(4),state[21:25])
velocity=np.interp(x,np.arange(4),state[17:21])
local=70.e6*.0137*np.arcsinh(velocity*np.exp(.75/.0137)/2.e-6)+4203173.4*velocity
d.axvspan(0,1,color="#d3e4e7",alpha=.6)
d.plot(x,force*1.e-6,color=red,label="Consistent projection")
d.plot(x,local*1.e-6,"--",color=ink,label="Local signed law")
d.text(.5,49.,"Immobile",ha="center",fontsize=9)
d.set(xlabel="Trace coordinate (m)",ylabel="Reaction (MPa)",ylim=(-25.,80.))
d.legend(loc="lower right")
d.set_title("D    Neighboring traction after convergence")
fig.savefig(data/"sections.png",dpi=165)
plt.close(fig)
