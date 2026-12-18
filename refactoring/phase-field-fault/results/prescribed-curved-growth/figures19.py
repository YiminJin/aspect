"""Rebuild from compact results and selected native states. Physical units on each axis."""
from pathlib import Path
import sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from chart import guide, loading, ell, table
from decisions19 import select
from propagate import case
from sections19 import values
from windows19 import cartesian_profile

colors = dict(f="#51595f",p="#bb421e",m="#006aa2")
labels = dict(f="Flat",p="Positive bend",m="Negative bend")
plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,"font.size":10,
                     "figure.facecolor":"white","axes.titlelocation":"left",
                     "axes.titleweight":"bold","legend.frameon":False})


def export(fig,dest,name):
    fig.savefig(dest/(name+".png"),dpi=180,bbox_inches="tight")
    plt.close(fig)


def states(root,stamp):
    for sign in ("f","p","m"):
        name = "3_"+sign+"_0"
        o = case(name).plane()
        folder = root/"work"/name
        step = next(int(r["step"]) for r in table(folder/"samples.csv") if r["tag"]==stamp)
        s = loading.read(folder/f"step{step:04d}.npz")[1]
        yield sign,o,s


def field(o,d,n=24):
    # Draw the actual cell polynomials, joining nearly coincident face samples
    # for display only. All reported crossings use the separate face values.
    a = np.linspace(0,1,n+1)
    P = values(a)
    xi = (o.x.edges[:-1,None]+a*o.x.h).ravel()
    rho = (o.y.edges[:-1,None]+a*o.y.h).ravel()
    m = o.chart.at(xi[None,:],rho[:,None])
    phi = (P.T@d.reshape(o.shape).astype(float)@P).transpose(0,2,1,3).reshape(len(rho),len(xi))
    return m.x*1000,np.broadcast_to(m.y,m.x.shape)*1000,phi


def overlay(root,dest):
    fig,(overview,zoom,cut) = plt.subplots(1,3,figsize=(14.5,4.2),width_ratios=(1.35,1,1),
                                           layout="constrained")
    s = np.linspace(-375,375,1501)
    for sign,o,state in states(root,"t44"):
        c = colors[sign]
        x,y,d = field(o,state.d)
        g = guide(s*.001,o.chart.alpha)[0]*1.e3
        for ax in (overview,zoom):
            ax.contour(x,y,d,[.020],colors=[c],linewidths=1.55)
            ax.plot(s,g,"--",lw=1,color=c,alpha=.85)
        overview.contour(x,y,d,[.002],colors=[c],linestyles=":",linewidths=1.)
        point = 2.5*ell
        for y,i,j,a,b in cartesian_profile(o,point,96):
            d = np.sum(a*(state.d.reshape(o.shape)[i,j]@b),axis=0)
            cut.plot(y*1.e3,d,c=c,lw=1.65)
        cut.axvline(1.e3*guide(point,o.chart.alpha)[0],ls="--",lw=1.1,c=c)
    overview.set(xlim=(-375,375),ylim=(-250,250),aspect="equal",xlabel="x (mm)",ylabel="y (mm)")
    for spine in overview.spines.values():
        spine.set_visible(True)
    overview.set_title("A   Full specimen at 44 µs")
    zoom.set(xlim=(110,177),ylim=(-50,50),xlabel="x (mm)",ylabel="y (mm)")
    zoom.set_title("B   Right tip, enlarged")
    zoom.axvline(2.5*ell*1.e3,color=".3",lw=.8,alpha=.6)
    cut.set(xlim=(-16,16),ylim=(.028,.037),xlabel="y (mm)",ylabel="Phase d")
    cut.set_title("C   Vertical cut at x = 156.25 mm")
    cut.ticklabel_format(useOffset=False)
    overview.legend(handles=[Line2D([0],[0],color=c,label=labels[s]) for s,c in colors.items()],
                    loc="upper center",ncol=3,fontsize=9)
    fig.supxlabel("Solid contours show d = .020. Dots show d = .002. Dashes mark prescribed guides.",
                  fontsize=10)
    export(fig,dest,"contours")


def histories(root,dest):
    fig,(a,b,c) = plt.subplots(1,3,figsize=(14,4),layout="constrained")
    selection = ["3_f_0","3_p_0","3_m_0"]
    for name in selection:
        folder = root/"work"/name
        o = case(name).plane()
        t = [r for r in select(folder,"front") if r["side"]==1]
        sign = name.split("_")[1]
        color = colors[sign]
        us = np.array([r["us"] for r in t])
        slip = []
        j = np.flatnonzero(o.x.x>=2.5*ell)[0]
        for path in [folder/"start.npz",*sorted(folder.glob("step*.npz"))]:
            with np.load(path) as raw:
                slip.append(raw["eslip"][j]*1.e6)
        for ax,val in ((a,[r["s020"] for r in t]),(b,slip)):
            ax.plot(us,val,color=color,label=labels[sign],lw=1.8,
                    linestyle="--" if sign=="m" else "-")
        a.plot(us,[r["s002"] for r in t],":",c=color,lw=1.2)
        for r in select(folder,"passages"):
            if r["side"]==1 and r["x"]==2.5:
                tests = ("formed","signed","trace002","travel","joint")
                if r["test"] in tests:
                    level = tests.index(r["test"])+("fpm".index(sign)-1)*.2
                    lo,hi = r["lower"],r["upper"]
                    c.plot([lo,hi],[level,level],lw=2,color=color,marker="|",ms=7)
    a.set(xlim=(0,44),ylim=(.8,3.25),xlabel="Time (µs)",ylabel="Connected ξ / ℓ")
    a.set_title("A   Right trace, .020 and dotted .002")
    a.axhline(2.5,c=".6",lw=.8)
    a.legend(loc="upper left")
    b.set(xlim=(18,44),ylim=(1.e-3,6),yscale="log",xlabel="Time (µs)",ylabel="Signed slip (µm)")
    b.axhline(.01,c=".6",lw=.8)
    b.axhline(1.,c=".6",lw=.8)
    b.set_title("B   Station at ξ = 2.531 ℓ")
    c.set(xlabel="Endpoint bracket (µs)",yticks=range(5),
          yticklabels=("Birth","10 nm",".002","Travel $D_c$","Joint"))
    c.set_title("C   Events at 2.50 ℓ")
    c.invert_yaxis()
    for ax in (a,b,c):
        ax.grid(alpha=.18)
    export(fig,dest,"histories")


def controls(dest):
    fig,(a,b,c) = plt.subplots(1,3,figsize=(15,4.6),layout="constrained",width_ratios=(1.4,1.18,1))
    items = [r for r in select(dest,"centroid") if r["side"]==1 and r["tag"]=="t40"
             and r["order"]==12 and not r["name"].endswith("_ref")]
    items += [r for r in select(dest,"centroid") if r["side"]==1 and r["tag"]=="t40"
              and r["order"]==12 and r["name"].endswith("_ref") and r["name"][0:3]!="3_f"]
    def code(r):
        grid,_,beta,*option = r["name"].split("_")
        extra = " "+" ".join(option) if option and option!=["ref"] else ""
        return grid+"   β = "+beta+extra
    names = sorted(set(map(code,items)))
    for r in items:
        i = names.index(code(r))
        s = r["name"].split("_")[1]
        a.scatter(r["mm"],i,c=colors[s],s=38)
    a.set(yticks=range(len(names)),yticklabels=names,xlabel="Height of added-phase centroid (mm)")
    a.set_title("A   Cartesian window at 40 µs")
    a.invert_yaxis()
    a.legend(handles=[Line2D([0],[0],color=v,ls="",marker="o",label=labels[k])
                      for k,v in colors.items()],bbox_to_anchor=(.5,-.13),loc="upper center",ncol=3)
    for r in select(dest,"profiles"):
        if r["tag"]!="t40" or r["order"]!=96 or r["side"]!=1:
            continue
        n = r["name"]
        x = r["x"]
        s = n.split("_")[1]
        if "_f_" not in n:
            b.scatter(x,r["center_mm"],facecolors="none",edgecolors=colors[s],s=22,alpha=.6)
        elif not n.endswith("_ref"):
            b.scatter(x,r["center_mm"],marker="x",c=colors[s],s=20)
    for sign,alpha in zip(("p","m"),(.08,-.08)):
        x = np.linspace(1.75,2.5)
        b.plot(x,1000*guide(x*ell,alpha)[0],ls="--",c=colors[sign],lw=1.3)
    b.set(xlabel="Fixed Cartesian x / ℓ",ylabel="Height (mm)",xlim=(1.71,2.54))
    b.set_title("B   .020 midpoints and dashed guides")
    tests = select(dest,"observation")
    for i,s in enumerate("fpm"):
        rows = [r for r in tests if r["name"].split("_")[1]==s]
        x = np.array([int(r["name"].split("_")[2]) for r in rows])
        c.bar(x+.23*(i-1),[1000*r["even_mm_12"] for r in rows],width=.22,color=colors[s])
    c.axhline(0,c=".4",lw=.7)
    c.set(xticks=(-1,0,1),xlabel="Mesh parameter β",ylabel="False centroid height (µm)")
    c.set_title("C   Even scalar on grid 3")
    for ax in (a,b,c):
        ax.grid(alpha=.18)
    export(fig,dest,"steering")


if __name__=="__main__":
    root = Path(sys.argv[1])
    dest = root/"data"
    overlay(root,dest)
    histories(root,dest)
    controls(dest)
