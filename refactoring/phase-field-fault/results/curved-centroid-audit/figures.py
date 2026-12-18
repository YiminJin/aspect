"""Regenerate the review figures from native fields and certified comparisons."""
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

from archive import History, previous, table
from chart import ell,guide
from moments import frame,values
from slices import column,intervals
from windows19 import cartesian_profile,profile

ink,blue,rust,green = "#172c42","#2368a1","#b84723","#137468"
plt.rcParams.update({"font.size":10,"axes.labelcolor":ink,"text.color":ink,
                     "axes.titlecolor":ink,"axes.titleweight":"bold","axes.spines.top":False,
                     "axes.spines.right":False,"axes.edgecolor":"#9daab0","xtick.color":ink,
                     "ytick.color":ink,"axes.titlepad":11,"legend.frameon":False})


def slice_figure(root,output):
    h = History(root,"3_p_0")
    o = h.o
    d = np.asarray(h.sample("t40")[2].d,float).reshape(o.shape)
    xi = 2.25*ell
    Y,p,g,k = frame(o,xi)
    j = np.searchsorted(o.x.edges,xi)-1
    c = column(o,d,xi,j)
    (l,r), = intervals(o,xi,c)
    cart = profile(o,d,xi,256)
    fig,(map_ax,section,midpoint) = plt.subplots(1,3,figsize=(12,4.9),
        gridspec_kw={"width_ratios":[1.15,1.22,.88]},layout="constrained")
    fig.suptitle("Two cuts through the same material field    ·    40 µs",fontsize=14,weight="bold")
    map_ax.set_title("A   Right tip",loc="left")
    t = np.linspace(0.,1.,21)
    for j in range(o.nx):
        s = o.x.edges[j]+t*o.x.h
        if s[-1]<xi-.06 or s[0]>xi+.06:
            continue
        for i in range(o.ny):
            rho = o.y.edges[i]+t*o.y.h
            if min(abs(rho))>.08:
                continue
            m = o.chart.at(s[None,:],rho[:,None])
            field = values(t).T@d[i,j]@values(t)
            color = map_ax.pcolormesh(m.x*1000,m.y*1000,field,shading="gouraud",
                                      vmin=0,vmax=.08,cmap="Blues",rasterized=True)
            if field.min()<.02<field.max():
                map_ax.contour(m.x*1000,m.y*1000,field,levels=[.02],colors=[ink],linewidths=1.2)
    fig.colorbar(color,ax=map_ax,orientation="horizontal",label="Phase d",shrink=.9,aspect=35,pad=.06)
    y = np.array([-.067,.067])
    map_ax.plot([xi*1000]*2,y*1000,color=rust,lw=2)
    map_ax.plot((xi-p*(y-Y))*1000,y*1000,color=green,lw=2)
    s = np.linspace(xi-.05,xi+.05,150)
    map_ax.plot(s*1000,guide(s,.08)[0]*1000,"--",color="#de9c17",lw=2)
    map_ax.text(144,51,"d = .020",color=ink)
    map_ax.text(157,7,"guide",color="#895700")
    map_ax.set(xlim=(104,179),ylim=(-66,66),xlabel="x (mm)",ylabel="y (mm)",aspect="equal")
    section.set_title("B   Phase on each cut",loc="left")
    for i,(a,b) in enumerate(zip(o.y.edges,o.y.edges[1:])):
        m = o.chart.at(xi,a+t*(b-a))
        section.plot(c[i]@values(t),1000*m.y,color=green,lw=2.1,
                     label="Normal, ξ = 2.25 ℓ" if i==0 else None)
    for n,(ys,i,j,a,b) in enumerate(cartesian_profile(o,xi,100)):
        section.plot(np.sum(a*(d[i,j]@b),axis=0),ys*1000,color=rust,lw=1.7,
                     label="Vertical, x = 2.25 ℓ" if n==0 else None)
    section.axvline(.020,color=ink,linestyle=":",lw=1.1)
    section.axhline(1000*Y,color="#de9c17",linestyle="--",lw=1.2)
    section.legend(loc="upper right",fontsize=9)
    section.set(xlim=(0,.043),ylim=(-75,75),xlabel="Phase d",ylabel="y (mm)")
    midpoint.set_title("C   Interval midpoints",loc="left")
    for label,color,value in [("Guide","#a67100",Y*1000),("Normal",green,1000*(Y+(l+r)/(2*g))),
                              ("Vertical",rust,cart["center_mm"])]:
        midpoint.plot([0,.9],[value]*2,color=color,lw=2)
        midpoint.text(.05,value+.14,f"{label}   {value:+.2f} mm",color=color,weight="bold")
    midpoint.set(xticks=[],ylim=(-4.6,2.),xlim=(0,.92),ylabel="y (mm)")
    midpoint.spines["bottom"].set_visible(False)
    fig.savefig(output/"cuts.png",dpi=175)
    plt.close(fig)


def controls(root,output):
    fig,(a,b) = plt.subplots(1,2,figsize=(11,5),gridspec_kw={"width_ratios":[1.,1.22]},
                            layout="constrained")
    fig.suptitle("Separating the window effect from normal asymmetry    ·    40 µs",
                 fontsize=14,weight="bold")
    data = root/"data"
    def control(source):
        r, = [r for r in table(data/"controls.csv")
              if r["source"]==source and r["bend"]=="p" and r["side"]=="1"]
        return r
    def solved(name):
        return next(r for r in table(data/("parts-"+name+".csv"))
                    if r["tag"]=="t40" and r["side"]=="1")
    a.set_title("A   Rising guide, right tip on grid 3",loc="left")
    rows = [control("uniform"),control("3-0-6-82-64-6-4-0"),solved("3_p_0")]
    for j,(key,label,color) in enumerate([("equal_y","Complete y, equal",green),
                                            ("physical_y","Complete y, area",blue),
                                            ("y_mm","Window y, area",rust),
                                            ("normal","Complete z, equal",ink)]):
        y = np.arange(3)+(j-1.5)*.18
        x = [float(r[key]) for r in rows]
        a.barh(y,x,height=.15,color=color,label=label)
        a.scatter(x,y,s=12,color=color)
    a.set(yticks=np.arange(3),yticklabels=["Uniform\neven","Tapered\neven","Solved"],
          xlabel="Centroid (mm)",xlim=(-4.7,1.7))
    a.invert_yaxis()
    a.legend(fontsize=9,ncol=2,loc="upper center",bbox_to_anchor=(.5,-.16))
    b.set_title("B   Signed pairs and matched flat controls",loc="left")
    pairs = table(output/"pairs.csv")
    cases = ["3_p_0","3h_p_0","4_p_0","4s_p_0","3_p_0_q","3_p_1","3_p_-1","4_p_1","4_p_-1"]
    for j,(measure,label,color) in enumerate([("mass","Window y",rust),("normal","Normal z",ink)]):
        lookup = {r["plus"]:r for r in pairs if r["measure"]==measure
                  and r["tag"]=="t40" and r["side"]=="1"}
        y = np.arange(len(cases))+(j-.5)*.22
        v = [float(lookup[n]["oriented"]) for n in cases]
        f = [float(lookup[n]["yf"]) for n in cases]
        b.scatter(v,y,color=color,s=32,label=label+" pair")
        b.scatter(f,y,edgecolor=color,facecolor="white",marker="s",s=28,label=label+" flat")
    b.set(yticks=np.arange(len(cases)),yticklabels=["3","3 · half step","4","4 · shifted ξ",
        "3 · 10 × 6","3 · β +1","3 · β −1","4 · β +1","4 · β −1"],xlabel="Right-tip response (mm)")
    b.invert_yaxis()
    b.legend(fontsize=9,ncol=2,loc="upper center",bbox_to_anchor=(.5,-.16))
    for ax in (a,b):
        ax.axvline(0,color="#93a1ac",lw=.9,zorder=0)
        ax.grid(axis="x",alpha=.22)
        ax.set_axisbelow(True)
    fig.savefig(output/"controls.png",dpi=175)
    plt.close(fig)


if __name__=="__main__":
    root = Path(sys.argv[1])
    out = root/"review"
    out.mkdir(exist_ok=True)
    slice_figure(root,out)
    if "cuts" not in sys.argv:
        controls(root,out)
