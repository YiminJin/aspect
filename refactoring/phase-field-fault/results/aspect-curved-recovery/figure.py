"""Generate the single review figure. Inputs are reduced accepted histories and the local row trace."""
import argparse
import csv
import gzip
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

ink = "#163043"
muted = "#445c6a"
colors = ("#006ca3","#c45108")


def load(path, **criteria):
    with (gzip.open(path,"rt") if path.suffix==".gz" else path.open()) as f:
        return [r for r in csv.DictReader(f) if all(r[k]==v for k,v in criteria.items())]


def column(rows, key, scale=1.):
    return scale*np.asarray([float(r[key]) for r in rows])


def track(ax, folder, color, label):
    rows = load(folder/"formations.csv",side="1")
    times = column(rows,"time",1.e6)
    lengths = column(rows,"length",1000)
    ax.axhline(0,lw=.8,color=muted)
    ax.vlines(times,0,lengths,color=color,lw=2)
    ax.scatter(times,lengths,color=color,s=17,zorder=3)
    for r,t,h in zip(rows,times,lengths,strict=True):
        if float(r["cells"])>.5:
            crowded = len(times)>20
            offset,align = (-6,"right") if crowded and t>=33 else (5,"left")
            sep = "\n" if crowded else " · "
            ax.annotate(f'{t:.2f} µs\n{h:.2f} mm{sep}{float(r["cells"]):.2f} h',
                        (t,h),xytext=(offset,1),textcoords="offset points",
                        fontsize=9.1,ha=align,va="center",color=color,weight="bold")
    ax.set_ylim(-.65,24)
    ax.set_yticks([0,10,20])
    ax.text(-.054,.46,label,transform=ax.transAxes,ha="right",va="center",color=color,
            weight="bold",fontsize=11)
    return times


def history(folder, axes, color, style):
    front,rate,power,marker = axes
    rows = load(folder/"signals.csv.gz",side="1")
    other = load(folder/"signals.csv.gz",side="-1")
    times = column(rows,"time",1.e6)
    assert np.array_equal(times,column(other,"time",1.e6))
    # Draw each half of the curve, even if they overlie one another.
    for series in (other,rows):
        for field,pattern in (("s20","-"),("radius",":")):
            front.plot(times,column(series,field,1.e3),ls=pattern,**style)
    for r in load(folder/"passage.csv",side="1",linear="1",event="joint",endpoints="1"):
        if r["first"]:
            front.scatter(float(r["first"])*1.e6,float(r["s"])*1.e3,
                          s=46,facecolor="white",edgecolor=color,lw=1.8,zorder=4)
    rate.plot(times,column(rows,"peak"),**style)
    rate.plot(times,np.maximum(column(rows,"bend"),column(other,"bend")),ls="--",**style)
    endpoints = [r for r in rows if r["mean_power"]]
    t = column(endpoints,"time",1.e6)
    dt = column(endpoints,"dt",1.e6)
    power.stairs(column(endpoints,"mean_power",1.e-6),np.r_[8.,t],baseline=None,**style)
    assert np.allclose(t-dt,np.r_[8.,t[:-1]],rtol=0.,atol=1.e-12)
    for position,pattern in (("2.0","-"),("2.5","--")):
        samples = load(folder/"markers.csv.gz",side="1",linear="1",x_over_ell=position)
        marker.plot(column(samples,"time",1.e6),column(samples,"fresh_travel",1.e6),ls=pattern,**style)


def make(measure, focus, output):
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"text.color":ink,
                         "axes.labelcolor":ink,"xtick.color":muted,"ytick.color":muted,
                         "axes.edgecolor":"#90a2a8","axes.spines.top":False,
                         "axes.spines.right":False,"axes.spines.left":False,
                         "axes.axisbelow":True,"axes.labelsize":10.5,"lines.solid_capstyle":"round"})
    fig = plt.figure(figsize=(12.5,13.7),facecolor="white")
    layout = fig.add_gridspec(6,2,left=.12,right=.948,top=.877,bottom=.075,
                              hspace=.52,wspace=.28,height_ratios=[.58,.58,1.2,1.,1.,1.02])
    grant1,grant2,front,rate,power = [fig.add_subplot(layout[k,:]) for k in range(5)]
    marker,local = fig.add_subplot(layout[5,0]),fig.add_subplot(layout[5,1])
    fig.text(.06,.956,"Growth along the prescribed bends after the walls stop",size=19,weight="bold")
    fig.text(.06,.928,"Fixed displacement from 8 µs    ·    ℓ = 62.5 mm    ·    Nominal time targets",
             color=muted,size=11.2)
    fig.legend(handles=[Line2D([],[],color=c,lw=2.6,label=t) for c,t in zip(colors,
               ("36 × 24, h = 20.83 mm","48 × 32, h = 15.625 mm"))],
               loc="upper right",bbox_to_anchor=(.975,.95),frameon=False,ncol=2,
               handlelength=1.8,columnspacing=1.35,fontsize=10)
    titles = [(grant1,"A    Newly eligible length per side (mm)"),
              (front,"B    Connected 0.020 contour (mm)"),(rate,"C    Peak slip rate (m/s)"),
              (power,"D    Step-averaged friction plus radiation (MW/m)"),
              (marker,"E    Fresh travel at fixed positions (µm)"),(local,"F    Section 287 traction (MPa)")]
    for ax,title in titles:
        ax.set_title(title,loc="left",fontsize=11.8,pad=9,weight="bold")
    for ax in (grant1,grant2,front,rate,power,marker,local):
        ax.grid(axis="y",color="#dfe6e8",lw=.7)
        ax.tick_params(axis="y",length=0,pad=6)
        ax.tick_params(axis="x",length=3)
        if ax is local:
            continue
        ax.set_xlim(7.92,44.12)
        ax.set_xticks(np.arange(8,45,8 if ax is marker else 4))
        ax.tick_params(labelbottom=ax in (power,marker))
    for name,color,ax,label in zip(("coarse","mesh48"),colors,(grant1,grant2),("36 × 24","48 × 32")):
        events = track(ax,measure/name,color,label)
        for view in (front,rate,power,marker):
            for t in events:
                view.axvline(t,color=color,alpha=.22,lw=.8,zorder=0)
        style = dict(color=color,lw=2.45 if name=="coarse" else 1.55,alpha=.95)
        history(measure/name,(front,rate,power,marker),color,style)
    front.text(.006,.9,"Along guide  ━    Transverse radius  ···    ○  First joint passage",transform=front.transAxes,
               color=muted,fontsize=9.7)
    for r in load(measure/"coarse/passage.csv",side="1",linear="1",event="joint",endpoints="1"):
        level,tag = 1000*float(r["s"]),f'{float(r["marker"]):g}ℓ'
        front.axhline(level,color=muted,linestyle="--",lw=.65,alpha=.42,zorder=0)
        front.text(1.006,level,tag,transform=front.get_yaxis_transform(),va="center",size=9,color=muted)
    for view,description in ((rate,"Solid   whole specimen      Dashed   bends"),
                              (marker,"Solid   2ℓ      Dashed   2.5ℓ")):
        view.text(.07,.87,description,transform=view.transAxes,color=muted,size=9.4)
    for view in (rate,power,marker):
        view.set_ylim(bottom=0)
    power.set_xlabel("Physical time (µs)")
    marker.set_xlabel("Physical time (µs)")
    for name,color,point,label in (("even0","#494c64","o","5"),("even1","#00866b","s","10"),
                                    ("even2","#b53575","^","20")):
        rows = load(focus,name=name,key="287")
        local.plot(column(rows,"time",1.e6),column(rows,"f",1.e-6),marker=point,ms=3.7,
                   color=color,lw=1.2,label=label)
    local.set_xlim(40.,40.635)
    local.set_xticks([40,40.125,40.25,40.375,40.5,40.625],["40","40.125","40.25","40.375","40.5","40.625"])
    local.axvline(40.5,color=muted,lw=.85,ls="--",zorder=0)
    local.legend(title="Pairs",ncol=3,frameon=False,loc="upper left",fontsize=9,
                 columnspacing=.8,handlelength=1.4,borderaxespad=.12)
    local.set_xlabel("Physical time (µs)")
    fig.text(.065,.020,"Vertical lines in B–E mark all formation times. Circles in B use accepted endpoints. "
             "Panel F changes only the time partition on the 36 × 24 grid.",size=9.6,color=muted)
    fig.savefig(output,dpi=175)
    plt.close(fig)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    for field in ("measure","focus","output"):
        p.add_argument(field,type=Path)
    a = p.parse_args()
    make(a.measure,a.focus,a.output)
