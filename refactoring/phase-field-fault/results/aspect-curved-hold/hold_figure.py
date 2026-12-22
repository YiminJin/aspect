"""Draw measured phase fronts and station histories on the two independently solved sides."""
from pathlib import Path
import argparse

import matplotlib
matplotlib.use("Agg")
from matplotlib import colors, ticker
import matplotlib.pyplot as plt
import numpy as np

from hold_fe import read, root
from measures import Origins, samples
from front import entrance, arclength, ell

ink = "#152D3D"
green = "#00766E"
purple = "#8A4B96"
clay = "#BB4B2B"
grey = "#677685"
fields = ("since575","fresh_slip","fresh_travel","V","fresh_friction","fresh_phase")


def profiles(location, label, blocks, end, ymax):
    """Nearest observed stage and nearest actual station, solely for the raster display."""
    origin = Origins(location,label)
    grid = origin.grid
    stations = np.linspace(0,ymax,420)
    output = {}
    clocks = np.linspace(8.,end,1050)
    for side,ids in grid.sides.items():
        keys = ids[abs(stations[:,None]-abs(grid.s[ids])*1000).argmin(axis=1)]
        output[side] = keys,np.empty((len(fields),len(stations),len(clocks)))
    def states():
        yield origin.end
        for b in blocks:
            yield from samples(location/b,grid)
    first = 0
    before = None
    for state in states():
        if before is not None:
            stop = np.searchsorted(clocks,.5e6*(before["time"]+state["time"]))
            if stop>first:
                obs = origin.values(before)
                for keys,array in output.values():
                    array[:,:,first:stop] = np.stack([obs[k][keys] for k in fields])[...,None]
                first = stop
        before = state
    obs = origin.values(before)
    for keys,array in output.values():
        array[:,:,first:] = np.stack([obs[k][keys] for k in fields])[...,None]
    return {side:a for side,(_,a) in output.items()}


def axes_style(ax,end,ymax):
    ax.set_xlim(8,end)
    ax.set_ylim(0,ymax)
    ax.tick_params(length=2.8,color="#8D99A5",pad=3,labelsize=8.5)
    ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=4,steps=[1,2,2.5,5,10]))
    ax.xaxis.set_major_locator(ticker.MaxNLocator(nbins=7))
    for spine in ax.spines.values():
        spine.set_color("#B1BAC0")


def line(ax,records,key,**options):
    time = np.array([float(r["time"]) for r in records])*1.e6
    dist = np.array([float(r[key]) for r in records])*1.e3
    return ax.plot(time,dist,**options)[0]


def plot(location, tables, output, label, blocks, controls, titles):
    base = tables/label
    both = read(base/"curve.csv.gz")
    stop = float(both[-1]["time"])*1.e6
    details = read(base/"reach.csv.gz")
    farthest = max(max(float(r["s100"]) for r in both),max(float(r["last_s"]) for r in details))
    ymax = max(150,25*np.ceil(1.05*farthest*1.e3/25))
    values = profiles(location,label,blocks,stop,ymax)
    passage = read(base/"passage.csv")
    later = read(base/"later_passage.csv")
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9.5,"axes.labelcolor":ink,
                         "text.color":ink,"xtick.color":ink,"ytick.color":ink,
                         "figure.facecolor":"white","axes.facecolor":"#F1F4F5"})
    fig = plt.figure(figsize=(13,16.4))
    grid = fig.add_gridspec(7,3,left=.103,right=.893,top=.869,bottom=.084,
                            width_ratios=(1,1,.032),height_ratios=(1.25,1,1,1,1,1,1),
                            wspace=.11,hspace=.265)
    fig.text(.037,.973,"STAGE 20C.10     /     DISPLACEMENT HOLD",fontsize=10,
             fontweight="bold",color=green)
    fig.text(.037,.940,titles[0],fontsize=20,fontweight="bold")
    fig.text(.037,.917,titles[1],fontsize=11,color=grey)
    fig.text(.295,.888,"Left bend     x < 0",ha="center",fontsize=12,fontweight="bold")
    fig.text(.678,.888,"Right bend     x > 0",ha="center",fontsize=12,fontweight="bold")
    scales = []
    for i,(name,factor,floor,caption) in enumerate((
            ("Historical travel",1.e6,.001,"µm"),
            ("Fresh signed slip",1.e6,.001,"µm"),
            ("Fresh travel",1.e6,.001,"µm"),
            ("Slip rate",1.,1.e-5,"m/s"),
            ("Fresh friction work",1.,.01,"J/m²"),
            ("Phase increase",1.,1.e-5,"1"))):
        low = min(np.min(a[i]) for a in values.values())*factor
        high = max(np.max(a[i]) for a in values.values())*factor
        upper = 10.**np.ceil(np.log10(max(high,10*floor)))
        signed = low < -floor
        if signed:
            scale = colors.SymLogNorm(floor,vmin=-upper,vmax=upper,base=10)
        else:
            scale = colors.LogNorm(floor,upper)
        cmap = plt.get_cmap("RdBu_r" if signed else ("magma" if i in (3,4) else "viridis")).copy()
        cmap.set_bad("#EEF2F4")
        cmap.set_under("#EEF2F4")
        scales.append((factor,scale,cmap,name,caption))
    for col,side in enumerate((-1,1)):
        ax = fig.add_subplot(grid[0,col])
        records = [r for r in both if int(r["side"])==side]
        lines = [line(ax,records,"s200",color=green,lw=2.,label="Connected 0.020"),
                 line(ax,records,"s100",color=green,lw=1.3,ls=":",label="Connected 0.010"),
                 line(ax,records,"r200",color=purple,lw=1.5,label="Transverse 0.020")]
        for other,title,color in controls:
            other_rows = [r for r in read(tables/other/"curve.csv.gz") if int(r["side"])==side]
            lines.append(line(ax,other_rows,"s200",label=title,color=color,ls="--",lw=1.25))
        endpoints = []
        for mark in (1.5,2.,2.25,2.5):
            height = float(arclength(mark*ell))*1.e3
            if height>=ymax:
                continue
            ax.axhline(height,lw=.65,ls="--",color=clay if mark==1.5 else grey,alpha=.7)
            hits = [r for r in passage if int(r["side"])==side and float(r["marker"])==mark
                    and r["event"]=="joint" and int(r["linear"]) and int(r["endpoints"]) and r["first"]]
            if hits:
                when = float(hits[0]["first"])*1.e6
                endpoints.append(f"{mark:g}ℓ   {when:.3f}")
                ax.scatter([when],[height],marker="o",s=34,c=clay,edgecolors="white",zorder=10)
                ax.annotate(f"{mark:g}ℓ",xy=(when,height),xytext=(-6,5),textcoords="offset points",
                            ha="right",fontsize=8,color=clay,fontweight="bold",
                            bbox=dict(facecolor="#F1F4F5",edgecolor="none",pad=.45))
        if endpoints:
            ax.text(.032,.16,"First passing endpoints (µs)",color=grey,fontsize=8,transform=ax.transAxes)
            ax.text(.032,.066,"     ".join(endpoints),fontweight="bold",color=ink,fontsize=8.3,
                    transform=ax.transAxes)
        overlap, = [r for r in later if int(r["side"])==side and int(r["endpoints"])]
        if overlap["first"]:
            first = 1.e6*float(overlap["first"])
            ax.text(.032,.25,f"First joint passage on a later birth   {first:.3f} µs",
                    color=green,fontsize=8.1,transform=ax.transAxes)
        if not col:
            ax.set_ylabel("Extent (mm)")
            fig.legend(handles=lines,loc="upper center",bbox_to_anchor=(.50,.914),frameon=False,
                       ncol=len(lines),fontsize=8.8,handlelength=2.4,columnspacing=1.4)
        ax.set_ylim(0,ymax)
        axes_style(ax,stop,ymax)
        ax.tick_params(labelbottom=True,labelleft=not col)
        curves = [r for r in details if int(r["side"])==side]
        for i,(factor,scale,cmap,name,unit) in enumerate(scales):
            ax = fig.add_subplot(grid[i+1,col])
            field = values[side][i]*factor
            # The samples at 8 µs and the last endpoint are pixel centres.
            half_dt = .5*(stop-8)/(field.shape[1]-1)
            half_ds = .5*ymax/(field.shape[0]-1)
            image = ax.imshow(field,extent=(8-half_dt,stop+half_dt,-half_ds,ymax+half_ds),
                              origin="lower",aspect="auto",
                              interpolation="nearest",cmap=cmap,norm=scale)
            axes_style(ax,stop,ymax)
            ax.axhline(entrance*1.e3,color=clay,lw=1.,ls="--")
            ax.axhline(float(records[0]["seed"])*1.e3,color="#9DAAB0",lw=.75,ls=":")
            if i in (0,2):
                for level,style in ((1.e-8,"-"),(1.e-7,"--"),(1.e-6,":")):
                    reached = [r for r in curves if r["criterion"]==fields[i] and float(r["level"])==level]
                    line(ax,reached,"last_s",lw=1.,ls=style,color="white")
            if i==5:
                line(ax,records,"s200",lw=1.5,color="white")
            ax.tick_params(labelbottom=i==5,labelleft=not col)
            if i==5:
                ax.set_xlabel("Physical time (µs)",labelpad=5)
            if not col:
                ax.set_ylabel("Arclength (mm)")
                ax.set_title(f"{name}  ({unit})",loc="left",fontsize=9.5,fontweight="bold",pad=3)
            else:
                cax = fig.add_subplot(grid[i+1,2])
                cb = fig.colorbar(image,cax=cax)
                cb.outline.set_visible(False)
                cb.ax.tick_params(labelsize=8,length=2,pad=4)
                if isinstance(scale,colors.LogNorm):
                    cb.locator = ticker.LogLocator(base=10,numticks=6)
                    cb.update_ticks()
                else:
                    cb.set_ticks([-scale.vmax,-.01,0.,.01,scale.vmax])
    fig.text(.037,.045,"Dashed red = bend entrance (93.75 mm)     ·     Grey dots = seed support     ·     Red circles = first accepted joint passage at interpolated markers",
             color=ink,fontsize=9.2)
    fig.text(.037,.027,"White travel lines = outermost 10 nm (solid), 100 nm (dashes) and 1 µm (dots) samples. White phase line = connected 0.020 front.",
             color=ink,fontsize=9.2)
    fig.savefig(output,dpi=165)
    plt.close(fig)


def render(location,tables,output):
    from campaign import plan
    paths,_,_ = plan()
    titles = ("Sliding and connected damage after the walls stop",
              "36 × 24 FE, nested time grid   •   Hold starts at 8 µs   •   Historical travel starts at 5.75 µs or later birth   •   Fresh increments start at the stop or later birth")
    controls = [("mesh48","48 × 32 at 0.020",clay)]
    plot(location,tables,output,"fine",paths["fine"],controls,titles)


if __name__=="__main__":
    render(root,root/"measure",root/"hold.png")
