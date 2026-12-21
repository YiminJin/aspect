"""One figure for the measured reach. Draw each occupied strip with its own physical ds."""
from pathlib import Path
import sys

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import matplotlib.patheffects as effects
import numpy as np

from common import data, first_time, Dc, read, wide
from reach20 import Guide, levels
from verify20 import trace

ink = "#142b3f"
muted = "#445e70"
teal,orange,purple = "#007c79","#bd4518","#8064a4"
mpl.rcParams.update({"font.size":11,"text.color":ink,"axes.labelcolor":ink,
                     "axes.spines.top":False,"axes.spines.right":False,
                     "axes.edgecolor":"#8a989d","xtick.color":muted,"ytick.color":muted})


def observations(directory):
    blocks = sorted(directory.iterdir())
    last = trace(blocks[-1])
    keys = last["keys"]
    with np.load(blocks[0]/"start.npz") as f:
        initial = f["etravel"][keys]
    times,rates,travel = [],[],[]
    for block in blocks:
        q = trace(block)
        j = np.searchsorted(keys,q["keys"])
        shape = (len(q["time"]),len(keys))
        v = np.full(shape,np.nan,wide)
        l = np.full(shape,np.nan,wide)
        live = q["C"]>0
        v[:,j] = np.where(live,q["V"],np.nan)
        l[:,j] = np.where(live,(q["travel"]-initial[j])/Dc,np.nan)
        times.append(q["time"])
        rates.append(v)
        travel.append(l)
    return np.concatenate(times)*1.e6,keys,np.vstack(rates),np.vstack(travel),last["birth"][-1]


def draw(base,output,dpi):
    g = Guide()
    t,keys,V,travel,birth = observations(base/"blocks/fine")
    s = 1000*g.s[keys]
    s_abs = abs(s)
    epochs = np.unique(birth[birth>0])
    x_edges = (np.r_[0.,np.cumsum(g.ds)]-.5*np.sum(g.ds))*1000
    i0,i1 = keys[0],keys[-1]
    assert np.array_equal(keys,np.arange(i0,i1+1))
    edges = x_edges[i0:i1+2]
    assert np.all((s>=edges[:-1])&(s<=edges[1:]))
    start = first_time*1.e6
    bound = np.ceil(np.max(s_abs)+10)
    edge = 1000*g.edge
    bend = g.zone[keys]=="bend"
    side = (s>0)&bend
    reached = np.flatnonzero(np.any(travel[:,side]>=.01,axis=1))
    assert len(reached)>0
    hi = reached[0]
    first = .5*(t[hi-1]+t[hi])
    latest = t[-1]
    ticks = [u for u in np.arange(start,latest,.5) if latest-u>.18]+[latest]

    fig = plt.figure(figsize=(13.4,10.3),facecolor="white")
    fig.text(.068,.95,"Sliding reaches the bend on both sides",size=22,weight="bold")
    fig.text(.068,.914,
             f"First bend stations reach 0.01 $D_c$ near {first:.3f} µs"
             f"     /     Same 82 MPa ramp over 8 µs     /     $D_c$ = 1 µm",
             size=12.2,color=muted)

    def heading(left,y,id,title):
        fig.text(left,y,id,size=12,weight="bold",color="white",va="center",
                 bbox=dict(boxstyle="round,pad=.24",fc=ink,ec="none"))
        fig.text(left+.027,y,title,size=13.2,weight="bold",va="center")

    def heatmap(left,id,title,array,scale,palette,values,labels):
        heading(left,.86,id,title)
        ax = fig.add_axes([left,.581,.405,.251])
        ax.set_facecolor("#e8edf1")
        times = np.r_[start,t]
        display = np.asarray(np.arcsinh(array/scale),float)
        color = mpl.colormaps[palette]
        bins = np.arcsinh(np.array(values)/scale)
        picture = ax.pcolormesh(edges,times,display,cmap=color,vmin=bins[0],vmax=bins[-1],
                                shading="flat",rasterized=True)
        for sign in (-1,1):
            for place,pattern in ((edge,(0,(4,3))),(93.75,"-")):
                line = ax.axvline(sign*place,color="white",ls=pattern,lw=1.05)
                line.set_path_effects([effects.Stroke(linewidth=2.25,foreground=ink,alpha=.6),
                                       effects.Normal()])
            for n,origin in enumerate(epochs,1):
                endpoint = sign*max(s_abs[(s*sign>0)&(birth==origin)])
                event = max(start,float(origin*1.e6))
                ax.scatter([endpoint],[event],s=32,color=orange,ec="white",lw=.9,zorder=5,clip_on=False)
                ax.annotate(str(n),(endpoint,event),xytext=(sign*6,0),textcoords="offset points",
                            size=9,weight="bold",color=orange,va="center",ha="center")
        ax.set(xlim=(-bound,bound),ylim=(start,latest),yticks=ticks,xticks=[-100,-50,0,50,100])
        ax.set_xlabel("Signed arclength from centre (mm)")
        ax.set_ylabel("Time (µs)")
        ax.tick_params(labelsize=10)
        axis = fig.add_axes([left,.502,.405,.014])
        bar = fig.colorbar(picture,cax=axis,orientation="horizontal")
        bar.set_ticks(bins,labels=labels)
        bar.outline.set_visible(False)
        bar.ax.tick_params(labelsize=9.5,length=3)

    if np.nanmin(V)>=0:
        heatmap(.068,"A","Signed slip rate  $V$  (m/s)",V,1.e-6,"cividis",
                [0,1.e-5,1.e-3,.1,5],["0","10⁻⁵","10⁻³","0.1","5"])
    else:
        heatmap(.068,"A","Signed slip rate  $V$  (m/s)",V,1.e-6,"RdBu_r",
                [-5,-.01,-1.e-4,0,1.e-4,.01,5],["−5","−0.01","−10⁻⁴","0","10⁻⁴","0.01","5"])
    heatmap(.56,"B","Absolute travel since 5.75 µs or later birth  /  $D_c$",
            travel,.002,"magma",[0,.01,.1,1,10],["0","0.01","0.1","1","10"])
    assert np.nanmax(abs(V))<=5 and np.nanmax(travel)<=10
    lines = [Line2D([],[],color=ink,ls="--",label="Seed edges at ±83.33 mm"),
             Line2D([],[],color=ink,label="Bend entrances at ±93.75 mm")]
    fig.legend(handles=lines,loc="center left",bbox_to_anchor=(.057,.439),ncol=2,
               frameon=False,fontsize=10.2,columnspacing=1.3)
    note = "Cohorts (µs)   "+"    ".join(f"{i}  {u*1.e6:.4f}" for i,u in enumerate(epochs,1))
    fig.text(.56,.439,note,fontsize=9.4,color=orange,weight="bold",va="center")

    heading(.068,.385,"C","Station travel near the bend, both sides")
    profile = fig.add_axes([.068,.133,.405,.22])
    profile.axvspan(93.75,bound,fc="#eaf3f2")
    profile.axvline(edge,ls="--",lw=1.2,color=ink)
    profile.axvline(93.75,lw=1.2,color=ink)
    for level in levels:
        profile.axhline(level,ls=":",lw=1,color=muted)
    # Zoom only this panel. Include every sample in the visible travel range,
    # plus enough arclength to see the next station below each travel level.
    limit = np.ceil(np.max(s_abs[np.nanmax(travel,axis=0)>=3.e-4]))+1
    selected = (s_abs>80)&(s_abs<=limit)
    times = np.unique([6.35,*[u for u in (6.90,7.40) if u<latest-.16],latest])
    handles = []
    for time,color in zip(times,[purple,"#2a70b2",teal,orange][:len(times)-1]+[orange]):
        index = np.argmin(abs(t-time))
        assert abs(t[index]-time)<1.e-10
        for sign in (1,-1):
            select = selected&(s*sign>0)&(travel[index]>0)
            profile.scatter(s_abs[select],travel[index,select],marker="o",s=18 if sign==1 else 36,
                            facecolor=color if sign==1 else "none",edgecolor=color,lw=.85,zorder=3)
        handles.append(Line2D([],[],color=color,marker="o",ls="none",label=f"{time:.2f} µs"))
    profile.set(yscale="log",ylim=(3.e-4,5),xlim=(80,limit),
                yticks=[.001,.01,.1,1],yticklabels=["0.001","0.01","0.1","1"])
    profile.set_xlabel("Absolute arclength (mm)")
    profile.set_ylabel("Travel / $D_c$")
    profile.legend(handles=handles,loc="lower left",fontsize=9.4,ncol=2,framealpha=.95,
                   columnspacing=.6,handletextpad=.1)
    profile.tick_params(labelsize=10)

    heading(.56,.385,"D","Length in the bend above each travel level")
    length = fig.add_axes([.56,.133,.405,.22])
    length.set_axisbelow(True)
    length.grid(axis="y",ls=":",color="#a3b1bc")
    extent = 0.
    for threshold,color in zip(levels,[teal,orange,purple]):
        for sign in (1,-1):
            select = (sign*s>0)&bend
            series = (travel[:,select]>=threshold)@(1000*g.ds[keys[select]])
            length.step(t,series,where="post",color=color,lw=2.5 if sign==1 else .9,
                        label=f"{threshold:g} $D_c$" if sign==1 else None)
            extent = max(extent,max(series))
    for name,marker in (("coarse","o"),("shifted","x")):
        for path in sorted((base/"blocks"/name).iterdir()):
            z = read(path/"levels.csv.gz")
            for row in z[-3:]:
                if float(row["level"])!=.01:
                    continue
                style = dict(facecolor="white",edgecolor=teal) if marker=="o" else dict(color=ink)
                length.scatter(float(row["time"])*1.e6,float(row["bend"])*1.e3,
                               s=25,marker=marker,lw=1.,**style,zorder=4)
    length.set(xlim=(start,latest+.014),ylim=(-.035*extent,1.24*extent),xticks=ticks)
    length.set_xlabel("Time (µs)")
    length.set_ylabel("Quadrature length per side (mm)")
    length.legend(fontsize=9.8,loc="upper left",ncol=3,columnspacing=1,frameon=False,handlelength=1.8)
    length.tick_params(labelsize=10)
    fig.text(.068,.059,"Filled and open circles show the + and − sides. Shading marks the bend.",
             fontsize=9.3,color=muted)
    fig.text(.56,.059,"At 0.01 $D_c$, circles show coarse steps and crosses show shifted history.",
             fontsize=9.3,color=muted)
    fig.text(.068,.021,"The three levels describe travel. A station’s weight measures length, while its position gives the sampled distance into the bend.",
             color=ink,fontsize=10.6,weight="bold")
    fig.savefig(output,dpi=dpi,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    draw(Path(sys.argv[1]) if len(sys.argv)>1 else data,
         Path(sys.argv[2]) if len(sys.argv)>2 else Path("reach.png"),
         int(sys.argv[3]) if len(sys.argv)>3 else 180)
