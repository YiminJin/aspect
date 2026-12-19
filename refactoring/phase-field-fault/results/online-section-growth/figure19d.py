"""Recreate the timelines and passage on the actual physical clocks."""
import numpy as np
from sections19d import here
from chart import table
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def records(name):
    return table(here/"data"/(name+".csv"))


def plot():
    fig = plt.figure(figsize=(11.4,7.1),layout="constrained")
    grid = fig.add_gridspec(2,2,height_ratios=(.88,1))
    track,front,slip = fig.add_subplot(grid[0,:]),fig.add_subplot(grid[1,0]),fig.add_subplot(grid[1,1])
    ink,grey,blue,orange,green = "#173650","#627582","#235ba2","#ba4a14","#007766"
    fig.suptitle("Section formation precedes passage of the damage front",fontsize=17,color=ink)
    for ax in (track,front,slip):
        ax.spines[["top","right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(color="#dce4e8",linewidth=.7)
        ax.set_xlabel("Time (µs)")
    groups = [(220,"2.531 ℓ",0),(213,"2.254 ℓ",1),(192,"1.503 ℓ",2)]
    track.set_yticks([v for _,_,v in groups],[s for _,s,_ in groups])
    track.set_xlim(0,41)
    track.set_ylim(-.86,2.65)
    track.set_title("A    Rising right    ·    material labels outside the prepared disk",loc="left",color=ink)
    for j,key,y in groups:
        r, = [a for a in records("formation") if a["tag"]=="rise" and a["label"]==str(j)
              and a["stage"]=="first_mid"]
        begin,birth,first = [float(r[k]) for k in ("neighbor","birth","us")]
        track.plot([begin,birth],[y,y],color=grey,lw=2,ls="--")
        track.plot([birth,40],[y,y],color=green,lw=2)
        track.plot([begin],[y],"o",markerfacecolor="white",color=grey,clip_on=False)
        track.plot([birth],[y],"|",color=ink,ms=16,mew=2)
        track.plot([first],[y],"D",color=green,ms=5)
        track.text(birth+.55,y+.13,f"{birth:.3f} / {first:.3f} µs",fontsize=9,color=ink)
        if j==213:
            for t,c in ((35.875,blue),(37.,orange)):
                track.plot(t,y,"o",color=c)
        if j==220:
            track.text(39.9,y+.14,"Passage beyond 40 µs",ha="right",color=grey,fontsize=9)
    track.axvline(28,color=grey,ls=":",lw=1.1)
    track.text(28.3,2.34,"Load fork",color=grey,fontsize=9)
    track.legend(handles=[Line2D([],[],ls="--",color=grey,marker="o",mfc="white",label="Provisional neighbor"),
                          Line2D([],[],color=green,marker="D",label="Clock start / first positive midpoint capacity"),
                          Line2D([],[],ls="",color=ink,marker="o",label="Joint passage at 2.25 ℓ")],
                 fontsize=9,ncol=3,loc="lower left",frameon=False)
    for ax,field,threshold,caption,unit in (
          (front,"s020",2.25,"B    Connected 0.020 trace","Outward foot distance / ℓ"),
          (slip,"travel_um",1.,"C    Travel at the first outward station","Absolute station travel (µm)")):
        ax.set_title(caption,loc="left",color=ink)
        ax.set_ylabel(unit)
        ax.set_xlim(28,40.25)
        ax.axhline(threshold,color=grey,lw=1.1,ls="--")
        for tag,side,color,name in (("neutral",1,blue,"Neutral, both tips"),("plus",1,orange,"+2 MPa, right"),
                                    ("plus",-1,green,"+2 MPa, left")):
            rows = [r for r in records("front") if r["tag"]==tag and int(r["side"])==side]
            t = np.array([float(r["us"]) for r in rows])
            y = np.array([float(r[field]) for r in rows])
            k = next(i for i,r in enumerate(rows) if float(r["s020"])>=2.25 and
                     float(r["travel_um"])>=1 and float(r["slip_um"])>=.01)
            ax.plot(t,y,color=color,label=name,lw=1.8,ls="--" if side<0 else "-")
            ax.plot(t[k],y[k],"o",color=color,ms=5)
    front.legend(frameon=False,fontsize=9,loc="upper left")
    fig.savefig(here/"passage.png",dpi=170)


def profiles():
    """Show the sensitivity to observation direction and damage baseline."""
    fig,axes = plt.subplots(1,2,figsize=(11.4,4.5),layout="constrained",sharey=True)
    fig.suptitle("Right tip at 40 µs    ·    height change from 2 to 2.25 ℓ",fontsize=16,color="#173650")
    cases = ("3_f_0_split@+2","3_f_0_split@-2","3_p_0@+2","3_p_0@-2")
    levels = records("profile_changes")
    labels = ["Flat   +2 MPa","Flat   −2 MPa","Rising   +2 MPa","Rising   −2 MPa"]
    order = [("center","0.020 midpoint","#163d66"),("prepared","d − prepared","#8a5694"),
             ("since28","d − 28 µs","#ba4a14"),("cumulative","Variation since 28 µs","#007766"),
             ("step","Last step","#6e7721")]
    for ax,trace,title in zip(axes,("both","native"),("Cartesian vertical cuts","First outward material normals")):
        ax.axvline(0,color="#93a4af",lw=1)
        ax.spines[["top","right","left"]].set_visible(False)
        ax.set_title(title,loc="left",color="#173650")
        ax.set_yticks(range(4),labels)
        ax.set_xlim(-4.5,5.5)
        ax.set_ylim(3.65,-.60)
        ax.set_xlabel("Outer height − inner height (mm)")
        ax.tick_params(axis="y",length=0)
        for j,case in enumerate(cases):
            if j%2:
                ax.axhspan(j-.5,j+.5,facecolor="#eff4f6",zorder=-1)
            a = [r for r in levels if r["name"]==case and r["side"]=="1" and r["trace"]==trace]
            base, = [r for r in a if float(r["fraction"])==0]
            for i,(field,name,color) in enumerate(order):
                x,y = float(base[field]),j+.15*(i-2)
                ax.hlines(y,0,x,color=color,lw=1.5)
                ax.plot(x,y,"o",ms=5.5,color=color,label=name if j==0 else None)
    fig.legend(*axes[0].get_legend_handles_labels(),ncol=5,loc="outside lower center",frameon=False)
    fig.savefig(here/"profiles.png",dpi=170)


if __name__=="__main__":
    plot()
    profiles()
