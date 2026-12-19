"""Equal physical scales for geometry, signed load comparisons and localization."""
from pathlib import Path
import sys
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from compact19c import read
from steering import here
from history19c import History
from evolve import key
from chart import ell, table
from sections19 import values

colors = {-2:"#235fac",0:"#374355",2:"#cc4526"}
specimens = {"3_f_0_split":"Flat sections","3_p_0":"Rising right guide"}
plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                     "font.family":"DejaVu Sans","axes.labelcolor":"#1b3344","figure.dpi":120})


def draw_contour(ax,h,dose):
    # Repeated abscissae at faces retain both DG limits, including jumps.
    o = h.o
    t = np.linspace(0,1,21)
    P = values(t)
    d = np.asarray(h.sample(40).d,float).reshape(o.shape)
    phi = (P.T@d@P).transpose(0,2,1,3).reshape(o.ny*len(t),-1)
    xi = (o.x.edges[:-1,None]+t*o.x.h).ravel()
    rho = (o.y.edges[:-1,None]+t*o.y.h).ravel()
    m = o.chart.at(xi[None,:],rho[:,None])
    ax.contour(m.x*1000,m.y*1000,phi,levels=[.020],colors=[colors[dose]],linewidths=1.7)
    for r in table(h.root/"data"/f"horizontal-{h.tag}.csv"):
        if r["us"]=="40" and float(r["height"])==.3 and float(r["level"])==.020:
            for col,y in (("upper",1),("lower",-1)):
                ax.scatter(int(r["side"])*float(r[col]),y*.30*ell*1000,color=colors[dose],
                           s=21,edgecolor="white",linewidth=.45,zorder=5)
    for r in table(h.root/"data"/f"apex-{h.tag}.csv"):
        if r["us"]=="40":
            ax.scatter(float(r["x_mm"]),float(r["y_mm"]),marker="D",facecolor="white",
                       s=22,edgecolor=colors[dose],linewidth=1.1,zorder=6)


def contours(root,dest):
    fig,axes = plt.subplots(1,2,figsize=(11.5,5.5),sharey=True)
    for ax,(name,title) in zip(axes,specimens.items()):
        for y in (-.3,.3):
            ax.axhline(y*ell*1000,color="#8b99a5",ls="--",lw=.95)
        for dose in (-2,0,2):
            h = History(root,name,dose)
            draw_contour(ax,h,dose)
        ax.set(aspect="equal",xlim=(-180,180),ylim=(-151,151),xlabel="Physical x (mm)")
        ax.set_title(title,loc="left",fontsize=12,weight="bold",pad=8)
        ax.grid(True,color="#ecf0f3",lw=.7)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Physical y (mm)")
    fig.legend(handles=[Line2D([],[],lw=2,color=color,label=f"{dose:+d} MPa" if dose else "Neutral")
                        for dose,color in colors.items()]+[Line2D([],[],ls="--",color="#8b99a5",
                        label="Flanks at ±18.75 mm"),Line2D([],[],ls="none",marker="D",ms=5,
                        mfc="white",mec="#374355",label="Extremes in x")],
               ncol=5,frameon=False,loc="lower center")
    fig.suptitle("Connected damage front at 40 µs   ·   d = 0.020",fontsize=15,weight="bold",y=.98)
    fig.subplots_adjust(left=.075,right=.985,wspace=.1,top=.86,bottom=.17)
    fig.savefig(dest/"contours.png",dpi=180)
    plt.close(fig)


def responses(data,dest):
    observations = read(data,"decisions")
    selection = [r for r in observations if r["reg"]=="40" and r["side"]=="1" and
                 r["valid"]=="1" and float(r["level"])==.02]
    fig,axes = plt.subplots(1,3,figsize=(11,4.35))
    for ax,field,title in zip(axes,("B","F","secant"),("Increment, 28–40 µs","Position at 40 µs",
                                                       "Secant at 40 µs")):
        ax.axhline(0,color="#8796a3",lw=.9)
        ax.axvline(0,color="#b8c2cc",lw=.8,ls=":")
        for name,color,marker in (("3_f_0_split","#19776a","o"),("3_p_0","#913d7e","s")):
            rows = [r for r in selection if r["field"]==field and r["bend"]==name.split("_")[1]
                    and float(r["x"])==(.3 if field!="secant" else 2.25)]
            values = {}
            for r in rows:
                for k,sign in (("plus",1),("neutral",0),("minus",-1)):
                    dose = int(r["dose"])*sign
                    if r["geometry"]==name:
                        values[dose] = float(r[k])
                    else:
                        ax.scatter(dose,float(r[k]),color=color,s=32,marker="_",zorder=3)
            x = sorted(values)
            ax.plot(x,[values[i] for i in x],color=color,lw=1.6,marker=marker,
                    markerfacecolor="white",markeredgewidth=1.5,label=specimens[name])
        ax.set_title(title,loc="left",fontsize=11,weight="bold",pad=8)
        ax.set_xlabel("Signed load (MPa)")
        ax.set_xticks(range(-2,3))
        ax.set_ylabel({"B":"B (mm)","F":"F (mm)","secant":"C(2.25 ℓ) − C(2 ℓ) (mm)"}[field])
    fig.legend(*axes[0].get_legend_handles_labels(),ncol=2,loc="lower center",frameon=False)
    fig.subplots_adjust(wspace=.38,left=.07,right=.985,top=.87,bottom=.26)
    fig.savefig(dest/"response.png",dpi=180)
    plt.close(fig)


def motion(data,dest):
    rows = read(data,"band")
    fig,axes = plt.subplots(1,2,figsize=(10,4.5),sharey=True)
    for ax,(name,title) in zip(axes,specimens.items()):
        for field,color,label in (("since28","#18283a","New damage"),
                                  ("cumulative","#ce551c","Cumulative motion"),
                                  ("step","#1d8076","Last increment")):
            for dose in (2,-2):
                samples = [r for r in rows if r["name"]==key(name,dose) and r["side"]=="1"
                           and r["measure"]=="equal" and r["domain"]=="section" and r["field"]==field]
                ax.plot([float(r["us"]) for r in samples],[float(r["y_mm"]) for r in samples],
                        lw=1.8,color=color,ls="-" if dose>0 else "--",
                        marker="o" if field=="since28" else ".",ms=6,mfc="white" if field=="since28" else color,
                        label=label if dose>0 else None)
        ax.axhline(0,color="#a4afb9",lw=.8)
        ax.set_xlabel("Physical time (µs)")
        ax.set_title(title,loc="left",weight="bold",fontsize=12)
        ax.set_xticks(range(32,45,2))
    axes[0].set_ylabel("Right section centroid y (mm)")
    fig.legend(*axes[0].get_legend_handles_labels(),ncol=3,frameon=False,loc="lower center")
    fig.subplots_adjust(wspace=.13,left=.09,right=.975,top=.89,bottom=.23)
    fig.savefig(dest/"motion.png",dpi=180)
    plt.close(fig)


if __name__=="__main__":
    contours(Path(sys.argv[1]),here)
    responses(here/"data",here)
    motion(here/"data",here)
