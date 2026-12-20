"""Plot the section support and the outgoing test from the archived reductions."""
import matplotlib.pyplot as plt
import numpy as np
from verify import rows, here
from stage_20c2_checks import graph

ink, muted, rule = "#162d42", "#435b6a", "#c8d3da"
blue, orange = "#096e9b", "#b54c12"
plt.rcParams.update({"font.size":10, "text.color":ink, "axes.labelcolor":ink,
                     "axes.edgecolor":rule, "xtick.color":muted, "ytick.color":muted,
                     "font.family":"DejaVu Sans"})
fig = plt.figure(figsize=(12.2,6.3),facecolor="white")
fig.text(.066,.935,"The first outgoing interval changes which sections acquire history",
         size=17,weight="bold")
fig.text(.066,.88,"Prescribed rising guide  •  36 × 24 cells  •  Q6 on bends  •  Same accepted low and 196 permitted sections",
         color=muted,size=11)
geom = fig.add_axes([.068,.205,.39,.57])
margin = fig.add_axes([.559,.205,.413,.57])
geom.set_title("A    Right tip at the edge of column 22",loc="left",pad=14,weight="bold")
margin.set_title("B    Independent midpoint equilibria",loc="left",pad=14,weight="bold")
geom.axvspan(0,160,color="#eef2f4")
geom.axvline(0,color=muted,lw=1.2)
geom.axhline(0,color=muted,lw=1.2)
geom.set(xlim=(-225,145),ylim=(-62.5/3,62.5/3),xlabel="Distance from the right face  (µm)",
         ylabel="Height  (mm)",yticks=[-20,-10,0,10,20])
geom.set_xticks([-200,-100,0,100])
for r in rows("birth"):
    if r["run"]!="rising" or r["key"]<1297:
        continue
    foot = r["foot"]
    height,slope,_ = graph(foot,.08)
    y = np.array([-1/3,height+(foot-5/3)/slope,1/3]).clip(-1/3,1/3)
    x = (foot-slope*(y-height)-5/3)*62500
    color = blue if r["formed"] else orange
    geom.plot(x[:2],62.5*y[:2],lw=.95,color=color,alpha=.24)
    geom.plot(x[1:],62.5*y[1:],lw=1.5,color=color)
    if r["key"] in (1303,1314,1315):
        geom.scatter(0,y[1]*62.5,color=color,s=26,zorder=5,edgecolor="white",lw=.5)
        geom.text(9,y[1]*62.5,f'{int(r["key"])}',va="center",color=color,size=9,weight="bold")
box = dict(facecolor="white",edgecolor="none",alpha=.93,pad=2)
geom.text(-216,8.0,"Row 4086\n98 hits",ha="left",bbox=box,weight="bold",size=11)
geom.text(-216,-13.4,"Row 3768\n86 hits",ha="left",bbox=box,weight="bold",size=11)
geom.text(70,7,"Column 23",ha="center",color=muted,bbox=box,size=9)
geom.text(.0,-.252,"Both cells",transform=geom.transAxes,color=blue,weight="bold")
geom.text(.29,-.252,"12 upper only",transform=geom.transAxes,color=orange,weight="bold")
geom.text(.0,-.313,"Outermost 19 rays shown. Six overlap at this scale.",transform=geom.transAxes,color=muted,size=9)

isolated = [r for r in rows("isolate") if r["stage"]==0]
margin.set(xlim=(0,16),ylim=(-.036,.65),xticks=np.arange(0,17,2),
           xlabel="Duration of first outgoing pair  (ns)",ylabel=r"Normalized phase reaction  ($\times 10^{-6}$)")
margin.set_axisbelow(True)
margin.grid(axis="y",color="#e4ebee")
margin.axvspan(10,11,color="#e8e5da")
for row,color,marker in ((4086,orange,"s"),(3768,blue,"o")):
    select = [r for r in isolated if r["row"]==row]
    margin.plot([r["ns"] for r in select],[r["margin"]*1.e6 for r in select],
                marker=marker,lw=1.6,color=color,markersize=5)
margin.text(.8,.554,"3768 held",color=blue,weight="bold")
margin.text(11.3,.53,"4086 held",color=orange,weight="bold")
margin.text(1,.12,"4086 moves first",color=orange,weight="bold")
margin.text(1,.074,"196 new sections",color=muted)
margin.annotate("3768 moves first\n172 new sections",xy=(13.7,.002),xytext=(15.6,.27),ha="right",
                arrowprops=dict(arrowstyle="->",color=blue),color=blue,bbox=box)
margin.text(.0,-.252,"The switch lies between 10 and 11 ns.",transform=margin.transAxes,weight="bold")
margin.text(.0,-.313,"Counts include both tips. Lines connect sampled durations.",transform=margin.transAxes,color=muted,size=9)
fig.savefig(here/"entry.png",dpi=145)
