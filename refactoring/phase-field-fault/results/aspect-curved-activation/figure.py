"""Plot the signed native trace, independent time sensitivity and a frozen-field witness."""
import matplotlib.pyplot as plt
import numpy as np
from reduction import rows,trace,here

blue,red,teal,ink = "#225e90","#ae3f25","#047967","#17314a"
plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                     "axes.edgecolor":"#aec0ce","text.color":ink,"axes.labelcolor":ink,
                     "xtick.color":ink,"ytick.color":ink,"axes.titleweight":"bold"})
fig = plt.figure(figsize=(11.4,6.4),layout="constrained")
grid = fig.add_gridspec(2,2,height_ratios=[1,1.14])
a = fig.add_subplot(grid[0,:])
b = fig.add_subplot(grid[1,0])
c = fig.add_subplot(grid[1,1])
for ax in (a,b,c):
    ax.grid(axis="y",color="#dfe6ec",lw=.7)
    ax.set_axisbelow(True)
keys,series = trace("as-e16")
f = series[:,4,keys==1304].ravel()/1.e3
x = np.arange(1,33)*7.8125/32
a.axvspan(x[21],x[-1],color="#eff4f8")
a.plot(x[1::2],f[1::2],"o-",color=blue,label="Endpoint",lw=1.6,ms=5)
a.plot(x[::2],f[::2],"D",color=red,ms=4,label="Midpoint")
a.annotate("Capacity freezes",xy=(x[21],-107.83),xytext=(3.9,-85),
           arrowprops=dict(arrowstyle="->",color=ink))
a.set(title="A    ASPECT  ·  Key 1304 on 16 equal steps",xlabel="Time since the accepted low (ns)",
      ylabel="Signed force (kPa)",ylim=(-135,135),xlim=(0,8))
a.legend(frameon=False,ncol=2,loc="upper left")
n = np.array([1,2,4,8,16,32,64])
diff = {(r["run"],r["other"]):r for r in rows("differences")}
for key,marker,color,label in (("end_f","o",blue,"Final value"),("peaks_f","s",teal,"Interval peak")):
    values = [diff[f"e{i}",f"s{i}"][key] for i in n]
    b.plot(np.arange(7),values,marker+"-",color=color,label=label,ms=4)
b.axhline(822,color=red,ls="--")
b.text(.1,1100,"822 Pa budget",color=red)
b.set(yscale="log",ylim=(430,2.e7),xticks=np.arange(7),xticklabels=n,
      xlabel="Uniform subdivisions before shifting",ylabel="Largest per-key difference (Pa)",
      title="B    Independent FE  ·  Half-step shift")
b.legend(frameon=False,loc="upper right")
values = [r for r in rows("sensitivity") if r["time"]==5.7421875e-6 and r["row"]==3768 and
          r["run"]=="u16" and r["group"]=="all"]
results = {r["other"]:r["after"]*1.e9 for r in values}
margin = values[0]["margin"]*1.e9
c.axhline(0,color=ink,lw=.8)
for i,(value,color) in enumerate(((results["u8"],red),(margin,blue),(results["u32"],teal))):
    c.bar(i,value,color=color,width=.48)
    c.plot(i,value,"o",color=color,ms=4)
    c.text(i,value+(6 if value>0 else -13),f"{value:+.2f}",ha="center",color=color)
c.set(xticks=range(3),xticklabels=["8","16 (own)","32"],ylim=(-23,150),
      xlabel="Free schedule supplying the endpoint forces",ylabel="Normalized reaction × 10⁹",
      title="C    Row 3768  ·  Fixed fields at 5.7421875 µs")
fig.savefig(here/"activation.png",dpi=160)
