"""Plot the measured history error, brackets, sampled reactions and later balance."""
import sys
import matplotlib.pyplot as plt
import numpy as np
from verify import rows

blue,teal,red,yellow = "#235487","#078679","#b04436","#bf7d19"
plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                     "axes.titlesize":12,"axes.titleweight":"bold","legend.frameon":False})
fig,((a,b),(c,d)) = plt.subplots(2,2,figsize=(12.6,8.1),layout="constrained")
ramp = list(rows("ramp"))
for color,(x,y,label) in zip((red,yellow,blue),[("r1","r2","1 → 2"),("r2","r4","2 → 4"),
                                               ("r4","r8","4 → targeted 8")]):
    q = [r for r in ramp if r["run"]==x and r["other"]==y and r["common"] and r["stage"]]
    a.semilogy([r["time"]*1.e6 for r in q],[max(r["V"],1.e-15) for r in q],".-",lw=1.4,ms=4,
               label=label,color=color)
a.axhline(1.e-8,color="0.25",ls="--",lw=1.1,label="Rate limit")
a.set(xlim=(.35,5.8),ylim=(1.e-10,1.e-2),xlabel="Loading time (µs)",ylabel="Max |ΔV| on 64 keys (m/s)")
a.set_title("A    Incoming error at original knots",loc="left")
a.legend(ncol=2,loc="lower right",fontsize=9)

timing = {r["run"]:r for table in ("timing","deeper") for r in rows(table)}
names = ["pending_e64-4","deep_pending_e64-4","pending_a256","pending_v256",
         "r8_u64-4","deep_r8_u64-4","r8_a256","r8_v256"]
y = np.array([7.5,6.5,5.5,4.5,3,2,1,0])
for pos,name in zip(y,names):
    row = timing[name]
    color = teal if pos>3 else blue
    lo,hi = [row["overlap_"+k]*1.e12 for k in ("low","high")]
    b.plot([lo,hi],[pos,pos],"|-",ms=10,lw=2.8,color=color)
b.set_yticks(y,["Pending 64 / 4","64 / 8 replay","Fine","Shifted fine",
                "Free 64 / 4","64 / 8 replay","Fine","Shifted fine"])
b.set(xlim=(-.5,25),ylim=(-.7,8.2),xlabel="Possible overlap (ps)")
b.set_title("B    Each duration uses its own history",loc="left")

for group,color,marker,label in [("pending_e64-4",red,"o","64 / 4"),
                                 ("pending_a256",blue,".","Fine"),
                                 ("pending_v256",teal,".","Shifted fine")]:
    q = [r for r in rows("stages") if r["run"]==group and 5.742907e-6<r["time"]<5.74294e-6]
    x = [1.e12*(r["time"]-5.7429e-6) for r in q]
    c.plot(x,[r["r3689"]*1.e9 for r in q],marker,ms=5,color=color,label=label)
bound = next(r for r in rows("boxes") if r["run"]=="pending_a256")
c.axvspan(*[(bound["stop_"+k]-5.7429e-6)*1.e12 for k in ("start","end")],color="0.8",zorder=0)
c.set(xlim=(13,36),ylim=(-.16,2.45),xlabel="Time after 5.742900 µs (ps)",ylabel="Row 3689 reaction / mass (10⁻⁹)")
c.set_title("C    The last moving step straddles cessation",loc="left")
c.legend(loc="upper left")
x = next(r for r in rows("bridge") if r["run"]=="e32-7" and r["other"]=="other16" and r["row"]==3768)
vals = np.array([x["reaction"],x["hybrid"],x["complete"]])*1.e11
d.axhline(0,color="0.3",lw=.9)
d.bar(range(3),vals,color=(blue,red,teal),width=.58)
for i,v in enumerate(vals):
    d.text(i,v+.08*np.sign(v),f"{v:+.3f}",ha="center",va="bottom" if v>0 else "top")
d.set_xticks(range(3),["Original","Force swap","Fully coupled"])
d.set(ylim=(-.62,2.65),ylabel="Row 3768 reaction / mass (10⁻¹¹)")
d.set_title("D    Fixed fields at 5.742906026 µs",loc="left")
for ax in (a,b,c,d):
    ax.grid(color="#dce1e5",lw=.6,axis="x" if ax is b else "y")
    ax.set_axisbelow(True)
fig.savefig(sys.argv[1],dpi=160,bbox_inches="tight")
