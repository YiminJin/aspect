"""Figure of the strong-load spatial errors, with a replay from CSV alone."""
from pathlib import Path
import csv
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def extract(root):
    from audit import Trial, table
    import reference as r
    x = np.linspace(.125001,.874999,401)
    cut = Trial(root/"cut-p4")
    nodal = Trial(root/"nodal-p4")
    rate,force = r.physical(x)
    _,vc,fc,_ = cut.sample(x)
    _,vn,fn,_ = nodal.sample(x)
    table(root/"measure/curves.csv",
          [dict(x_m=s,truth_m_s=v,cut_m_s=cv,nodal_m_s=nv,truth_Pa=f,cut_Pa=cf,nodal_Pa=nf)
           for s,v,cv,nv,f,cf,nf in zip(x,rate,vc,vn,force,fc,fn)])


def plot(folder):
    def read(file):
        with (folder/file).open() as stream:
            return list(csv.DictReader(stream))
    rows = {row["case"]:row for row in read("accuracy.csv")}
    actions = read("damage.csv")
    curve = np.genfromtxt(folder/"curves.csv",names=True,delimiter=",")
    color = dict(truth="#142b49",cut="#007969",nodal="#c14c22")
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                         "axes.titlelocation":"left","axes.titleweight":"bold","axes.titlepad":10,
                         "axes.labelcolor":"#253246","axes.edgecolor":"#94a3b8"})
    fig,panels = plt.subplots(3,2,figsize=(11.8,10.4),layout="constrained")
    a,b,c,d,e,f = panels.flat
    for ax in panels.flat:
        ax.grid(axis="y",alpha=.22)
        ax.set_axisbelow(True)
    for key,label,style in [("nodal","Nodal","--"),("cut","Cut","-"),("truth","Continuum",":")]:
        for ax,unit in [(a,"m_s"),(b,"Pa")]:
            ax.plot(curve["x_m"],curve[f"{key}_{unit}"]*(1.e3 if ax==a else 1.e-6),
                    style,lw=2.3 if key=="truth" else 1.8,color=color[key],label=label)
    a.set(title="A   Slip rate on the 16-column mesh",xlabel="Position along x (m)",ylabel="Signed rate (mm/s)")
    a.legend(frameon=False,fontsize=9,loc="upper left")
    b.set(title="B   Reaction near the rising front",xlabel="Position along x (m)",
          ylabel="Reaction (MPa)",xlim=(.24,.48),ylim=(-9,60))
    for kind,label,y in [("support","Support",50),("damage","Damage zero",39)]:
        s = float(next(item for item in actions if item["front"]==kind and item["case"]=="cut-p4")["x_m"])
        b.axvline(s,color="#64748b",lw=.8)
        b.text(s-.002,y,label,ha="right",fontsize=9)
    b.axhline(10,color="#64748b",lw=.8,ls="--")
    n = [16,32,48,64]
    names = ["cut-p4","cut-n32","cut-n48","cut-n64"]
    c.semilogy(n,[float(rows[k]["traction_rms_Pa"])/1000 for k in names],"o-",color=color["cut"],label="Cut")
    valid = [k for k in ["nodal-p4","default-nodal","nodal-n48","nodal-n64"] if k in rows and rows[k]["accepted"]=="1"]
    c.semilogy([int(rows[k]["n"]) for k in valid],[float(rows[k]["traction_rms_Pa"])/1000 for k in valid],
               "s--",color=color["nodal"],label="Nodal")
    c.set(title="C   Bulk refinement at 256 stations",xlabel="Bulk columns",xticks=n,ylabel="RMS traction error (kPa)")
    c.legend(frameon=False)
    for shape,style in [("fixed","o-"),("shrinking","s--")]:
        for side,key in [("left","cut"),("straddle","nodal")]:
            selected = [next(row for row in actions if row["case"]==k and row["front"]=="damage"
                             and row["span"]==shape and row["side"]==side) for k in names]
            d.semilogy(n,[float(u["error_J_m"])/abs(float(u["reference_J_m"])) for u in selected],
                       style,color=color[key],label=side+", "+shape)
    d.axhline(1,color="#64748b",lw=1)
    d.set(title="D   Cut error near the damage zero",xlabel="Bulk columns",xticks=n,ylabel="Action error / physical margin")
    d.legend(frameon=False,fontsize=8,ncol=2,loc="lower left")
    orders = [4,6,8,12]
    for key,label,style in [("cut","Cut","o-"),("nodal","Nodal","s--")]:
        data = [rows[key+"-p4"]]+[rows[f"{key}-q{q}"] for q in orders[1:]]
        e.semilogy(orders,[abs(float(u["work_J_m"])-float(u["line_J_m"])) for u in data],
                   style,color=color[key],label=label)
    e.set(title="E   Work integration on 16 columns",xticks=orders,
          xlabel="Gauss points per column along x",ylabel="Absolute work difference (J/m)")
    e.legend(frameon=False)
    stations = [64,128,256,512,1024]
    for count,base,style,key in [(16,"cut","o-","truth"),(32,"refine","s--","cut")]:
        data = [rows["cut-n32" if count==32 and p==4 else f"{base}-p{p}"] for p in [1,2,4,8,16]]
        f.loglog(stations,[float(u["age_rms_s"])*1.e3 for u in data],style,color=color[key],label=f"{count} columns")
    f.set(title="F   Cut age resolution at fixed geometry",xlabel="Material stations",ylabel="RMS endpoint age error (ms)")
    f.set_xticks(stations,labels=stations)
    f.minorticks_off()
    f.legend(frameon=False)
    fig.suptitle("Frozen straight fault   /   110 MPa loading scale   /   0.25 s step",
                 x=.07,ha="left",fontsize=15,fontweight="bold")
    fig.savefig(folder/"comparison.png",dpi=155)
    plt.close(fig)


if __name__=="__main__":
    if len(sys.argv)>1:
        root = Path(sys.argv[1])
        extract(root)
        plot(root/"measure")
    else:
        plot(Path(__file__).resolve().parent)
