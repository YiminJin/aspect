#!/usr/bin/env python3
"""Plot whole-band traction and common-time slip from the measured tables."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def rows(path):
    with path.open() as stream:
        return [{k: (v if k=="case" else float(v)) for k,v in row.items()} for row in csv.DictReader(stream)]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("measurements","granite","figure"):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    runs={r["case"]:r for r in rows(args.measurements)}
    granite=rows(args.granite)
    fig,axes=plt.subplots(2,2,figsize=(10.8,7.3),layout="constrained")
    a,b,c,d=axes.flat
    growing,mature="#a6451a","#225c85"
    order=[runs["p"+p] for p in ("20","60","90","95","98")]
    x=[r["peak"] for r in order]
    for key,label,marker,color in (("work_excess_Pa","Slip-work weighted","o",growing),
                                   ("chi_excess_Pa","Compliance weighted","s",mature),
                                   ("area_excess_Pa","Area mean on support","^","#64765c")):
        a.semilogy(x,[r[key] for r in order],marker=marker,color=color,label=label)
    a.set(xlabel="Peak phase",ylabel="Excess shear traction (Pa)",title="Straight compact band · midpoint at 10.94 ms")
    a.legend()
    for case,label,color in (("95","Peak phase 0.95",growing),("98","Peak phase 0.98",mature)):
        seq=[runs["p"+case]]+[runs[f"p{case}-y{n}"] for n in (32,64,128)]
        b.plot([r["ny"] for r in seq],[r["work_excess_Pa"] for r in seq],"o-",color=color,label=label)
    b.set(xlabel="Cells across the 1 m box height",ylabel="Slip-work weighted excess (Pa)",
          title="Spring resistance under normal refinement",xticks=(16,32,64,128))
    b.legend()
    section=[s for s in granite if s["step"]==2]
    positions=np.arange(len(section))
    c.bar(positions-.16,[s["work_excess_Pa"] for s in section],.32,color=growing,label="Spring excess, slip-work weighted")
    c.bar(positions+.16,[s["resistance_Pa"]-52500004.2031734 for s in section],.32,color=mature,label="Friction increase over prestress")
    c.set(yscale="log",xticks=positions,xticklabels=[f'{s["x_m"]:.3f}' for s in section],xlabel="Along-fault position (m)",
          ylabel="Stage shear (Pa)",title="Granite · midpoint at 11.25 µs")
    c.legend(fontsize=8)
    seq=sorted([runs[f"rock-24-{n}"] for n in (2,4,8,16)]+[runs[f"fine-{n}"] for n in (32,64)],key=lambda r:r["dt_s"])
    for key,label,color in (("mature_slip_m","Mature Newton",mature),("growing_slip_m","Growing midpoint",growing)):
        d.plot([r["dt_s"]*1e6 for r in seq],[(r[key]-1e-6*r["time_s"])*1e15 for r in seq],"o-",color=color,label=label)
    d.set(xlabel="Timestep (µs)",ylabel="Slip above steady sliding (fm)",title="Replayed granite transect · common endpoint 15 µs")
    d.legend()
    for ax in axes.flat:
        ax.grid(axis='y',alpha=.2)
        ax.spines[['top','right']].set_visible(False)
        ax.title.set_fontsize(11)
    fig.savefig(args.figure,dpi=180)
    plt.close(fig)


if __name__=="__main__":
    main()
