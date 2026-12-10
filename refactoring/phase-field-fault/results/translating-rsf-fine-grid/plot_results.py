"""Plot measured pass endpoints and the independent fine-cell force substitutions."""
import csv
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parent
with (root/"arnoldi.csv").open() as f:
    passes = list(csv.DictReader(f))
with (root/"force-inputs.csv").open() as f:
    substitutions = list(csv.DictReader(f))[:4]
fig,(ax,force) = plt.subplots(1,2,figsize=(10,4.2),layout="constrained")
for case,label,marker in [("matched-baseline","ILU, 27 directions","o"),
                          ("matched-wide","ILU, up to 225 directions","s"),
                          ("inner-fine1","Inexact velocity solve, 27 directions","^")]:
    selected = [r for r in passes if r["case"]==case]
    its = np.cumsum([0]+[int(r["iterations"]) for r in selected])
    ax.semilogy(its,[1.]+[float(r["true"]) for r in selected],marker=marker,label=label)
ax.axhline(8e-13,color=".25",ls=":",label="Acceptance tolerance")
ax.set(xlabel="Cumulative outer iterations",ylabel="Recomputed relative residual",
       title="First correction, one rank")
ax.legend(fontsize=8)
x = np.arange(4)
for k,field in enumerate(["slip_error","maxwell_error","total_error"]):
    force.bar(x+(k-1)*.23,[float(row[field]) for row in substitutions],.23,
              label=["Slip","Maxwell","Sum"][k])
budget = .02*12.599678658042372
force.axhline(budget,color=".25",ls=":")
force.axhline(-budget,color=".25",ls=":",label="2% allowance")
force.axhline(0,color="black",lw=.6)
force.set(xticks=x,xticklabels=["Measured","Exact\nstress","Exact damage\nand strain","All exact"],
          ylabel="Signed force error (Pa m)",title="Rigid trial, 5 ms")
force.legend(fontsize=8,ncol=2)
fig.savefig(root/"fine-grid.png",dpi=160)
