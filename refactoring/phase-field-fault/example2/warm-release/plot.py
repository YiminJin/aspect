"""Plot the installed timing comparison and the latest complete production strip frame."""
import csv
import importlib
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

case=importlib.import_module("continue")
dest=Path(__file__).resolve().parent
fig,(a,b)=plt.subplots(1,2,figsize=(10,4),layout="constrained")
for name in ("warm","four"):
    folder=case.CASES[name][0]
    measured=json.loads((folder/"verification.json").read_text())
    warm=measured["attempts"][1:]
    a.plot([row["step"] for row in warm],[row["wall_s"] for row in warm],
           "o-",label=f"{measured['ranks']} ranks")
a.axhline(3,color=".45",ls=":",lw=1)
a.set(xlabel="Accepted step after cold startup",ylabel="Whole-step wall time (s)")
a.ticklabel_format(useOffset=False,axis="x")
a.legend(frameon=False)
obs=list(csv.DictReader((case.PRODUCTION/"observations.csv").open()))
r=next(row for row in obs if row["step"]==sys.argv[1]) if len(sys.argv)>1 else obs[-1]
s=np.genfromtxt(case.PRODUCTION/f"output/granite-strips-{int(r['step']):04}.csv",delimiter=",",names=True)
formed=s["formed"].astype(bool)
b.plot(s['xi'][formed],s['V'][formed],".-",color="#1c6087")
b.set_yscale("log" if np.all(s["V"][formed]>0) else "symlog")
for v in (.01,.1):
    b.axhline(v,ls=":",lw=1,label=f"{v:g} m/s")
b.axvline(1.125,color=".4",ls="--",lw=1,label="Seed tip")
b.set(xlabel="Strip center (m)",ylabel="Signed midpoint rate (m/s)",title=f"Production step {r['step']}")
b.legend(frameon=False)
fig.savefig(dest/"release-comparison.png",dpi=160)
