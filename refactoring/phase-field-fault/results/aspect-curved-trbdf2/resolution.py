"""Resolve the two detected changes from both incoming histories at identical clocks."""
import numpy as np
from stages import ActivationPlane
from experiment import Run, runs
from targets import targets
from clock_errors import history


def resolve(o,parent,n):
    coarse = history("e32-7")
    fixed = history("e32-4")
    changes = {r["case"]:r for r in coarse.brackets()}
    witness = changes["release"]["start"]
    last = changes["stop"]["last"]
    start = max(t for t in targets("e32-7") if t<witness)
    before = changes["stop"]["start"]
    end = next(r["end"] for r in fixed.brackets() if r["case"]=="stop")
    # Include the last held and last moving observations as endpoints.
    grid = []
    for low,high,count in [(start,witness,n),(witness,changes["release"]["end"],n),
                           (changes["release"]["end"],before,8),(before,last,n),(last,end,n)]:
        grid.extend(np.linspace(low,high,count+1)[1:])
    index = list(targets(parent)).index(start)+1
    label = "same" if parent=="e32-7" else "other"
    run = Run(o,label+str(n),runs/parent/f"step{index:03}.npz",formed=True)
    run.integrate(grid)


if __name__=="__main__":
    domain = ActivationPlane()
    for count in (4,16):
        for origin in ("e32-7","corner"):
            resolve(domain,origin,count)
