"""Incompatible incoming history and the projection-only zero-velocity prediction."""
from pathlib import Path
import sys

import numpy as np
from endpoint import Slab, advance, loading, G, check, save
from history import inventory, retained, advance as reflect


def incompatible(slab, parent):
    # Two adjacent cells of equal measure. The deformation increment is in
    # the Q2 derivative space, has zero line integral and leaves t unchanged.
    s = slab.s
    change = np.zeros_like(parent["a"]).reshape(s.cells, -1)
    change[s.cells//2:s.cells//2+2] = np.array([.01,-.01])[:,None]
    e = change.ravel()
    altered = inventory(slab,parent["D"],parent["t"],parent["T"],parent["a"]+e)
    H = slab.evaluate(parent["D"],parent["U"])["H"]
    supported = e!=0
    excess = .5*G*(s.weights[supported]@(e[supported]**2/H[supported]))
    # The cross term vanishes by the two equal stress means.
    check(altered["wall"],parent["wall"])
    check(altered["storage"]-parent["storage"],excess,1.e-15)
    rows = []
    for method in ("midpoint","damped"):
        # Start the diagnostic at the incompatible equilibrium target itself.
        mid,test = retained(slab,altered,altered["wall"],"wall","hold")
        end,row = reflect(slab,altered,mid,test,.25,"hold",.5 if method=="midpoint" else .75)
        check(end["storage"]-parent["storage"],excess/(1 if method=="midpoint" else 9),1.e-15)
        rows.append(dict(control=method,excess=excess,remaining=end["storage"]-parent["storage"],
                         change=row["change"],local=row["local"],loss=row["discrepancy"]))
    return rows


def projection(slab,parent):
    s = slab.s
    H = slab.evaluate(parent["D"],parent["U"])["H"]
    Q = np.polynomial.legendre.legvander(slab.xi,2)
    proj = Q@np.diag([1.,3.,5.])@(Q.T*slab.w)
    def projected(t):
        return (t.reshape(-1,8)@proj.T).ravel()
    a,t = parent["a"],projected(parent["t"])
    rows = []
    for i in (1,2):
        # The production solver takes no Newton correction on this injected hold.
        delta = 2*(H*t/G-a)/(1+H)
        end = t-G*delta
        after = projected(end)
        rows.append(dict(cells=s.cells,step=i,stress=max(abs(t-parent["t"])),
                         local=s.weights@abs(delta),signed=s.weights@delta,
                         energy=s.weights@((after-end)*(after+end))/(2*G)))
        a,t = a+delta,after
    return rows


if __name__=="__main__":
    base,out = map(Path,sys.argv[1:3])
    rows = []
    for mesh in ("base-128","base-1024","fine-2048","base-4096"):
        slab = Slab(base,mesh,"Q2")
        end = list(loading(slab,6))[-1][1]
        parent,_ = advance(slab,end,end["wall"]/2,"wall")
        if slab.s.cells==2048:
            save(out,"incompatible",incompatible(slab,parent))
        rows.extend(projection(slab,parent))
    save(out,"projected",rows)
