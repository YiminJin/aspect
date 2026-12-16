"""Audit the inherited 3.75D SI states before continuing them."""
from pathlib import Path
import sys

from resolve import Continuation, branches, incoming
from rows import check
from mixed_path import D, Snapshot
from damage_reference import write


def parents(root):
    data = []
    for n in (8,16):
        for law in ("weak","strength"):
            s = Continuation(root/"input",n,law)
            for refine in (1,2,4):
                for mode in branches:
                    path = root/"baseline"/f"{n}-{law}"/"pre1"/f"n{refine*32}"/mode
                    start = Snapshot.read(path/f"{245760-2048//refine}e.npz")
                    mid = Snapshot.read(path/"245760m.npz")
                    end = incoming(root,n,law,refine,mode)
                    assert mid.q==(start.q+end.q)/2
                    dt = D*(end.q-start.q)
                    for p,lower,h,center in [(mid,start,dt/2,True),(end,mid,dt,False)]:
                        row = check(s,start,lower,p,h,mode,mid.rate,center)
                        data.append(dict(n=n,law=law,refine=refine,limit=s.tol,**row))
    write(root/"parents.csv",data)
    assert all(row["mode"]=="frozen" or row["direct"]<row["limit"] for row in data)


if __name__=="__main__":
    parents(Path(sys.argv[1]))
