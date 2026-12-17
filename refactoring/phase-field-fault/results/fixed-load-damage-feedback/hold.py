"""Two constant-force histories from one independently accepted ramp endpoint."""
import argparse
from pathlib import Path
import resource
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"first-state-distance"))
from resolve import (D, Dc, TraceEquilibrium, beta, log, pair, peak,
                     size, step)
from observe import History, Location, compare, fastest, logarithms, sample
from damage_reference import write

modes = ("coupled","frozen")


def run(root,n,law,refine,parts):
    folder = root/f"h{refine}-{parts}"/f"{n}-{law}"
    incoming = root/f"r{refine}"/folder.name
    mid,p = pair(incoming,"event4-coupled")
    assert abs(size(p)-1)<5.e-6 and p.state.load==beta(D*p.q)
    assert min(p.state.b-mid.state.b)>=0
    solvers = {m:TraceEquilibrium(root/"input",n,law) for m in modes}
    s = solvers["coupled"]
    assert peak(s.integrate(s.local(p.state.x,p.state.b)[3]-s.A0)-p.state.slip)<1.e-15
    stream,writer = log(folder,s)
    solvers["frozen"].start_clock = s.start_clock
    parents = {m:p for m in modes}

    def extra(point):
        return peak(point.state.travel-p.state.travel)/Dc

    with stream:
        for i in range(1,parts+1):
            q = p.q+i/(64*parts)
            parents = {m:step(solvers[m],folder,writer,f"{m}{i}",m,left,q,True)
                       for m,left in parents.items()}
            assert np.array_equal(parents["frozen"].state.b,p.state.b)
            assert max(map(extra,parents.values()))<=2.00001
            if i==parts:
                print(i,q,[(extra(u),peak(u.rate)) for u in parents.values()],flush=True)
    print("RSS KiB",resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)


def observe(root,n,law,refine,parts):
    folder = root/f"h{refine}-{parts}"/f"{n}-{law}"
    origin = pair(root/f"r{refine}"/folder.name,"event4-coupled")[1]
    s = TraceEquilibrium(root/"input",n,law)
    k = fastest(abs(origin.rate))
    loc = Location(s)
    first = s.fields(origin.state.x,origin.state.b)
    path = {m:History(s,origin) for m in modes}
    curves,mechanism,logs = [],[],[]
    for i in range(parts+1):
        if i>0:
            path = {m:h.update(s,*pair(folder,f"{m}{i}")) for m,h in path.items()}
        for m,h in path.items():
            t = D*(h.p.q-origin.q)
            curves.append(dict(step=i,elapsed_s=t,mode=m,**sample(s,loc,k,origin,first,h)))
            logs.append(dict(step=i,elapsed_s=t,mode=m,**logarithms(s,origin,h.p,k)))
        mechanism.append(dict(step=i,elapsed_s=t,**compare(s,loc,k,origin,path)))
    assert len(curves)==2*(parts+1) and t==D/64
    for name,data in [("stations",curves),("log",logs),("mechanism",mechanism)]:
        write(folder/f"{name}.csv",data)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("n",type=int)
    cli.add_argument("law",choices=["weak","strength"])
    cli.add_argument("refine",type=int)
    cli.add_argument("parts",type=int)
    cli.add_argument("--observe-only",action="store_true")
    args = cli.parse_args()
    case = args.root,args.n,args.law,args.refine,args.parts
    if not args.observe_only:
        run(*case)
    observe(*case)
