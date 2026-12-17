"""Event-resolved SI continuation of the mixed, explicit-reaction strip."""
import argparse
import csv
from pathlib import Path
import resource
import sys
import time

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"first-finite-slip-damage"))
from mixed_path import Continuation, D, G, Snapshot, advance, beta, branches, peak
from driver_checks import surface_rows
from measure import frame, work

Dc = 1.e-6
start = 3.75


class TraceEquilibrium(Continuation):
    """Use the DG traces in the residual. Keep the assembled tangent."""

    def rows(self,x,b,load,old,a,h,prescribed):
        rm,rd,v,tangent = super().rows(x,b,load,old,a,h,prescribed)
        # The penalized stencil separately rounds the two sides of an
        # almost continuous trace. Form each jump before multiplication.
        rd += surface_rows(self,b)-(self.surface0+self.L@b)
        return rm,rd,v,tangent

    def equilibrium(self,parent,previous,load,h,mode,slip):
        frozen = mode=="frozen"
        self.iteration = 0
        self.refresh = False
        ratio = load/previous.load
        b = previous.b.copy()
        if not frozen:
            # A lower coefficient may remain at its bound even during the
            # ramp. Carry only a guess. Test every row including those zeros.
            if self.factor is not None and previous.b is self.last_phase:
                b += self.last_growth
            else:
                b *= max(1.,ratio)
        guess = previous.x*ratio,b
        x,b,v,_ = self.solve(parent,load,previous.b,self.a if mode!="locked" else 0.,
                             h,slip,frozen,guess)
        self.last_phase,self.last_growth = b,b-previous.b
        assert min(self.last_growth)>=0 and peak(b[~self.admissible])==0
        return x,b,v


def schedule(law,refine):
    """Binary fractions of D, with an exact endpoint at each slope change."""
    if law=="weak":
        blocks = [(3.84375,64),(3.875,128),(3.90625,256),(3.9375,512),(4.,1024)]
    else:
        blocks = [(3.9375,32),(4.,64)]
    blocks.extend([(4.25,64),(8.,128)])
    left = start
    for end,count in blocks:
        for i in range(1,round((end-left)*count*refine)+1):
            yield left+i/(count*refine)
        left = end


def incoming(root,n,law,refine,mode):
    folder = root/"baseline"/f"{n}-{law}"/"pre1"/f"n{32*refine}"/mode
    p = Snapshot.read(folder/"245760e.npz")
    assert p.q==start and p.state.load==beta(D*start)
    return p


def size(p):
    return peak(p.state.travel)/Dc


def locate(trial,left,right,target,measure=size):
    """Safeguarded secant trials. Never advance from an interior probe."""
    lo,hi = left,right
    width = 2.**-23
    for i in range(24):
        assert measure(lo)<target<=measure(hi)
        if hi.q-lo.q<=width:
            return lo,hi
        f = (target-measure(lo))/(measure(hi)-measure(lo))
        pad = width/4
        q = min(hi.q-pad,max(lo.q+pad,lo.q+f*(hi.q-lo.q)))
        p = trial(q)
        if measure(p)<target:
            lo = p
        else:
            hi = p
    raise ArithmeticError("Unresolved bracket")


def pair(folder,name):
    return [Snapshot.read(folder/f"{name}-{stage}.npz") for stage in ("m","e")]


def step(s,folder,writer,name,mode,left,q,hold=False):
    """Record actual midpoint and endpoint, including every private trial."""
    try:
        mid,end = advance(s,left,q,mode,hold)
        assert mid.state.load==(left.state.load if hold else beta(D*mid.q))
        assert end.state.load==(left.state.load if hold else beta(D*q))
        old,E0 = frame(s,left)
        final,E = frame(s,end)
        terms = work(s,old,frame(s,mid)[0],final,E0,E,D*(q-left.q))
    except Exception:
        s.factor = None
        raise
    for stage,point in zip("me",[mid,end]):
        point.save(folder/f"{name}-{stage}.npz")
    writer.writerow([name,mode,left.q,q,size(end),peak(end.rate),min(end.state.age),
                     terms["mid_limit"],terms["end_limit"],terms["identity"],terms["defect"],
                     s.max_z,s.max_bound,s.solves,s.factors,time.perf_counter()-s.start_clock])
    return end


def log(folder,s):
    folder.mkdir(parents=True)
    s.start_clock = time.perf_counter()
    stream = (folder/"steps.csv").open("w",buffering=1)
    writer = csv.writer(stream)
    writer.writerow("name mode left q U_Dc V age mid_Dc end_Dc identity defect max_z bound solves factors seconds".split())
    return stream,writer


def ramp(root,n,law,refine,modes,model=None):
    # Retain the original coarse solver on the two native replay clocks.
    # Audit those rows separately and use face jumps for all refinements.
    if model is None:
        model = Continuation if (n,refine)==(8,1) else TraceEquilibrium
    s = model(root/"input",n,law)
    folder = root/f"r{refine}"/f"{n}-{law}"
    stream,writer = log(folder,s)
    events = []
    with stream:
        for mode in modes:
            s.factor = None
            p = incoming(root,n,law,refine,mode)
            assert size(p)<.01
            for i,q in enumerate(schedule(law,refine),1):
                def attempt(name,end):
                    return step(s,folder,writer,name,mode,p,end)
                if mode=="coupled":
                    # Only the final event changes the accepted clock.
                    name = f"{mode}{i}"
                    end = attempt(name,q)
                    target = [.01,.1,.5,1.][len(events)]
                    if size(end)>=target:
                        def trial(time):
                            s.factor = None
                            return attempt(f"probe{i}-{time}",time)
                        lo,hi = locate(trial,p,end,target)
                        found = (hi.q+lo.q)/2
                        events.append([i,target,p.q,lo.q,hi.q,size(lo),size(hi),found])
                        s.factor = None
                        end_event = attempt(f"event{len(events)}-{mode}",found)
                        assert abs(size(end_event)-target)<5.e-6
                        print(n,law,refine,events[-1],size(end_event),flush=True)
                        if target==1.:
                            break
                else:
                    event = next((j for j,e in enumerate(events,1) if e[0]==i),0)
                    if event:
                        attempt(f"event{event}-{mode}",events[event-1][-1])
                        if event==4:
                            break
                    end = attempt(f"{mode}{i}",q)
                p = end
            assert len(events)==4
            if mode=="coupled":
                np.savetxt(folder/"events.csv",events,delimiter=",",fmt="%.17g",
                           header="step,target,left,lo,hi,travel_lo,travel_hi,accepted",comments="")
    print("RSS KiB",resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("n",type=int)
    cli.add_argument("law",choices=["strength","weak"])
    cli.add_argument("refine",type=int,choices=[1,2,4])
    cli.add_argument("--coupled-only",action="store_true")
    args = cli.parse_args()
    ramp(args.root,args.n,args.law,args.refine,branches[:1] if args.coupled_only else branches)
