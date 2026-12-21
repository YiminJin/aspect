"""Separate independent entry searches from FE replay at fixed native times."""
import gzip
from pathlib import Path
import sys

import numpy as np

from common import (ActivationPlane, Coupled, gate, permissions, check_pair, checks, locate,
                    empty, gamma, recover, same, read, write, validate, wide, work)
from comparison import Frame, differences
from verify20 import archived_trial


class Search(Coupled):
    """Trace the existing FE search. No native trial time enters this solve."""

    def __init__(self,domain,parent):
        super().__init__(domain)
        self.incoming_stage = parent[0]
        self.observations = []

    def trial(self,old,end,pending):
        candidate = super().trial(old,end,pending)
        margins = [gate(self.domain,old.theta>0,x)[0] for x in candidate[2:]]
        self.observations.append((end,candidate[0].time,*margins))
        return candidate


def independent(o,reference,origin,folder,event,step):
    old = origin[1]
    solver = Search(o,origin)
    refused = solver.trial(old,float(event["proposal"]),empty)
    low,high,ties = locate(solver,old,refused,origin[3])
    for name,result in (("rejected",refused),("low",low),("high",high)):
        same(result,archived_trial(o,reference,name+"1",False)[0])
    assert np.array_equal(ties,np.array(event["ties"].split(),int))
    with gzip.open(folder/"run.log.gz","rt") as stream:
        native = [line.split() for line in stream if line.strip().startswith("Stationary pair ")]
    with gzip.open(folder/"accepted.txt.gz","rt") as stream:
        attempts = int(np.loadtxt(stream,dtype=wide,ndmin=2)[step-1,3])
    proposals = native[step-1:attempts]
    assert float(proposals[0][2])==float(event["proposal"])
    # Preserve all probes, even if one side took more iterations than the other.
    for i in range(max(len(solver.observations),len(proposals))):
        row = dict(attempt=i+1,step=step)
        if i<len(proposals):
            line = proposals[i]
            endpoint = float(line[2])
            internal = float(old.time+gamma*(endpoint-old.time))
            row.update(native_time=endpoint,native_internal_reconstructed=internal,
                       native_g=line[-2],native_e=line[-1])
        if i<len(solver.observations):
            t,mid,g,e = solver.observations[i]
            row.update(fe_time=t,fe_internal=mid,fe_g=g,fe_e=e)
            if i<len(proposals):
                row.update(delta=row["native_time"]-t,
                           delta_internal=row["native_internal_reconstructed"]-mid)
        yield row


def replay(o,origin,observed,folder,states,step):
    """Starting with separate pre-entry fields, prescribe only the native accepted times."""
    solver = Coupled(o)
    fe,native = origin,observed
    assert fe[1].time==native[1].time
    seed = fe[1].birth==0
    pending = empty
    clocks = read(folder/"clocks.csv")
    ends = [float(r["time"]) for r in clocks[1::2]]
    for j in range(step,len(ends)+1):
        before = fe[1],native[1]
        old = before[0]
        solver.incoming_stage = fe[0]
        fe = solver.trial(old,ends[j-1],pending)
        assert np.array_equal(np.flatnonzero((fe[0].theta>0)&(old.theta==0)),pending)
        validate(o,old,fe)
        pending = empty
        margins = [gate(o,s.theta>0,r)[0] for s,r in zip(fe[:2],fe[2:])]
        assert min(margins)>=0
        if margins[1]<2.e-9 and j<len(ends):
            # The same independent test as the prescribed native replay.
            target = ends[j]
            high = solver.trial(old,min(target,ends[j-1]+1.e-6*(target-old.time)),empty)
            if gate(o,old.theta>0,high[3])[0]<0:
                pending,_ = permissions(o,old,fe,high,target)
        native,grant = archived_trial(o,states,f"pair{j}",True)
        assert np.array_equal(pending,grant)
        previous = before
        inputs = [check_pair(o,parent,trial,recover(o,parent))
                  for parent,trial in zip(before,(fe,native))]
        for k,(x,y) in enumerate(zip(*inputs,strict=True)):
            assert x[1].time==y[1].time==float(clocks[2*j-2+k]["time"])
            f = Frame(x[1],previous[0],fe[k+2],x[-1],k)
            g = Frame(y[1],previous[1],native[k+2],y[-1],k)
            report = differences(o,f,g,before,seed,True)
            checks(report)
            assert all(report[key]==0 for key in ("move","net","support","mask_difference",
                       "signed_reversals","actual_held_signs","rebuilt_held_signs"))
            assert max(report[key] for key in ("actual","rebuilt","left_sub","right_sub"))<.5
            assert report["original"]<1 and report["origins"]==0
            gap = max(abs(x[0][name]-y[0][name]) for name in work)
            assert gap<1.e-9
            yield dict(step=j,grant=len(pending),work_gap=gap,fe_KKT=x[0]["ratio"],
                       native_KKT=y[0]["ratio"],**report)
            previous = x[1],y[1]


def run(base,out):
    o = ActivationPlane()
    probes,matched = [],[]
    for case in read(base/"campaign.csv"):
        if case["placement"]!="free":
            continue
        name = case["label"]
        index = f"{int(case['first']):02}"
        assert case["first"]==case["last"]
        folder = base/"blocks"/name/index
        event, = read(folder/"events.csv")
        step = int(event["step"])
        source = base/"states"/case["source"][1:]/index
        states = base/"states"/name/index
        parent = f"pair{step-1}" if step>1 else "start"
        origin,grant = archived_trial(o,source,parent,False)
        observed,other = archived_trial(o,states,parent,True)
        assert not len(grant) and not len(other)
        rows = list(independent(o,source,origin,folder,event,step))
        probes.extend(dict(label=name,**r) for r in rows)
        unequal = [r for r in read(folder/"clocks.csv") if float(r["deviation"])!=0]
        if unequal:
            assert int(unequal[0]["step"])==step
            comparison = list(replay(o,origin,observed,folder,states,step))
            matched.extend(dict(label=name,**r) for r in comparison)
            print(name,len(unequal),"unequal clocks,",len(comparison),"matched suffix stages",
                  "peak m/s and Pa",max(r["speed"] for r in comparison),max(r["force"] for r in comparison))
    out.mkdir(exist_ok=True)
    write(out/"search.csv",probes)
    if matched:
        write(out/"fixed_suffix.csv",matched)


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
