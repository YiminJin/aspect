"""Check a physical release close to, but representably distinct from, a target."""
from pathlib import Path
import re
import sys
import numpy as np
from check20b import FullSearch, inputs, read, virgin, wide
from early import match
from cost import readlog


def witness(log):
    trials = log.split("*** Timestep 399:",1)[1].split("*** Timestep 400:",1)[0]
    clocks = re.findall(r"Stationary pair (\S+) virgin minima (\S+) (\S+)",trials)
    return [(float(t),wide(m),wide(e)) for t,m,e in clocks]


def check(x,w):
    path = w/"A"
    o = FullSearch(inputs("3_f_0_split")).o
    before,grant,outgoing = (read(path/f"step{j:04d}.bin",o) for j in (398,399,400))
    assert before.target==grant.target and outgoing.target in (grant.target,grant.target+1)
    assert len(grant.pending)==2 and not len(outgoing.pending)
    assert np.array_equal(before.end.labels,grant.end.labels)
    new = np.setdiff1d(outgoing.end.labels,grant.end.labels)
    assert len(new)==16 and np.all(outgoing.end.state.birth[new]==grant.end.state.time)
    target = list(inputs("3_f_0_split").targets())[grant.target]
    assert outgoing.end.state.time<=target
    rejoined = outgoing
    step = 400
    while rejoined.target==grant.target:
        step += 1
        rejoined = read(path/f"step{step:04d}.bin",o)
    assert rejoined.target==grant.target+1 and rejoined.end.state.time==target
    start = before.end.state.time
    left = float(grant.end.state.time)
    right = np.nextafter(left,np.inf)
    assert left-start>4*np.spacing(left)
    a = virgin(o,grant.end,grant.end.rows)[0]
    assert 0<=a<2.e-9 and left<target
    segment = "A2" if (w/"A2").is_dir() else "A"
    if segment!="A":
        match(path/"restored.bin",path/"step0399.bin")
    attempts = witness(readlog(x,segment))
    assert any(t==left and m>0 and 0<=e<2.e-9 for t,m,e in attempts)
    assert any(t==right and e<0 for t,m,e in attempts)
    print("Parent, adjacent clocks, dt, ULPs, target",start,left,right,left-start,
          (left-start)/np.spacing(left),target)
    print("Adjacent minima",a,next(e for t,m,e in attempts if t==right))
    if (w/"A1").is_dir():
        match(w/segment/"restored.bin",path/"step0398.bin")
        old = witness(readlog(x,"A1"))
        assert sum(t in (right,left) for t,m,e in old)>=3
        assert min(e for t,m,e in old if e>=0)>8.e-15
        print("Old probes including original proposal",len(old),"adjacent",sum(t in (right,left) for t,m,e in old))


if __name__=="__main__":
    check(*map(Path,sys.argv[1:]))
