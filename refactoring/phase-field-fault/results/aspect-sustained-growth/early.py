"""Corner, earlier exact-cap failure and first fixed-displacement energy transfer."""
from pathlib import Path
import sys
import numpy as np
from check20b import inputs, FullSearch, read, peak, ledger, wide

def match(first,second):
    a,b = (np.fromfile(path,wide) for path in (first,second))
    assert np.array_equal(a,b),(first,second,peak(a-b))
    return len(a)


def prefix(a,b):
    count = 0
    for j in range(109):
        for kind in ("step","high","rejected"):
            name = f"{kind}{j:04d}.bin"
            if kind=="rejected" and a.name=="cap" and (b/name).exists():
                o = FullSearch(inputs("3_f_0_split")).o
                p,q = (read(path/name,o) for path in (a,b))
                diff = p.end.state.time-q.end.state.time
                assert -np.spacing(float(q.end.state.time))<=diff<=0
                for trial,other in ((p.mid,q.mid),(p.end,q.end)):
                    assert np.array_equal(trial.labels,other.labels)
                    assert peak(trial.state.d-other.state.d)<1.e-7
                    assert peak(trial.state.f-other.state.f)<1
                    assert peak(trial.state.slip-other.state.slip)<1.e-11
                print(name,"discarded capped clock difference",diff)
            elif kind=="step" or (b/name).exists():
                count += match(a/name,b/name)
            else:
                assert not (a/name).exists()
    A,B = ledger(a),ledger(b)
    assert all(np.array_equal(A[j],B[j]) for j in range(1,109))
    print(a.name,b.name,"identical native values",count,"and 108 work records")


def cap(w):
    cap = 125.e-9
    # Replay the old target arithmetic. One miss uncorrected at the previous
    # target permits a second miss. The released legacy deck consumes each gap.
    t = 3.75*1.e-6
    for j in range(31,35):
        target = (j/8)*1.e-6
        t += min(cap,target-t)
    print("Two accumulated ULPs",target-t)
    assert 0<target-t<=2*np.spacing(target)
    for name in ("old","cap"):
        values = np.loadtxt(w/name/"attempts.txt") if name=="cap" else None
        times = np.loadtxt(w/name/"sections.txt",usecols=(0,1))
        _,i = np.unique(times[:,0],return_index=True)
        dt = np.diff(times[i,1])
        print(name,"minimum accepted dt",dt.min(),"steps",len(dt))
        if name=="old":
            assert dt.min()<2.e-21
        else:
            assert len(dt)==108 and min(dt)>1.e-9
            for j in np.unique(values[:,0]):
                group = values[values[:,0]==j]
                if len(group)==2 and group[1,1]>group[0,1]:
                    assert group[0,2]==cap and group[1,1]-group[0,1]<=4*np.spacing(group[1,1])


def hold(a):
    o = FullSearch(inputs("3_f_0_split")).o
    work = ledger(a)
    def state(j):
        return read(a/f"step{j:04d}.bin",o)
    corner = state(108)
    assert len(corner.end.labels)==112 and corner.end.state.time==8.e-6
    assert np.array_equal(state(128).pending,[11,24]) and len(state(129).end.labels)==128
    assert abs(state(133).end.state.time-11.e-6)<1.e-20
    for j in range(108,134):
        pair = state(j)
        assert work[j][0]==work[108][0] and pair.end.state.shear==82.e6
        if j>108:
            assert pair.mid.state.shear==82.e6
        if j in (108,109,128,129,133):
            s = pair.end.state
            print(j,s.time,len(pair.end.labels),pair.pending,"slip 184 um",s.slip[184]*1.e6)
    inc = work[133]-work[108]
    delta = np.r_[inc[3:],inc[1:3],-inc.sum()]
    print("Hold 8 to 11 us",delta)
    assert peak(delta-[-71.121204,39.669373,20.468865,4.104719,6.877270,.000976])<1.e-6


if __name__=="__main__":
    w,prior = map(Path,sys.argv[1:3])
    prefix(w/"A",prior/"direct2")
    if "hold" in sys.argv:
        hold(w/"A")
    if "cap" in sys.argv:
        cap(w)
        prefix(w/"cap",prior/"direct2")
    match(w/"old-resume/restored.bin",prior/"direct2/step0088.bin")
    print("v1 pending restore OK")
