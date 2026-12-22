"""Cold replay of the two late permissions and the corner on the independent FE grid."""
from time import perf_counter

import numpy as np

from hold_fe import (ActivationPlane, Observations, archived, check_pair, corner, data, read,
                     restore, root, same, save, write, wide)
from common import Coupled, empty
from formation20 import replay_fe
from advance import checkpoint
from work_balance import recover_stop


def replay_ramp(o):
    matches = []
    for number in range(34,46):
        tag = f"{number:02}"
        path = root/"ramp"/tag
        assert (path/"complete").is_file()
        archive = data/"blocks/coarse"/tag
        for name in ("targets.txt","events.csv","attempts.csv"):
            if (archive/name).exists():
                assert (path/name).read_bytes()==(archive/name).read_bytes()
        a,b = (read(p/"stages.csv.gz") for p in (archive,path))
        for x,y in zip(a,b,strict=True):
            assert x.keys()<=y.keys()
            assert all(x[k]==y[k] for k in x),[(k,x[k],y[k]) for k in x if x[k]!=y[k]]
        kept = 0
        for before in (data/"states/coarse"/tag).glob("*.npz"):
            after = path/before.name
            assert after.is_file()
            old,new = restore(before,o),restore(after,o)
            same(old[0],new[0])
            assert np.array_equal(old[1],new[1])
            kept += 1
        matches.append(dict(block=number,stages=len(a),metrics=len(a[0]),full=kept))
        if (path/"events.csv").exists():
            replay_fe(o,path)
    write(root/"ramp/reproduction.csv",matches)


def corner_rollback(o):
    import resource
    rows = []
    for label in ("coarse","fine"):
        start = perf_counter()
        old = archived(o,label,"45")
        stop = old[0][1]
        stream = Observations(o,stop,old)
        path = root/label/"01"
        recover_stop(o,label,root/label/"corner.csv")
        first = [restore(path/f"pair{i}.npz",o)[0] for i in (1,2,3)]
        solver = Coupled(o)
        if label=="coarse":
            # Finish the last ramp pair, then continue directly across the corner.
            last,_ = restore(root/"ramp/45/pair31.npz",o)
            solver.incoming_stage = last[0]
            try:
                solver.trial(last[1],first[0][1].time,empty)
            except AssertionError:
                assert last[1].time<corner<first[0][1].time
            else:
                raise AssertionError("Accepted a straddling pair.")
            continuous = solver.trial(last[1],corner,empty)
            same(continuous,old[0])
            stream.pair = continuous
        solver.incoming_stage = stream.pair[0]
        discarded = solver.trial(stream.pair[1],first[2][1].time,stream.pending)
        same(archived(o,label,"45")[0],stream.pair)
        assert discarded[0].shear==discarded[1].shear==82.e6
        for i,expected in enumerate(first,1):
            solver.incoming_stage = stream.pair[0]
            result = solver.trial(stream.pair[1],expected[1].time,stream.pending)
            same(expected,result)
            stream.accept(result,empty,i)
        stages = read(path/"stages.csv.gz")[:6]
        for r,now in zip(stages,stream.rows,strict=True):
            for name in ("wall_total","friction_total","radiation_total","raw","time"):
                assert r[name]==str(now[name])
        rows.append(dict(label=label,veto=discarded[1].time,resumed=len(first),
                         pairs=solver.pairs,factors=solver.corrections,
                         elapsed=perf_counter()-start,KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    write(root/"corner.csv",rows)
    print("Valid split, rollback and restart",rows,flush=True)


if __name__=="__main__":
    domain = ActivationPlane()
    replay_ramp(domain)
    corner_rollback(domain)
