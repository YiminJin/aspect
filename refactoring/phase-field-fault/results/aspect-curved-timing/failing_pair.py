"""Re-solve the last incoming pair or the overlapping coarse/fine cessation samples."""
from timing_paths import data
from stages import Coupled, Unpredicted, ActivationPlane, restore
from audit_tr import check_pair, recover

saved = data/"replay"


def solve(o,name,loading=False):
    parent,grant = restore(saved/(name+".npz"),o)
    assert len(grant)==0
    start = parent[1]
    solver = Unpredicted(o) if loading else Coupled(o)
    if not loading:
        solver.incoming_stage = parent[0]
    end = 5.71875e-6 if loading else 5.742927006840869e-6 if name=="coarse" else 5.742923846642181e-6
    trial = solver.trial(start,end,grant)
    samples = list(check_pair(o,start,trial,recover(o,start)))
    i = 0 if name=="coarse" else 1
    r,s,_,_,x = samples[i]
    before = start if not i else trial[0]
    for row in (3689,4086):
        print(name,s.time,row,"increment",float(s.d[row]-before.d[row]),"R",float(x["phase"][row]/o.mass[row]))
    return s,s.d>before.d,x["phase"]/o.mass


if __name__=="__main__":
    plane = ActivationPlane()
    a,b = [solve(plane,s,True)[0] for s in ("r4","r8")]
    error = abs(a.V-b.V)
    print("Handoff maximum rate error",float(max(error)),"m/s on",error.argmax())
    assert max(error)>1.e-8
    a,b = [solve(plane,s) for s in ("coarse","fine")]
    assert a[0].time==b[0].time
    for j in (3689,4086):
        assert a[1][j] and not b[1][j] and b[2][j]>1.e-10
