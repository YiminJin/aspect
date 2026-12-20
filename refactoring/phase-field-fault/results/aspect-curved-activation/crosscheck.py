"""Compare independent histories, keeping independently located events separate from matched solves."""
from activation_plane import ActivationPlane
from windows import root, read
from evolution import restore
from check_entry import recover, compare, table, checks, limits
import numpy as np


def histories(o,name):
    native = root/"native"/name/"stage"
    fe = root/"fe"/name.removeprefix("mpi")
    data = []
    for left,right in zip(sorted(native.glob("step*.bin")),sorted(fe.glob("step*.npz")),strict=True):
        observed = read(left,o)
        independent,permission = restore(right,o)
        assert np.array_equal(permission,observed.pending)
        for stage,side in enumerate((observed.mid,observed.end)):
            s,t = side.s,independent[stage]
            metrics = compare(o,s,t,recover(o,s),recover(o,t))
            assert not metrics["mask_difference"]
            assert metrics["clock"] < limits["clock"]
            delta = s.time-t.time
            shared = abs(delta)<=4*np.spacing(s.time)
            misses = [key for key,bound in limits.items() if key in metrics and metrics[key]>=bound]
            if misses:
                print(name,left.name,stage,delta,{k:metrics[k] for k in misses},flush=True)
            data.append(dict(run=name,step=int(left.stem[4:]),stage=stage,time=s.time,
                             delta=delta,shared=int(shared),misses=len(misses),**metrics))
    return data


if __name__=="__main__":
    o = ActivationPlane()
    rows = []
    for name in ("u4","u8","v8","mpiu4","e1","e8","s8","mpie8","e16","s16","l8","g8"):
        rows.extend(histories(o,name))
        table(root/"free.csv",rows)
        print(name,len(rows),flush=True)
    for row in rows:
        if row["shared"]:
            checks(row)
