"""Repeat all sign and rollback checks on the restricted pairs. Compare one and two ranks."""
import importlib.util
import sys
import numpy as np
from activation_plane import ActivationPlane
from windows import root, entry, tips, keys, read, seed, partition, wide
from check_entry import compare, checks, recover, table, ledger, peak
import bracket

runs = root/"native"
bracket.root = runs


def restart(o,name):
    parallel,serial = [runs/n/"stage" for n in ("mpi"+name,name)]
    restored = bracket.identical(parallel/"restored.bin",serial/"restored.bin")
    a,b = ledger(serial),ledger(parallel)
    assert a.keys()==b.keys()
    result = []
    for step in a:
        one,two = [read(directory/f"step{step:04}.bin",o) for directory in (serial,parallel)]
        assert one.target==two.target and np.array_equal(one.pending,two.pending)
        assert np.array_equal(one.ties,two.ties)
        for k,(s,t) in enumerate(((one.mid,two.mid),(one.end,two.end))):
            assert np.array_equal(s.keys,t.keys) and np.array_equal(s.lower,t.lower)
            assert np.array_equal(s.s.birth,t.s.birth) and s.s.time==t.s.time
            metrics = compare(o,s.s,t.s,recover(o,s.s),recover(o,t.s))
            metrics.update(phase=peak((s.rows-t.rows)/o.mass),ledger=peak(a[step]-b[step]))
            checks(metrics)
            result.append(dict(run=name,restored=restored,step=step,stage=k,**metrics))
    return result


def controls(o,folders):
    cost = importlib.util.spec_from_file_location("entry_cost",entry/"collect.py")
    module = importlib.util.module_from_spec(cost)
    cost.loader.exec_module(module)
    module.root = runs
    attempts,totals = [],[]
    for name in folders:
        directory = runs/name/"stage"
        records,summary = module.cost(name)
        summary.update(ranks=2 if name.startswith("mpi") else 1)
        assert summary["discarded"]>=1
        proposed,again = records[:2]
        assert proposed["discarded"] and proposed["step"]==again["step"]
        assert proposed["time"]>again["time"] and proposed["retry"]==0
        free = name.removeprefix("mpi")[0] in "uv"
        start = 100 if free else 102
        times = partition(name,read(directory/"restored.bin",o).end.s.time)
        assert proposed["stations"]==(64 if free else 236)
        actual = [r["time"] for r in records if not r["discarded"] and not r["grant"]]
        assert len(times)==len(actual) and peak(times- np.asarray(actual))<=4*np.spacing(5.75e-6)
        if free:
            grant, = [r for r in records if r["grant"]]
            assert grant["grant"]==196 and summary["discarded"]==2
            bracket.entry(o,name,grant["step"])
        else:
            assert summary["discarded"]==1
            first = read(directory/f"step{start+1:04}.bin",o)
            assert np.array_equal(first.mid.keys,np.arange(1056,1316))
            assert np.all(first.mid.s.birth[keys]==read(seed/"step0102.bin",o).end.s.time)
        attempts.extend(records)
        totals.append(summary)
    table(root/"native-cost.csv",totals)
    table(root/"attempts.csv",attempts)


if __name__=="__main__":
    o = ActivationPlane()
    controls(o,sys.argv[1:])
    table(root/"mpi.csv",[r for m in sys.argv[1:] if m.startswith("mpi") for r in restart(o,m[3:])])
