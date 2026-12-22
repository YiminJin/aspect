"""Exercise two published restart points after packing. Use a fresh name for each retry."""
import argparse
import gzip
from pathlib import Path

import numpy as np

from hold_fe import root, read, solve, checkpoint, trace, wide, ActivationPlane
from native_hold import cases, runs, confirm_restart, costs
from hold_controls import ledger


def two_native(location,stem):
    """Resume at the corner. Verify that the first two powers use the new interval slope."""
    source = location/"native"
    path = root/(stem+".bin")
    with path.open("xb") as stream:
        stream.write(gzip.decompress((source/"ramp45/committed.bin.gz").read_bytes()))
    original = ledger(source/"coarse01")
    cases.aspect(stem,"handoff",list(map(float,original[:2,2])),restart=path)
    result = runs/stem
    assert np.array_equal(ledger(result)[:,8:],original[:2,8:])
    assert np.array_equal(np.loadtxt(result/"opening.txt",dtype=wide),ledger(source/"ramp45")[-1,17:20])
    equal = confirm_restart(source/"ramp45/native.bin",result/"start.bin")
    for j in (1,2):
        equal += confirm_restart(source/"coarse01"/f"hold{j}.bin",result/f"pair{j}.bin")
    print("Cold ASPECT",equal,"equal serialized values",costs(result),flush=True)


def first_formation(location,stem):
    """Resume at 8.05 µs and locate the first hold formation again on unsplit requests."""
    o = ActivationPlane()
    path = location/"coarse"
    parent = checkpoint(o,path/"01")
    reference = path/"02"
    times = np.loadtxt(reference/"targets.txt")[:3].tolist()
    solve(o,stem,parent,times)
    trial = root/stem
    assert read(trial/"events.csv")==read(reference/"events.csv")
    records = read(trial/"stages.csv.gz")
    assert records==read(reference/"stages.csv.gz")[:len(records)]
    left,right = trace(trial),trace(reference)
    for name,array in left.items():
        expected = right[name] if name=="keys" else right[name][:len(records)]
        assert np.array_equal(array,expected),name
    print("Cold FE",len(records),"equal stage records and matching formation",flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data",type=Path)
    parser.add_argument("stem")
    a = parser.parse_args()
    assert a.stem.isalnum()
    two_native(a.data,a.stem)
    first_formation(a.data,a.stem)
