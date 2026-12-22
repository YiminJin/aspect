"""Isolate a native audit failure. Only a fully rechecked prefix can become a restart."""
from argparse import ArgumentParser
from pathlib import Path
import traceback

import numpy as np

from continue_native import (ActivationPlane, as_trial, audit, cases, check_pair, compress, costs,
                             native_read, recover, root, runs, wide, write)
from native_audit import confirm_restart
from common import limits
from retain import compact_stage, link
from section_failure import diagnose, load

block = runs/"coarse18"
prefix = runs/"prefix18"
replay = runs/"refused15"


def verify_failure(o, source, accepted, rejected):
    """Reproduce the original independent assertion, keeping the full failing instruction."""
    assert not (source/"complete").exists()
    old = load(o,source/accepted).end.s
    native = load(o,source/rejected)
    assert old.time<native.mid.s.time<native.end.s.time
    rows = list(diagnose(o,15,"pair15",native))
    worst, = [r for r in rows if not r["stage"] and r["max_equation"]]
    assert worst["key"]==420 and worst["over"]
    try:
        list(check_pair(o,old,as_trial(native),recover(o,old)))
    except AssertionError as exc:
        assert exc.args[0][-3:]==("equation",worst["equation"],limits["equation"]),exc
        (source/"failure.txt").write_text(traceback.format_exc())
    else:
        raise AssertionError("The retained failure did not reproduce")
    cost = costs(source)
    cost["first_failure"] = native.mid.s.time
    write(source/"failed_cost.csv",[cost])
    print("Quarantined",source.name,"starting",native.mid.s.time,cost,flush=True)


def extract(o, prior):
    """Reassemble through the permission. Never recover a parent from the failed final dump."""
    verify_failure(o,block,"pair14.bin","pair15.bin")
    assert not (prefix/"complete").exists()
    prefix.mkdir(exist_ok=True)
    for name in ("opening.txt","restart.bin","start.bin","replay.in"):
        link(block/name,prefix/name)
    for pattern in ("low*.bin","high*.bin","rejected*.bin","formation*.txt","permission*.bin"):
        for path in block.glob(pattern):
            link(path,prefix/path.name)
    lines = (block/"accepted.txt").read_text().splitlines(keepends=True)
    assert len(lines)==18
    for j in range(1,15):
        link(block/f"pair{j}.bin",prefix/f"pair{j}.bin")
    link(block/"permission14.bin",prefix/"committed.bin")
    (prefix/"accepted.txt").write_text("".join(lines[:14]))
    endpoint = float(lines[13].split()[2])
    clocks = list(map(float,(block/"replay.in").read_text().splitlines()[1:]))
    assert clocks[11]<endpoint<clocks[12] and clocks[12]==float(lines[14].split()[2])
    audit(o,prefix,"coarse17",clocks[:12],prior/"coarse/18" if prior else None,stopped=block)
    print("Prefix verified through",endpoint,"with pending keys",
          native_read(prefix/"pair14.bin",o).pending,flush=True)


def cold(o):
    """A single refused request from the serialized permission. No continuation."""
    assert (prefix/"complete").is_file()
    before = np.loadtxt(block/"accepted.txt",dtype=wide,ndmin=2)
    target = float(before[14,2])
    if not replay.exists():
        cases.aspect(replay.name,"handoff",[target],restart=prefix/"committed.bin",free=True)
    assert (replay/"restart.bin").read_bytes()==(block/"permission14.bin").read_bytes()
    first = confirm_restart(block/"pair14.bin",replay/"start.bin")
    last = confirm_restart(block/"pair15.bin",replay/"pair1.bin")
    assert np.array_equal(before[13,17:20],np.loadtxt(replay/"opening.txt",dtype=wide))
    assert np.array_equal(before[14,8:],np.loadtxt(replay/"accepted.txt",dtype=wide)[8:])
    verify_failure(o,replay,"start.bin","pair1.bin")
    write(replay/"reproduction.csv",[dict(parent_values=first,trial_values=last,
                                           opening_work=1,trial_ledger=1,target=target,verified=0)])
    print("Cold match of the parent and refused pair",first,last,flush=True)


def pack():
    assert (prefix/"complete").is_file() and (replay/"reproduction.csv").is_file()
    for directory in (runs/"coarse17",prefix,block,replay):
        if directory!=prefix:
            compact_stage(directory)
        for path in sorted(directory.glob("*.bin")):
            compress(path)
        print("All binary files retained byte for byte",directory.name,flush=True)


if __name__=="__main__":
    p = ArgumentParser()
    p.add_argument("action",choices=("extract","cold","pack"))
    p.add_argument("--prior-scratch",type=Path)
    a = p.parse_args()
    if a.action=="extract":
        extract(ActivationPlane(),a.prior_scratch)
    elif a.action=="cold":
        cold(ActivationPlane())
    else:
        pack()
