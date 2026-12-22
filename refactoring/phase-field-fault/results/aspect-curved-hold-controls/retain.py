"""Collect closed control blocks, preserve every restart and verify the lossless station packing."""
from pathlib import Path
import shutil
import sys
import numpy as np

from sources import root, labels
from hold_fe import read, write
from evidence import retain_history


def copy(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
    assert src.read_bytes() == dst.read_bytes()


def collect(destination):
    destination.mkdir(parents=True)
    costs, checks = [], []
    for name in ("fork.csv", "corner.csv", "inputs.sha256", "patched.sha256", "modules.sha256"):
        copy(root/name, destination/name)
    shutil.copytree(root/"tables", destination/"tables")
    for level in ("1", "2", "3"):
        rel = Path("subdivide")/level
        assert (root/rel/"complete").exists()
        for name in ("cost.csv", "stages.csv.gz", "times.txt"):
            copy(root/rel/name, destination/rel/name)
    for label in labels:
        for name in ("cost.csv", "stages.csv.gz"):
            copy(root/"A"/label/name, destination/"A"/label/name)
        for mode, cases in (("B", [f"{j:02}" for j in range(1, 24)]), ("C", ["01", "02", "cold"])):
            path = Path(mode)/label
            for filename in (["static.csv"] if mode == "B" else ["fork.csv", "cold.csv"]):
                copy(root/path/filename, destination/path/filename)
            for case in cases:
                src, dst = root/path/case, destination/path/case
                assert (src/"complete").exists() and not (src/"failure.txt").exists()
                cost, = read(src/"cost.csv")
                records = read(src/"stages.csv.gz")
                assert len(records) == 2*int(cost["steps"]) == 2*int(cost["pairs"])
                costs.append(dict(mode=mode, **cost))
                row = dict(mode=mode, clock=label, block=case)
                for key in ("age", "law", "slip", "travel", "bdf_U", "bdf_age", "variation",
                            "momentum", "divergence", "gauge", "inventory", "equation", "phase",
                            "wall_probe", "identity", "weak", "excursion", "ratio", "projection",
                            "raw_ratio", "free_ratio", "free_projection", "reaction_Pa", "delta_u",
                            "delta_phase", "delta_f", "delta_pressure", "delta_local", "negative",
                            "negative_sum", "moving", "max_rate", "raw", "obstacle", "wall_rule"):
                    if key in records[-1]:
                        row[key] = max(abs(np.longdouble(r[key])) for r in records if r[key])
                for key in ("min_C", "min_margin", "minimum", "virgin_solved", "slope", "wall_margin"):
                    row[key] = min(np.longdouble(r[key]) for r in records)
                checks.append(row)
                for filename in ("end.npz", "ledger.npz", "stages.csv.gz", "cost.csv", "times.txt"):
                    copy(src/filename, dst/filename)
                retain_history(src, dst)
                (dst/"complete").touch()
    write(destination/"costs.csv", costs)
    write(destination/"checks.csv", checks)
    print(len(costs), "closed blocks. All station values and sign bits matched.")


if __name__ == "__main__":
    collect(Path(sys.argv[1]))
