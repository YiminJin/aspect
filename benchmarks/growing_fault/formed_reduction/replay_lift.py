#!/usr/bin/env python3
"""Replay the 16² automatic continuity lift with either accepted velocity parent."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("aspect", type=Path)
    parser.add_argument("plugin", type=Path)
    parser.add_argument("case", type=Path, help="paired ridge-16 output containing growing.prm")
    parser.add_argument("velocity", type=Path, help="mature initial-velocity.txt")
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    dest = args.destination.resolve()
    out = dest / "growing"
    out.mkdir(parents=True)
    shutil.copyfile(args.velocity, out / "initial-velocity.txt")
    prm = dest / "growing.prm"
    prm.write_text((args.case / "growing.prm").read_text() + f"""
set Additional shared libraries = {args.plugin.resolve()}
set Output directory = {out}
subsection Solver parameters
 set Growing fault linear solver = auto
end
""")
    with (dest / "growing.log").open("w") as log:
        result = subprocess.run([args.aspect.resolve(), prm], stdout=log, stderr=subprocess.STDOUT,
                                env=dict(os.environ, OPENBLAS_NUM_THREADS="1",
                                         OMP_NUM_THREADS="1", DEAL_II_NUM_THREADS="1"))
    print(f"ASPECT returned {result.returncode}; see {dest/'growing.log'}")
    raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
