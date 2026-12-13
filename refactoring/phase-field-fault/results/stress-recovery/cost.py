"""Alternate singleton runs and collect per-process wall time and peak RSS on Linux."""
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

root = Path(sys.argv[1]).resolve()
times = {}
for repeat in range(3):
    for build in (("base", "final") if repeat%2 == 0 else ("final", "base")):
        sdk = root/build
        case = root/"cost"/f"{build}-{repeat}"
        case.mkdir(parents=True)
        deck = root/("before" if build == "base" else "after")/"small-distributed-r1/case.prm"
        (case/"run.prm").write_text(f"include {deck}\nset Output directory = {case}/output\n")
        with (case/"log").open("w") as log:
            start = time.monotonic()
            proc = subprocess.Popen([sdk/"aspect-release", case/"run.prm"], stdout=log, stderr=log)
            _, status, usage = os.wait4(proc.pid, 0)
            elapsed = time.monotonic()-start
            proc.returncode = os.waitstatus_to_exitcode(status)
            assert proc.returncode == 0
        assert (case/"output/balance-0001.csv").read_bytes() == (deck.parent/"output/balance-0001.csv").read_bytes()
        print(build, repeat, elapsed, usage.ru_maxrss/1024)
        times.setdefault(build, []).append((elapsed, usage.ru_maxrss/1024))
for build, samples in times.items():
    print(build, "median seconds and peak MiB", *map(statistics.median, zip(*samples)))
