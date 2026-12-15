"""POSIX per-rank wall time, user and system CPU s, peak RSS KiB on Linux."""
import resource
import subprocess
import sys
import time

start = time.monotonic()
result = subprocess.run(sys.argv[1:])
usage = resource.getrusage(resource.RUSAGE_CHILDREN)
with open("time.txt","a") as out:
    print(time.monotonic()-start,usage.ru_utime,usage.ru_stime,usage.ru_maxrss,file=out)
raise SystemExit(result.returncode)
