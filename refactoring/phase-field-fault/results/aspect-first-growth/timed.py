"""Log elapsed seconds, child CPU and peak KiB for an ordinary ASPECT command."""
import resource
import subprocess
import sys
import time

start = time.monotonic()
status = subprocess.call(sys.argv[1:])
usage = resource.getrusage(resource.RUSAGE_CHILDREN)
print("Process", status, "seconds", time.monotonic()-start,
      "cpu", usage.ru_utime+usage.ru_stime, "KiB", usage.ru_maxrss)
sys.exit(status)
