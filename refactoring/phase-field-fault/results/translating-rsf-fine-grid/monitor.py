"""Run replay.sh, sampling summed live ASPECT rank RSS and process lifetime on Linux."""
import csv
import os
from pathlib import Path
import subprocess
import sys
import time

root = Path(os.environ["OUT"]).resolve()
exe = Path(os.environ["EXE"]).resolve()
replay = Path(__file__).resolve().parent.parent / "translating-signed-rsf-128/replay.sh"
process = subprocess.Popen(["bash", replay])
first, last, peak = {}, {}, {}
while process.poll() is None:
    current = {}
    now = time.monotonic()
    for entry in Path("/proc").glob("[0-9]*"):
        try:
            if (entry/"exe").readlink() != exe:
                continue
            case = (entry/"cwd").readlink()
            if case.parent != root:
                continue
            resident = int((entry/"statm").read_text().split()[1])*os.sysconf("SC_PAGE_SIZE")//1024
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
        current[case.name] = current.get(case.name,0) + resident
    for name, rss in current.items():
        first.setdefault(name,now)
        last[name], peak[name] = now, max(peak.get(name,0),rss)
    time.sleep(.25)
with (root/"resources.csv").open("w") as f:
    writer = csv.writer(f)
    writer.writerow(["case","wall_s","summed_RSS_KiB"])
    writer.writerows((name,round(last[name]-start,2),peak[name]) for name,start in first.items())
sys.exit(process.returncode)
