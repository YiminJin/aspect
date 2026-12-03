"""Watch the running first segment and preserve timing before handling its checkpoint."""
import csv
import os
from pathlib import Path
import subprocess
import sys
import time

from prepare import HERE, WORK


def main():
    os.environ.update(MPLCONFIGDIR="/tmp/granite-front-plot", OPENBLAS_NUM_THREADS="1")
    stage = WORK/"stage1"
    output = stage/"output"
    cross = WORK/"first-100ms.csv"
    last = 1562
    while not (stage/"launcher.exit").exists():
        # The next accepted strip table certifies that both of the preceding
        # MPI phase files were closed. Timing still uses original file mtimes.
        while (output/f"granite-strips-{last+2:04}.csv").is_file():
            last += 1
            if not cross.exists():
                path=output/f"granite-strips-{last:04}.csv"
                with path.open() as f: accepted=float(next(csv.DictReader(f))["time_s"])
                if accepted>=.1: cross.write_text(f"step,end_s\n{last},{accepted:.17g}\n")
            if last==1662:
                dest=WORK/"first-100-report"
                dest.mkdir(exist_ok=True)
                with (dest/"measurement.log").open("w") as log:
                    subprocess.run([sys.executable,HERE/"measure.py","--through","1662","--dest",dest],
                                   stdout=log,check=True)
                subprocess.run([sys.executable,HERE/"plot.py",dest],check=True)
        time.sleep(15)
    subprocess.run([sys.executable,HERE/"at_checkpoint.py"],check=True)


if __name__=="__main__":
    main()
