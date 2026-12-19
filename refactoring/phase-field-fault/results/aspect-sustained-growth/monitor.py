"""Optional serial offline audit while up to three independent ASPECT jobs run."""
from pathlib import Path
import sys
import time
import traceback
from check20b import Review, cases


def latest(review):
    # A subsequent snapshot avoids ever opening a file still being written.
    path = review.folder
    j = max(int(p.stem[4:]) for p in path.glob("step*.bin"))
    log = (path/"log.txt").read_text(errors="replace")
    return j if "Termination requested by criterion: end time" in log else j-1


def monitor(raw,out,names):
    jobs = {name:Review(name,raw/name,out/name,None) for name in names}
    start = dict.fromkeys(jobs,0)
    failed = []
    while jobs:
        idle = True
        for name,review in list(jobs.items()):
            end = latest(review)
            first = start[name]
            if end<first or (end<first+7 and end<len(review.expected)):
                continue
            idle = False
            # End each chunk on a shared clock for the aggregate work test.
            last = min(end,first+47,len(review.expected))
            while last>=first and any(int(r["step"])==last for r in review.events):
                last -= 1
            print(name,"steps",first,last,flush=True)
            try:
                review.energy.update({int(t[0]):t[1:] for t in read_work(review.folder,last)})
                review.run(first,last,check_comparison=last==len(review.expected))
                start[name] = last+1
                if last==len(review.expected):
                    del jobs[name]
            except Exception:
                traceback.print_exc()
                failed.append((name,review.j))
                del jobs[name]
            finally:
                review.write()
        if idle:
            time.sleep(20)
    assert not failed,failed


def read_work(folder,last):
    import numpy as np
    with (folder/"work.txt").open() as stream:
        return np.loadtxt(stream,ndmin=2,dtype=np.longdouble,max_rows=last)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    monitor(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3:] or cases)
