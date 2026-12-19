"""Postprocess a completed path or just the accepted prefix at an exterior stop."""
import argparse
from pathlib import Path
import time
from history19c import History
from fronts import analyze
from localize import measure
from driving import diagnose
from releases import entries
from walls import inspect
from chart import save


def observe(root,name,dose,until=44):
    start = time.process_time()
    h = History(root,name,dose)
    if h.times[-1]<until-1.e-9:
        failed = list(inspect(h))
        assert failed[0]["exterior"]>0>=min(row["exterior"] for row in failed[1:])
        save(root/"data"/f"stop-{h.tag}.csv",failed)
    if dose:
        verify = dose==2 and name in ("3_f_0_split","3_p_0")
        events = list(entries(h,verify))
        save(root/"data"/f"release-{h.tag}.csv",events)
    analyze(h)
    measure(h)
    diagnose(h,History(root,name,0) if dose else h)
    print("Measured",h.tag,time.process_time()-start,flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("tags",nargs="+")
    args = parser.parse_args()
    for tag in args.tags:
        name,dose = tag.split("@")
        observe(args.root,name,int(dose))
