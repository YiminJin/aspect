"""Collect exact clock, event, error, tie and cost records after verify.sh."""
from pathlib import Path
import argparse
import csv
import gzip
import re
from check20a import save, bounds, wide

runs = {"direct2":1,"earlympi":2,"fd1":1,"krylov":2,"veto":1,
        "pending2":2,"formed1":1,"secondK":2}


def cost(name, log, timeline, start, ranks):
    assert "Termination requested by criterion: end time" in log
    attempts = re.findall(r"Stationary attempt (\d+) pairs (\d+) corrections (\d+) solves (\d+)",log)
    attempts = [tuple(map(int,row)) for row in attempts]
    accepted = len({row[0] for row in attempts})
    assert accepted==len(timeline) and len(attempts)>=accepted
    pairs = sum(row[1] for row in attempts)
    corrections = sum(row[2] for row in attempts)
    solves = sum(row[3] for row in attempts)
    assert pairs==log.count("Stationary pair ") and solves==log.count("prescribed solves ")
    krylov = sum(map(int,re.findall(r"Growing FGMRES iterations (\d+)",log)))
    label = "maximum true relative residual" if krylov else "final condensed free residual"
    relative = max(map(float,re.findall(label+r" ([0-9.e+-]+)",log)),default=0)
    assert relative<=8.e-13
    wall,cpu,rss = re.findall(r"Process 0 seconds (.*) cpu (.*) KiB (\d+)",log)[0]
    end = timeline[-1]["time"]
    return dict(run=name,ranks=ranks,start_s=start,end_s=end,accepted=accepted,attempts=len(attempts),
                rejects=len(attempts)-accepted,probes=pairs-len(attempts),equilibria=2*pairs,
                corrections=corrections,solves=solves,fgmres=krylov,residual=relative,
                wall_s=wall,cpu_s=cpu,peak_KiB=rss,seconds_per_us=float(wall)/((float(end)-float(start))*1.e6))


def main(root, data):
    data.mkdir(exist_ok=True)
    tables = {key:[] for key in ("events","masks","errors","gates","costs")}
    limits = dict(bounds,equation=1.e-11,capacity=1.e-11,ratio_age=.43,wall_margin=0,min_C=0,slope=0)
    for name,ranks in runs.items():
        checks = root/"checks"/name

        def records(table):
            path = checks/(table+".csv")
            if not path.is_file() and table in ("masks","events"):
                return []
            with path.open() as stream:
                return list(csv.DictReader(stream))

        for key in ("events","masks","errors"):
            tables[key].extend(dict(run=name,**item) for item in records(key))
        gates = records("gates")
        timeline = records("trajectory")
        if name=="direct2":
            save(data/"trajectory.csv",timeline)
            clock = {int(item["step"]):item["time"] for item in timeline}
            timeline = timeline[1:]
            save(data/"balance.csv",[{k:r[k] for k in ("step","time","dt","bulk","spring","fracture",
                                                      "wall","radiation","friction","defect","identity","wall_error")}
                                     for r in gates[1::2]])
        assert len(gates)==2*len(timeline)
        for key,limit in limits.items():
            select = min if limit==0 else max
            r = select(gates,key=lambda item:wide(item[key]))
            tables["gates"].append(dict(run=name,quantity=key,extremum=r[key],limit=limit,
                                        step=r["step"],stage=r["stage"]))
        start = clock[int(timeline[0]["step"])-1]
        log = (root/"logs"/name).read_bytes()
        tables["costs"].append(cost(name,log.decode(),timeline,start,ranks))
        (data/(name+".log.gz")).write_bytes(gzip.compress(log,mtime=0))
    for name,table in tables.items():
        save(data/(name+".csv"),table)
    for path in ("logs/guards","logs/controls","fd1/fd.txt","fd1/signed.txt","fd1/fields.txt"):
        (data/Path(path).name).write_bytes((root/path).read_bytes())


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("data",type=Path)
    args = parser.parse_args()
    main(args.root,args.data)
