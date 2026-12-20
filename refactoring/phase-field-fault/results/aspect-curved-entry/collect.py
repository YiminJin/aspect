"""Archive native and independent reductions. Raw checkpoints stay in the private run tree."""
import csv
import gzip
import hashlib
import io
import os
from pathlib import Path
import re
import shutil
import numpy as np
from check_entry import table
from entry_limits import native

root = Path(os.environ["z"])
data = Path(__file__).resolve().parent/"data"
searches = ("rising","two","offset","parallel")
independent = ("ref","half","fine","shift","along","across","fe-two","fe-offset")


def archive(name,files):
    rows = []
    for file in files:
        with (root/file).open() as stream:
            rows.extend(csv.DictReader(stream))
    stream = io.StringIO()
    writer = csv.DictWriter(stream,sorted(set().union(*(r.keys() for r in rows))),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    (data/(name+".csv.gz")).write_bytes(gzip.compress(stream.getvalue().encode(),mtime=0))


def cost(name):
    path = root/name
    log = (path/"run.log").read_text()
    assert "Termination requested by criterion: end time" in log
    parts = re.split(r"\*\*\* Timestep \d+:",log)
    records = []
    times = np.loadtxt(path/"stage/attempts.txt",ndmin=2)
    total = 0
    for text,clock in zip(parts[1:],times,strict=True):
        step,t,dt,elapsed,cpu = clock
        time = elapsed-total
        total = elapsed
        if step==0:
            continue
        result, = re.findall(r"Stationary attempt (\d+) pairs (\d+) corrections (\d+) solves (\d+) "
                             r"stations (\d+) grants (\d+) retry (\S+) phase ratio (\S+)",text)
        index,pairs,corrections,solves,slots,grants = map(int,result[:6])
        assert step==index and text.count("Stationary pair ")==pairs
        lines = re.findall(r"UMFPACK factorizations (\d+), prescribed solves (\d+), maximum true relative "
                           r"residual (\S+) .*?final condensed free residual (\S+), residual polishes (\d+), "
                           r"setup (\S+) s, solve (\S+) s",text)
        values = np.array(lines,float).reshape(-1,7)
        assert sum(values[:,1])==solves
        records.append(dict(run=name,step=index,time=t,dt=dt,elapsed=time,pairs=pairs,corrections=corrections,
                            solves=solves,factors=int(sum(values[:,0])),polishes=int(sum(values[:,4])),
                            full=max(values[:,2],default=0),condensed=max(values[:,3],default=0),
                            setup=sum(values[:,5]),solve=sum(values[:,6]),stations=slots,grant=grants,
                            retry=float(result[6]),ratio=float(result[7])))
    for j,r in enumerate(records):
        r["discarded"] = int(j+1<len(records) and records[j+1]["step"]==r["step"])
    wall,cpu,mem = re.findall(r"Process 0 seconds (\S+) cpu (\S+) KiB (\d+)",log)[0]
    totals = {k:sum(r[k] for r in records) for k in
              ("pairs","corrections","solves","factors","polishes","setup","solve","discarded")}
    row = dict(run=name,ranks=2 if name in ("mpi","parallel") else 1,wall=wall,cpu=cpu,KiB=mem,
               attempts=len(records),accepted=len(records)-totals["discarded"],
               discarded_s=sum(r["elapsed"] for r in records if r["discarded"]),
               max_free=max(r["condensed"] for r in records),max_full=max(r["full"] for r in records),**totals)
    return records,row


def reference_costs():
    for name in independent:
        source = "short" if name.startswith("fe-") else name
        lines = (root/"logs"/source).read_text().splitlines()
        if source=="short":
            split = [j for j,line in enumerate(lines) if line.startswith("step 1 ")][1]
            lines = lines[:split] if name=="fe-two" else lines[split:]
        end = lines[-1].split()
        yield dict(run=name,accepted=end[1],pairs=end[5],corrections=end[6],evaluations=end[7],
                   wall=end[9],factor_cpu=end[10],assembly_cpu=end[11],KiB=end[12])


def main():
    archive("accepted",[f"{name}-{last}.csv" for name,last in native.items()])
    archive("free",[f"{name}-{last}-free.csv" for name,last in native.items()])
    for key in ("sign","probes","entry","rows","birth"):
        archive(key,[name+"-"+key+".csv" for name in searches])
    for key in ("audit","trace"):
        archive(key,[name+"-"+key+".csv" for name in independent])
    attempts,costs = zip(*(cost(name) for name in native))
    table(data/"cost.csv",costs)
    table(data/"fe-cost.csv",list(reference_costs()))
    table(root/"attempts.csv",[record for job in attempts for record in job])
    archive("attempts",["attempts.csv"])
    for name in ("observables","clipping","failed-rays","slivers","isolate","fixed","restart"):
        shutil.copyfile(root/(name+".csv"),data/(name+".csv"))
    with (data/"native.sha256").open("w") as stream:
        files = [root/"build/aspect",root/"entry/aspect",root/"entry/support",root/"interior/aspect",
                 root/"c1-plugin/libsections.release.so",root/"seed/libfinite_seed.release.so",
                 root/"cap/libwindow_partition.release.so"]
        files.extend([root/"rising/stage/geometry0.txt",root/"seed/seed.prm",root/"logs/straight-final"])
        for name in ("fixed","normal","strike"):
            folder = root/name/"stage"
            files.extend(folder/f for f in ("fixed.bin","fixed.txt","residual.bin","tangent.txt"))
        files.extend(sorted((root/"straight-ramp/output-seed").glob("step*.bin")))
        for name in (*native,"straight-final"):
            p = root/name
            files.extend([p/"run.log",p/"entry.prm",p/"entry.rule",p/"stage/work.txt"])
            files.extend(sorted((p/"stage").glob("*.bin")))
        for slot in ("05","07"):
            files.extend(sorted((root/"rising/stage/restart"/slot).glob("*")))
        for name in (*independent,"fe-shorter"):
            files.extend(sorted((root/name).glob("*.npz")))
        for f in files:
            if f==root/"interior/aspect" and not f.exists():
                continue
            print(hashlib.sha256(f.read_bytes()).hexdigest(),"",f.relative_to(root),file=stream)


if __name__=="__main__":
    main()
