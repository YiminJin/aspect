"""Collect the bounded calculations. Keep raw checkpoints in scratch and the traces in Git."""
import csv
import gzip
import hashlib
from io import StringIO
import os
from pathlib import Path
import shutil
import numpy as np
from reduction import paths,trace

root = Path(os.environ["t"])
data = Path(__file__).resolve().parent/"data"
audit = root/"audit"


def merge(name,files):
    rows = []
    for path in sorted(files):
        with path.open() as stream:
            rows.extend(csv.DictReader(stream))
    write(name,rows)


def write(name,rows):
    assert rows
    buffer = StringIO()
    writer = csv.DictWriter(buffer,sorted(set().union(*(r.keys() for r in rows))),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    (data/(name+".csv.gz")).write_bytes(gzip.compress(buffer.getvalue().encode(),mtime=0))


def cost():
    steps = []
    for path in sorted((root/"logs").glob("fe-*")):
        lines = path.read_text().splitlines()
        assert lines[-1].startswith("wall ")
        wall = float(lines[-1].split()[1])
        for line in lines:
            if line.startswith("step "):
                items = line.split()
                assert len(items)==13
                steps.append(dict(run=path.name[3:],step=items[1],time=items[2],active=items[4],
                                  pairs=items[5],corrections=items[6],evaluations=items[7],
                                  seconds=items[8],elapsed=items[9],factor=items[10],assembly=items[11],
                                  KiB=items[12],wall=wall))
    write("fe-cost",steps)


def section_output():
    records = []
    for name,stages in paths().items():
        if not name.startswith("as-"):
            continue
        logged = np.loadtxt(root/"native"/name[3:]/"stage/sections.txt")
        assert len(logged)==sum(r["count"] for r in stages[1::2])
        keys,a = trace(name)
        for i,r in enumerate(stages[1::2]):
            values = logged[logged[:,0]==r["step"]]
            assert len(values)==r["count"] and np.all(values[:,1]==r["time"])
            new = values[np.isin(values[:,2],keys)]
            assert np.array_equal(new[:,2],keys[a[2*i+1,6]>0])
            if len(new):
                np.testing.assert_array_max_ulp(new[:,5:8],a[2*i+1,[6,3,5]].T,maxulp=1)
            peak = values[np.argmax(abs(values[:,7]))]
            records.append(dict(run=name[3:],step=r["step"],count=len(values),formed=len(new),
                                dominant=int(peak[2]),maximum=abs(peak[7]),
                                newborn=np.max(abs(new[:,7]),initial=0.)))
    write("reported",records)


def archive():
    with (data/"archive.sha256").open("w") as out:
        for folder in ("observe","entry","native","legacy","fe","review","partitions","audit","logs"):
            for path in sorted((root/folder).rglob("*")):
                if path.is_file() and not path.is_symlink():
                    with path.open("rb") as stream:
                        digest = hashlib.file_digest(stream,"sha256")
                    print(digest.hexdigest(),path.relative_to(root),sep="  ",file=out)


if __name__=="__main__":
    cost()
    for name in ("sign","rows","birth","probes","entry"):
        merge(name,(root/"native").glob("*-"+name+".csv"))
    for name in ("native-cost","attempts","mpi","affine","section","priority","companion",
                 "signed","free","sensitivity","weights","witness","steady","steady-before"):
        merge(name,[root/(name+".csv")])
    merge("stages",audit.glob("*.csv"))
    merge("fe-grants",audit.glob("*.grant"))
    for name in ("precise.csv","reclip.csv","rounding.csv","geometry.csv","moments.csv.gz"):
        shutil.copyfile(root/name,data/name)
    shutil.copyfile(root/"logs/section-final",data/"scalar-reference")
    copies = data/"traces"
    copies.mkdir(exist_ok=True)
    for path in sorted(audit.glob("*.npz")):
        shutil.copyfile(path,copies/path.name)
    section_output()
    archive()
