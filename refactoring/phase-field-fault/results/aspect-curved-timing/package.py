"""Compact the local evidence without rewriting the previous stage's data."""
import csv
import gzip
import hashlib

from timing_paths import root, data

tables = """screen bridge incoming local follow ramp timing stages witnesses deeper boxes events windows
             integrals clocks reactions neighbor_exceptions tip_exceptions peaks summary cost decision half_fixed half_initial
             half_free tight_fixed tight_free marginal""".split()


def copy_table(path,name):
    with path.open("rb") as source,(data/(name+".gz")).open("wb") as target:
        target.write(gzip.compress(source.read(),compresslevel=6,mtime=0))


def combined(paths,name):
    columns = set()
    for path in paths:
        with path.open() as f:
            columns.update(csv.DictReader(f).fieldnames)
    with (root/(name+".csv")).open("w") as dst:
        writer = csv.DictWriter(dst,["collection",*sorted(columns)],lineterminator="\n")
        writer.writeheader()
        for path in paths:
            label = path.stem if path.parent.name=="audit" else path.parent.name
            with path.open() as f:
                for item in csv.DictReader(f):
                    writer.writerow(dict(collection=label,**item))
    copy_table(root/(name+".csv"),name+".csv")


def checksum(root,paths):
    for path in sorted(paths):
        with path.open("rb") as stream:
            yield hashlib.file_digest(stream,"sha256").hexdigest()+"  "+str(path.relative_to(root))+"\n"


def package():
    for key in tables:
        copy_table(root/(key+".csv"),key+".csv")
    for path in sorted(root.glob("precursor*.csv"))+sorted(root.glob("early*.csv")):
        copy_table(path,path.name)
    for p in sorted(root.glob("at_*.csv")):
        copy_table(p,p.name)
    combined(sorted((root/"audit").glob("*.csv"))+sorted(root.glob("probes/*/stages.csv")),"physical")
    combined(sorted(root.glob("fe/*/cost.csv"))+sorted(root.glob("probes/*/cost.csv")),"cost_steps")
    combined(sorted(root.glob("fe/*/changes.csv")),"changes")
    raw = [p for name in ("fe","audit","probes") for p in (root/name).rglob("*") if p.is_file()]
    (data/"raw.sha256.gz").write_bytes(gzip.compress("".join(checksum(root,raw)).encode(),mtime=0))
    print("Preserved",len(raw),"scratch hashes")


if __name__=="__main__":
    package()
