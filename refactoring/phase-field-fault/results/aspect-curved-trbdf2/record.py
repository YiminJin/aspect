"""Package the numerical evidence. Keep the full Cartesian states and private builds in scratch."""
import csv
import gzip
from hashlib import sha256
import shutil
import sys

from clock_errors import archive, root, write


def compress(path,target):
    with gzip.GzipFile(filename=str(target),mode="wb",mtime=0,compresslevel=6) as out:
        out.write(path.read_bytes())


def combine(files,path):
    def rows():
        for f in sorted(files):
            with f.open() as stream:
                yield from csv.DictReader(stream)
    write(path,rows())


def package():
    examples = archive/"counterexample"
    examples.mkdir(exist_ok=True)
    for name,label,i in (("e32-7","split",24),("other16","refined",16)):
        for j,kind in ((i-1,"parent"),(i,"pair")):
            shutil.copyfile(root/"fe"/name/f"step{j:03}.npz",examples/f"{label}-{kind}.npz")
    folder = archive/"audit"
    folder.mkdir(exist_ok=True)
    for file in sorted((root/"audit").glob("*.csv")):
        compress(file,folder/(file.name+".gz"))
    for file in sorted((root/"audit").glob("*.npz")):
        shutil.copyfile(file,folder/file.name)
    controls = archive/"controls"
    controls.mkdir(exist_ok=True)
    for p in (root/"controls").iterdir():
        shutil.copyfile(p,controls/p.name)
    for stem in ("cost","changes","event"):
        combine((root/"fe").glob("*/"+stem+".csv"),root/(stem+".csv"))
    combine(root.glob("integral-*.csv"),root/"quadrature.csv")
    combine(root.glob("entry-*.csv"),root/"entry.csv")
    for path in sorted(root.glob("*.csv")):
        if path.stem.startswith(("entry-","integral-")):
            continue
        compress(path,archive/(path.name+".gz"))
    failures = sorted((root/"failed").glob("*.log"))+[root/"logs"/name for name in ("pivot","replays")]
    (archive/"negative.log").write_text("\n".join(p.read_text() for p in failures))
    shutil.copyfile(root/"logs/ramp",archive/"ramp.log")


def manifest():
    paths = (p for p in root.rglob("*") if p.is_file() and
             p.relative_to(root).parts[0] not in ("mpl","original","newton") and not p.is_symlink())
    with (root/"raw.sha256").open("w") as stream:
        for p in sorted(paths):
            if p.name!="raw.sha256":
                with p.open("rb") as raw:
                    h = sha256()
                    for block in iter(lambda:raw.read(2**20),b""):
                        h.update(block)
                stream.write(h.hexdigest()+"  "+str(p.relative_to(root))+"\n")
    compress(root/"raw.sha256",archive/"raw.sha256.gz")


if __name__=="__main__":
    if "--raw" in sys.argv:
        manifest()
    else:
        package()
