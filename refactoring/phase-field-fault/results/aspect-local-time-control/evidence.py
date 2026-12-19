"""Reduce completed stage dumps. Run with fresh z, after the physical audits."""
import csv
import gzip
import hashlib
import io
import os
from pathlib import Path
import shutil

from comparison import comparison, data, here, read, windows

root = Path(os.environ["z"])


def save(path, rows):
    rows = list(rows)
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    if path.suffix == ".gz":
        path.write_bytes(gzip.compress(output.getvalue().encode(), mtime=0))
    else:
        path.write_text(output.getvalue())


def digest(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def manifest(file, entries):
    file.write_text("".join(f"{digest(p)}  {p.relative_to(root)}\n" for p in sorted(entries)))


def collect():
    data.mkdir(exist_ok=True)
    for name in ("fixed", "swaps", "parents", "signs", "evaluations"):
        shutil.copyfile(root/(name+".csv"), data/(name+".csv"))
    clean = root/"clean"/"A397-loose"
    for name in ("identical", "cost"):
        shutil.copyfile(clean/(name+".csv"), data/("clean-"+name+".csv"))
    for name in ("cost", "events", "bounds", "changes", "partition", "history", "markers", "tests", "trials", "phase"):
        records = []
        for case in windows:
            if name == "events" and case == "D1306":
                assert not (root/"summary"/case/"events.csv").exists()
                continue
            records.extend(read(name, root/"summary"/case))
        save(data/(name+(".csv" if name in ("cost", "events", "phase") else ".csv.gz")), records)
    save(data/"comparison.csv", comparison())

    # Keep the native stage reconstructions, including failed checks and
    # differences on noncoincident clocks. Raw displacements stay private.
    costs, failed = [], []
    native = []
    for folder in sorted((root/"audit").iterdir()):
        out = data/folder.name
        out.mkdir(exist_ok=True)
        costs.extend(read("cost", folder))
        failed.extend(dict(run=folder.name, exception=row)
                      for row in (folder/"flags.txt").read_text().splitlines())
        for path in folder.glob("*.csv"):
            if path.stem == "cost":
                continue
            if path.stem in ("gates", "clocks", "attempts", "errors", "intervals", "differences", "masks"):
                (out/(path.name+".gz")).write_bytes(gzip.compress(path.read_bytes(), mtime=0))
            else:
                shutil.copyfile(path, out/path.name)
        base = root/folder.name
        native.extend(base.glob("*.bin"))
        native.extend(base/name for name in ("work.txt", "attempts.txt", "partition.txt"))
    save(data/"native-cost.csv", costs)
    save(data/"flags.csv", failed)
    manifest(data/"native.sha256", native)
    manifest(data/"independent.sha256", (p for name in ("windows", "clean") for p in (root/name).rglob("*")
                                         if p.is_file()))
    manifest(data/"inputs.sha256", [*root.glob("bin/*"), *root.glob("case/*"),
                                   root/"CMakeCache.txt", root/"diagnostic.cc"])
    logs = data/"logs"
    logs.mkdir(exist_ok=True)
    for path in [*root.glob("logs/*"), *root.glob("failed-mpi/launcher")]:
        (logs/(path.name+".gz")).write_bytes(gzip.compress(path.read_bytes(), mtime=0))


if __name__ == "__main__":
    collect()
