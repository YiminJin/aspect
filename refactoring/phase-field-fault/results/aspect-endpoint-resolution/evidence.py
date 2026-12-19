"""Condense the numerical records without replacing any archived comparison."""
import argparse
import gzip
from hashlib import sha256
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from integrate import here, prior, configuration, table, wide
from brackets import native_log
from checkpoints import confirm
from qualification import compare_native, cumulative_errors
from cost import attempts

historical = here.parent/"aspect-sustained-growth"


def digest(path):
    value = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            value.update(block)
    return value.hexdigest()


def manifest(base, paths, destination):
    destination.parent.mkdir(exist_ok=True, parents=True)
    with destination.open("w") as stream:
        for path in sorted(paths):
            if path.is_file() and path != destination:
                print(digest(path), "", path.relative_to(base), file=stream)


def retain(source, output, compress=False):
    output.parent.mkdir(exist_ok=True, parents=True)
    if compress:
        output.with_name(output.name+".gz").write_bytes(gzip.compress(source.read_bytes(), mtime=0))
    else:
        shutil.copyfile(source, output)


def old_clocks(root):
    """Use original floating stage times, including the midpoint rounding."""
    ref = prior.reference(prior.cases["A"])
    clocks = table(root/"audit/A/clocks.csv")
    rows = []
    for j in range(len(clocks)//2):
        with np.load(ref/(f"step{j:04d}.npz" if j else "start.npz")) as record:
            for i, key in enumerate(("mid", "end")):
                current = clocks[2*j+i]
                assert int(current["step"]) == j and current["stage"] == key
                t = record[key[0]+"time"].item()
                rows.append(dict(step=j, stage=key, native=current["native"], independent=t,
                                 common=int(prior.common(wide(current["native"]), t)),
                                 new_common=current["common"]))
    return rows


def audit(root, data):
    costs, searches, saved, extrema, masks, flags = [], [], [], [], [], []
    gates = dict(prior.bounds, equation=1.e-11, capacity=1.e-11, transfer=1.e-11, row_error=1.e-12,
                 virtual=1.e-9, line_work=1.e-9, ratio_age=.43, wall_margin=0, min_C=0, slope=0)
    for folder in sorted((root/"audit").iterdir()):
        run = folder.name
        if run == "original-A":
            continue
        destination = data/run
        main = run in ("A", "D")
        for name in ("attempts", "intervals", "recovery", "discarded", "trajectory", "errors", "differences", "clocks",
                     "gates", "events", "masks", "probes", "reference", "restricted", "identity"):
            file = folder/(name+".csv")
            if file.exists():
                retain(file, destination/file.name, name in ("attempts", "trajectory", "gates", "clocks",
                                                           "intervals", "cumulative"))
        rows = table(folder/"gates.csv")
        for key, limit in gates.items():
            worst = (max if limit else min)(rows, key=lambda r: wide(r[key]))
            extrema.append(dict(run=run, quantity=key, value=worst[key], limit=limit,
                                step=worst["step"], stage=worst["stage"], time=worst["time"]))
        costs.extend(table(folder/"cost.csv"))
        for line in (folder/"flags.txt").read_text().splitlines():
            flags.append(dict(run=run, exception=line))
        contacts = table(folder/"masks.csv") if (folder/"masks.csv").exists() else []
        max_change = max((abs(wide(r[k])) for r in contacts for k in ("increment", "prior")), default=0)
        masks.append(dict(run=run, rows=len(contacts), largest_increment=max_change))
        for suffix in ("", ".validate"):
            retain(root/"logs"/(run+suffix), data/"logs"/(run+suffix), True)
        if (folder/"events.csv").exists():
            for row in table(folder/"events.csv"):
                if row["origin"] == "native":
                    step = int(row["step"])
                    log = root/"logs"/run
                    if (folder/"recovery.csv").exists() and step <= int(table(folder/"recovery.csv")[0]["step"]):
                        log = root/(run+"-sleep")/"log.txt"
                    searches.append(dict(run=run, **native_log(log, step)))
        if not main:
            continue
        # Preserve the initial exports, then recompute at precisely the
        # common clocks classified in memory on the unrounded stage times.
        previous = table(folder/"cumulative.csv")
        rows = list(cumulative_errors(table(folder/"trajectory.csv"),
                                      table(root/"ref"/run/"audit.csv")[1::2], table(folder/"clocks.csv")))
        by_step = {r["step"]: r for r in rows}
        for row in previous:
            if row["step"] in by_step:
                assert all(wide(v) == wide(by_step[row["step"]][k]) for k, v in row.items())
        if len(rows) != len(previous):
            retain(folder/"cumulative.csv", destination/"initial-cumulative.csv", True)
        prior.save(destination/"cumulative.csv", rows)
        targets = list(configuration(run).targets())
        for parent in sorted((root/"parents"/run).iterdir()):
            j = int(parent.name)
            saved.append(dict(run=run, **confirm(parent, root/run/f"step{j:04d}.bin", targets, j)))
        for kind in ("audit", "cost", "events", "probes"):
            file = root/"ref"/run/(kind+".csv")
            retain(file, destination/("free-"+file.name), kind == "audit")
        last = int((root/run/"restart/last_good_checkpoint.txt").read_text())
        cp = root/run/"restart"/f"{last:02d}"
        step = int((cp/"metadata.txt").read_text().split()[3])-1
        info = confirm(cp, root/run/f"step{step:04d}.bin", targets, step)
        print(run, "last recoverable checkpoint", info)
        if not any(int(row["step"]) == step and row["run"] == run for row in saved):
            saved.append(dict(run=run, **info))
    for file, rows in (("cost", costs), ("brackets", searches), ("parents", saved), ("extrema", extrema),
                       ("masks", masks), ("flags", flags), ("old-clocks", old_clocks(root))):
        prior.save(data/(file+".csv"), rows)
    for filename in ("errors", "differences"):
        rows = [r for r in table(historical/"data"/(filename+".csv")) if r["run"] == "A"]
        prior.save(data/("old-"+filename+".csv"), rows)


def observations(root, data):
    for name in ("history", "traces", "passage", "energy", "growth"):
        work = [r for r in table(historical/"data"/(name+".csv")) if r["run"] in ("B", "C")]
        for run in ("A", "D"):
            work.extend(table(root/"observations"/run/(name+".csv")))
        prior.save(data/(name+".csv"), work)
    for run in ("A", "D"):
        src = root/"observations"/run
        ref = src.with_name(run+"-ref")
        retain(src/"observations.csv", data/run/"observations.csv", True)
        for name in ("passage", "growth", "energy", "traces", "history"):
            retain(ref/(name+".csv"), data/run/("free-"+name+".csv"), name in ("traces", "history"))
    for key in ("local", "fields", "changes", "quotient"):
        for label in ("coupled", "native"):
            retain(root/"checks"/label/(key+".csv"), data/label/(key+".csv"), True)
        retain(root/"checks"/("schedule-"+key+".csv"), data/("schedule-"+key+".csv"), True)
    for key in ("inventory", "prescribed", "shift-A", "bisection", "decisions", "reactions", "polynomial",
                "independent-events", "independent-cost",
                "independent-partitions", "independent-totals"):
        name = key+".csv"
        retain(root/"checks"/name, data/name, key in ("independent-partitions", "independent-totals"))


def archive(root, original, data):
    # Tar and per-file manifests for the complete native runs are made
    # separately with the 20B archive writer, after process termination.
    manifest(root, (root/"native").rglob("*"), data/"native.sha256")
    manifest(root, (root/"parents").rglob("*"), data/"parents.sha256")
    manifest(root, (root/"ref").rglob("*"), data/"independent.sha256")
    manifest(root, (root/"windows").rglob("*"), data/"windows.sha256")
    manifest(root, (f for p in root.glob("w*-*-*") for f in p.rglob("*")), data/"replays.sha256")
    manifest(original, [original/"build/aspect", original/"case/libfinite_seed.release.so",
                        original/"case/seed.prm", original/"case/hold.prm"], data/"original.sha256")
    manifest(root, [root/"cap/libwindow_partition.release.so", *(root/"case").glob("*")], data/"build.sha256")
    for name in ("baseline", "strict", "strict.status", "evidence", "Acorners", "Dcorners",
                 "cap-build", "refA", "refD", "original-A", "Aparents", "shift-A", "scalar"):
        retain(root/"logs"/name, data/"logs"/name, True)
    manifest(root, (root/"logs").glob("reference-w*"), data/"window-logs.sha256")
    if (root/"D-sleep").exists():
        manifest(root, (root/"D-sleep").rglob("*"), data/"interruption.sha256")
        retain(root/"D-sleep/log.txt", data/"logs/D-original-internal", True)
        for name in ("D-sleep", "D-sleep.validate", "interrupted-audit", "parents-watch"):
            retain(root/"logs"/name, data/"logs"/name, True)
    source = subprocess.check_output(["git", "ls-files", "source", "include/aspect",
                                      "benchmarks/growing_fault/finite_seed"], text=True)
    manifest(Path.cwd(), (Path.cwd()/name for name in source.splitlines()), data/"source.sha256")
    for log in ("check-A", "check-D", "A-parents.csv", "D-parents.csv", "native-A", "native-D",
                "check-w399-upstream-2", "check-w399-upstream-8", "retire"):
        if (root/"logs"/log).exists():
            retain(root/"logs"/log, data/"logs"/log, True)
    # The first upstream-2 capture has an empty launcher log. Verify the
    # repeated stages and retain the original in-process timer and solves.
    previous = root/"untimed"
    if previous.exists():
        case = "w399-upstream-2"
        manifest(root, previous.rglob("*"), data/"untimed.sha256")
        counts = compare_native(previous/case, root/case)
        prior.save(data/"duplicate.csv", [counts])
        retain(previous/case/"log.txt", data/"logs"/"untimed", True)
        with TemporaryDirectory() as tmp:
            retain(previous/case/"log.txt", Path(tmp)/"logs"/case)
            other = list(attempts(Path(tmp), previous, case))
        prior.save(data/"other-attempts.csv", other)
    if (root/"logs/retire").exists():
        with (data/"retired.sha256").open("w") as out:
            for line in (root/"logs/retire").read_text().splitlines():
                if line.startswith("Verified "):
                    _, name, _, _, checksum = line.split()
                    print(checksum, "", "build-archives/"+name+".tar.zst", file=out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("original", type=Path)
    args = parser.parse_args()
    out = here/"data"
    out.mkdir(exist_ok=True)
    audit(args.root, out)
    observations(args.root, out)
    archive(args.root, args.original, out)
