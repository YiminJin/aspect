"""Reduce the streamed receipts into a portable set of exact comparison tables."""
import csv
import gzip
from hashlib import file_digest
from io import TextIOWrapper
from pathlib import Path
import sys

import numpy as np

from fe_stream import base, data, read, root, wide
from run_receipts import paths
from signals import clocks

archive = Path(__file__).resolve().parent/"data"
ramps = ["r16", "r32", "r64", "grade", "offset", "i128", "i256", "i512"]
comparisons = ["r16-r32", "r32-r64", "r64-i128", "i128-i256", "i256-i512", "i128-i512",
               "grade-offset", "grade-r64", "offset-r64"]
sources = ["pending", "r8", "i256", "i512"]


def store(key, rows):
    rows = list(rows)
    fields = sorted({name for r in rows for name in r})
    assert fields, key
    file = archive/(key+".csv.gz")
    with gzip.GzipFile(file, "wb", mtime=0) as raw, TextIOWrapper(raw, encoding="utf-8") as stream:
        output = csv.DictWriter(stream, fields, lineterminator="\n")
        output.writeheader()
        output.writerows(rows)
    print(key, len(rows), file.stat().st_size, flush=True)


def select(row, names):
    return {k:row[k] for k in names.split()}


def tables(files):
    for path in files:
        yield from read(path)


def clock_conversions():
    """Record exactly where reading a binary64 timestamp through long double changes it."""
    for kind, pattern in (("loading", "fe/*/log*.csv.gz"), ("path", "fe/*/rows*.csv.gz"),
                          ("probe", "at/*/rows*.csv.gz"), ("tight", "tight/*/rows*.csv.gz")):
        for path in sorted(root.glob(pattern)):
            if kind == "path" and not (path.parent/"done.csv").exists():
                continue
            for i, r in enumerate(read(path)):
                actual = float(r["time"])
                previous = float(wide(r["time"]))
                if previous != actual:
                    yield dict(kind=kind, run=path.parent.name, index=i, stage=r["stage"],
                               time=actual, previous=previous, delta=previous-actual)


def controlling_rates():
    """Compare the native extended-precision rate leaders before rounding the key histories."""
    for knot in range(1, 101):
        a, b = (read(base/name/f"log{knot:03}.csv.gz") for name in ("i256", "i512"))
        p, q = clocks(*(np.array([float(r["time"]) for r in seq]) for seq in (a, b)))
        for i, j in zip(p, q):
            left, right = a[i], b[j]
            yield dict(knot=knot, time=left["time"], stage=left["stage"], peer_stage=right["stage"],
                       dominant=left["dominant"], other_dominant=right["dominant"],
                       rate=left["max_rate"], other_rate=right["max_rate"],
                       symmetry=left["paired"], other_symmetry=right["paired"])


def load():
    store("old", read(root/"old_peaks.csv"))
    store("pilot", read(root/"embed.csv"))
    store("allocation", read(root/"pilot_cost.csv"))
    store("budget", read(root/"rate_budget.csv.gz"))
    if (root/"budget_points.csv.gz").exists():
        for label in ("budget_grid", "budget_points"):
            store(label, read(root/f"{label}.csv.gz"))
        store("budget_cost", tables(sorted(root.glob("budget_*/cost*.csv"))))
    store("load_rows", read(root/"loading_rows.csv.gz"))
    store("load_controlling", controlling_rates())
    store("held_comparison", read(root/"held_comparison.csv.gz"))
    store("held_cost", read(root/"held_cost.csv"))
    store("common_cost", read(root/"common_cost.csv"))
    store("common_suffix", read(root/"common_suffix.csv.gz"))
    for label in ("cost", "switches", "comparisons"):
        store("one_"+label, read(root/("one_"+label+".csv.gz")))
    store("one_restart", read(root/"restart_cost.csv"))
    for key in ("signals", "changes", "peaks"):
        store("load_"+key, tables(root/f"{run}_{key}.csv.gz" for run in ramps))
    costs = "run knot time step attempts factors evaluations elapsed assembly factor backsolve audit io KiB"
    costs += " distance signed local bulk spring fracture"
    store("load_cost", (select(row, costs) for s in ramps for row in read(root/f"{s}_cost.csv.gz")))
    for key in ("digest", "extrema", "split"):
        files = sorted(p for p in root.glob("*-*_"+key+".csv.gz") if not p.name.startswith("r16-r32-partial"))
        store("load_"+key, tables(files))
    signals = "run other knot stage peer_stage time dt dt2 common force force_key speed speed_key theta"
    signals += " mixed mixed_key tight tight_key nslow slow opposite status first_mismatch reaction_sign"
    signals += " positive damage reaction limiting peer peak_change slip travel"
    store("load_samples", (select(r, signals) for pair in comparisons
                           for r in read(root/(pair+"_samples.csv.gz"))))
    for label in ("dense", "lateral"):
        store(label, tables(sorted(root.glob(label+"_differences*.csv.gz"))))
    store("anchors", tables(sorted(root.glob("*-*_"+"anchor.csv"))))
    for key, ending in (("local", "samples.csv.gz"), ("local_cost", "cost.csv"),
                        ("local_switches", "switches.csv")):
        store(key, read(root/("local_"+ending)))


def same_steps(folder):
    """Substitution check. A smaller horizon only changes an accepted early warning."""
    for record in read(folder/"groups.csv"):
        result = dict(record, run=folder.name)
        if record.get("tau") and record["mode"] in ("warned", "bounded"):
            stops = [r for r in read(folder/"events.csv")
                     if int(r["depth"]) == 4 and float(record["start"]) <= float(r["start"]) < float(record["end"])
                     and (int(r["incoming"]) or int(r["internal"])) and not int(r["last"])]
            spacing = min(float(r["end"])-float(r["start"]) for r in stops)/int(record["factor"])
            horizon = float(record["tau"])/spacing
            result.update(width=spacing, relative=horizon, within=int(horizon <= 1.5))
            if record["mode"] == "bounded":
                assert horizon <= 1.5 and float(record["spacing"]) == spacing
            repeated = folder.with_name(folder.name.replace("_p4", "_c4"))
            if repeated != folder and (repeated/"done.csv").exists():
                def signature(path):
                    for item in sorted(path.glob("block*.npz")):
                        with np.load(item) as saved:
                            yield from saved["x"]
                equal = np.array_equal(list(signature(folder)), list(signature(repeated)))
                assert equal == (horizon <= 1.5)
                result.update(repeated=1, equal=int(equal))
        yield result


def controls():
    # Re-evaluate the historical comparison on the original internal clock
    # against both of its archived reference placements.
    reactions = read(data/"reactions.csv.gz")
    old_pairs, controls = [], []
    for source, tag in (("pending", "e64-4"), ("r8", "u64-4")):
        for trial in read(root/f"{source}_pair.csv"):
            for ref in ("a256", "v256"):
                other = source+"_"+ref
                def reference(clock):
                    r, = [r for r in reactions if r["run"] == source+"_"+tag and r["other"] == other
                          and r["row"] == trial["row"] and float(r["time"]) == float(trial[clock])]
                    return float(r["other_margin"])
                row = dict(trial, other=other)
                for clock, field in (("g", "Rg"), ("end", "Re")):
                    s, r = reference(clock), float(trial[field])
                    row["ref_"+clock] = s
                    if min(s, r) > 0 and not (clock == "g" and trial["n"] == "1" and source == "pending"):
                        row["ratio_"+clock] = abs(r-s)/min(r, s)
                old_pairs.append(row)
        controls.extend(read(root/f"{source}_old64a_trials.csv.gz"))
    store("pairs", old_pairs)
    store("halves", controls)
    store("warnings", tables(sorted(root.glob("*_trigger.csv.gz"))))
    store("linked", (dict(r, batch=p.name.split("_")[0]) for p in sorted(root.glob("*_linked[0-9].csv"))
                     for r in read(p)))
    store("crest", tables(sorted(root.glob("*_crest*x*.csv"))))
    store("refined", tables(sorted(root.glob("*_refined.csv"))))
    store("refined_changes", tables(sorted(root.glob("*_refined_changes.csv"))))
    if (root/"stop_replay.csv").is_file():
        store("stop", read(root/"stop_replay.csv"))


def activation():
    paths(["i128_old64a", "i128_64a_c4"], "i128_test")
    for kind, keys in (("test", ("paths", "events", "switches", "audits", "stage", "extrema", "reversals")),
                       ("test", ("scores", "tips", "clocks", "peaks")),
                       ("across", ("scores", "tips", "clocks", "peaks"))):
        for key in keys:
            files = sorted(root.glob("*_"+kind+"_"+key+".csv.gz"))
            name = ("" if kind == "test" else "across_")+key
            rows = tables(files)
            if key == "stage":
                fields = "run time stage index dt count depth peak key ratio slip age distance local signed"
                fields += " external friction radiation numerical obstacle raw inc3689 inc4086"
                store(name, (select(r, fields) for r in rows))
            elif key == "extrema":
                store(name, (r for r in rows if r["run"].split("_", 1)[1] in
                             ("64a_c4", "128a_c4", "old64a", "a512", "q512", "64x_c4")))
            elif key == "tips":
                # Keep the unobserved-start flag and an empty field instead of a NaN.
                def finite(entries):
                    for r in entries:
                        if not int(r["measured"]):
                            r["gap"] = r["net"] = ""
                        yield r
                store(name, finite(rows))
            else:
                store(name, rows)
    store("boxes", tables(root/f"{s}_boxes.csv" for s in sources))
    store("tighter", tables(root/f"{s}_tighter.csv.gz" for s in sources))
    store("formation", tables(sorted(base.glob("*/event.csv"))))
    groups = sorted(p.parent for p in base.glob("*/groups.csv"))
    store("groups", (r for folder in groups for r in same_steps(folder)))
    store("monitors", (dict(r, run=p.parent.name) for p in sorted(base.glob("*/monitor.csv.gz")) for r in read(p)))
    if (base/"r8_a512/resume.csv").exists():
        store("recovery", read(base/"r8_a512/resume.csv"))


def receipts():
    store("physical", read(root/"audit_all.csv"))
    store("clock_conversions", clock_conversions())
    # Cost fields accumulate per independent numerical invocation.
    costs = []
    for group in ("at", "tight", "rows"):
        for folder in sorted((root/group).iterdir()):
            last, batch = 0, 0
            for p in sorted(folder.glob("cost*.csv")):
                for row in read(p):
                    if int(row["attempts"]) <= last and group != "rows":
                        batch += 1
                    costs.append(dict(row, group=group, run=folder.name, batch=batch))
                    last = int(row["attempts"])
    for label in ("dense", "lateral"):
        for p in sorted(root.glob(label+"_cost*.csv")):
            costs.append(dict(read(p)[-1], group="loading", run=label, batch=0))
    for p in sorted(root.glob("*_linked*_cost.csv")):
        costs.append(dict(read(p)[-1], group="linked", batch=p.name.split("_")[0]))
    for p in sorted(root.glob("*_anchor.csv")):
        costs.append(dict(read(p)[-1], group="anchor", batch=0))
    store("auxiliary", costs)
    store("reassembly", (dict(r, extra=int(p.stem == "cost_extra"))
                         for p in sorted((root/"rows").glob("*/cost*.csv")) for r in read(p)))


def manifest():
    def entries():
        for p in sorted(root.rglob("*")):
            if not p.is_file() or p.suffix not in (".gz", ".csv", ".npz"):
                continue
            name = p.relative_to(root)
            if name.parts[0] in ("review", "mpl"):
                continue
            with p.open("rb") as f:
                yield dict(path=str(name), bytes=p.stat().st_size, sha256=file_digest(f, "sha256").hexdigest())
    store("scratch", entries())


if __name__ == "__main__":
    for op in sys.argv[1:] or ["load", "controls", "activation", "receipts", "manifest"]:
        dict(load=load, controls=controls, activation=activation, receipts=receipts, manifest=manifest)[op]()
