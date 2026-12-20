"""Independent last pass over every retained stage check and whole-step ledger."""
import sys

from fe_stream import base, read, root, tips, write
from run_receipts import physical
from signals import numbers


def certified(name, file):
    """Check receipts with the original SI limits, including the signed remainder."""
    rows = numbers(file)
    result = physical(name, rows)
    assert len(rows)%2 == 0
    for i, r in enumerate(rows):
        assert r["stage"] == i%2
        assert r["count"] in (64, 260) and r["added"] in (0, 196)
        assert r["minimum"] >= 0 and r["wall_margin"] > 0
        assert min(r["friction"], r["radiation"]) >= 0
        assert abs(r["raw"]+r["numerical"]+r["obstacle"]) < 1.e-18
        predicted = r["wall_rule"]+r["section_rule"]+r["phase_rule"]-r["obstacle"]
        assert abs(r["raw"]-predicted) < 1.e-9
        assert r["width"] == 0 if r["count"] == 64 else abs(r["width"]-.0418769071041652) < 1.e-14
        for j in tips:
            assert r[f"move{j}"] == int(r[f"inc{j}"] > 0)
        if i%2:
            assert r["dt"] == rows[i-1]["dt"] and r["time"] > rows[i-1]["time"]
    result.update(raw_error=max(abs(r["raw"]+r["numerical"]+r["obstacle"]) for r in rows),
                  stored=min(r["spring"] for r in rows), dt_min=min(r["dt"] for r in rows),
                  dt_max=max(r["dt"] for r in rows), reflected=sum(
                      r["move3689"] != r["move4086"] or r["move3768"] != r["move4007"] for r in rows))
    return result


def receipts():
    for p in sorted(base.iterdir()):
        if (p/"done.csv").exists():
            yield "path", p.name, sorted(p.glob("rows*.csv.gz"))
        elif (p/"log001.csv.gz").exists():
            yield "load", p.name, sorted(p.glob("log*.csv.gz"))
    for category in ("at", "tight"):
        for p in sorted((root/category).iterdir()):
            yield category, p.name, sorted(p.glob("rows*.csv.gz"))
    for pattern in ("*_pair_rows", "*_linked*_rows", "*_crest*_stages", "*_refined_stages", "*_halves",
                    "*_anchor_checks", "held_stages", "common_stages", "one_stages", "restart_stages", "local_stages", "stop_stages", "pilot_steps"):
        for p in sorted(root.glob(pattern+".csv.gz")):
            yield "control", p.name[:-7], [p]
    for label in ("dense", "lateral"):
        yield "control", label, sorted(root.glob(label+"_checks*.csv.gz"))
    for p in sorted(root.glob("budget_*")):
        if p.is_dir():
            yield "control", p.name, sorted(p.glob("block*.csv.gz"))


def certificate(category, name, paths):
    stats = [certified(name, path) for path in paths]
    row = dict(run=name, kind=category, blocks=len(stats))
    for k in stats[0]:
        combine = min if k.startswith("minimum") or k in ("dt_min", "stored") else max
        if k in ("stages", "reflected"):
            combine = sum
        row[k] = combine(r[k] for r in stats)
    if category == "path":
        done, = read(base/name/"done.csv")
        assert row["stages"] == 2*int(done["step"])
    if category == "load":
        assert row["blocks"] == (23 if name == "prefix" else 100)
        assert row["stages"] == 2*int(read(paths[-1])[-1]["step"])
    return row


if __name__ == "__main__":
    output = []
    for group, name, paths in receipts():
        if paths and (not sys.argv[1:] or name in sys.argv[1:]):
            record = certificate(group, name, paths)
            output.append(record)
            print(group, name, record["stages"], float(record["ratio"]), record["reflected"], flush=True)
    write(root/("audit_selected.csv" if sys.argv[1:] else "audit_all.csv"), output)
