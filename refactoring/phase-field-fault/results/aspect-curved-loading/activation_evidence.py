"""Use the unchanged 20C.6 publication and matched-interval tests on each new source."""
import sys

from adaptive_ramp import base
from fe_stream import read, root
from loading_evidence import data, store
from activation_trace import trace
from audit_archive import certified
from across import hulls, report
from intervals import save_results
from run_receipts import paths
import judgments


def samples(key, rows):
    """Mark the missing span explicitly if only its last clock was observed."""
    for r in rows:
        if key.endswith("tips") and not int(r["measured"]):
            r["gap"] = r["net"] = ""
        yield r


def comparison(sources):
    runs = ["iPlain_64a_c4"]
    for s in sources:
        refs = [s+"_"+tag+"512" for tag in "aq"]
        methods = [s+"_"+tag+"a_c4" for tag in ("32", "64")]
        runs.extend([s+"_old64a", *refs, *methods])
        save_results(s, refs, methods, "loading")
    paths(runs, "campaign")
    for key in ("paths", "events", "audits", "switches", "stage", "reversals", "extrema"):
        path = root/f"campaign_{key}.csv.gz"
        if path.exists():
            store(key, read(path))
    for key in ("scores", "peaks", "clocks", "tips"):
        rows = (r for s in sources for r in read(root/f"{s}_loading_{key}.csv.gz"))
        store(key, samples(key, rows))
    store("formation", (r for run in runs for r in read(base/run/"event.csv")))
    store("groups_active", (dict(run=run, **r) for run in runs if run.endswith("c4")
                            for r in read(base/run/"groups.csv")))
    store("boxes", (h for s in sources for h in hulls(s)))
    store("linked", (r for path in sorted(root.glob("both_*_linked[0-9].csv")) for r in read(path)))
    store("reference_links", (r for path in sorted(root.glob("reference_*_linked*.csv"))
                              if not path.name.endswith("_cost.csv") for r in read(path)))
    judgments.archive = data
    summary, holds = judgments.evaluate()
    store("verdict", summary)
    store("holds", holds)
    return runs


def across(sources):
    chosen, independent = sources
    pairs = [(s, s+"_a512", s+"_q512") for s in sources]
    for left, right in (("iPlain", chosen), (chosen, independent)):
        pairs.append((right, left+"_64a_c4", right+"_64a_c4"))
    totals = [[], [], [], []]
    for s, left, right in pairs:
        for dest, rows in zip(totals, report(s, left, right)):
            dest.extend(rows)
    for label, records in zip(("scores", "peaks", "samples", "tips"), totals):
        store("across_"+label, samples(label, records))
    store("suffix", (r for file in sorted(root.glob("*_suffix.csv")) for r in read(file)))
    store("suffix_cost", (r for file in sorted(root.glob("*_suffix_cost.csv")) for r in read(file)))


def check_costs(runs):
    checks, costs = [], []
    for name in runs:
        for p in sorted((base/name).glob("rows*.csv.gz")):
            checks.append(dict(kind="path", file=p.name, **certified(name, p)))
        folder = root/"at"/name
        for p in sorted(folder.glob("rows*.csv.gz")):
            checks.append(dict(kind="probe", file=p.name, **certified(name, p)))
        for p in sorted(folder.glob("cost*.csv")):
            rows = read(p)
            # Counters restart on a new invocation. Keep block size and total.
            costs.append(dict(run=name, block=p.name, count=len(rows), **rows[-1]))
    for p in sorted(root.glob("*_linked*_rows.csv.gz")):
        checks.append(dict(kind="linked", file=p.name, **certified(p.name, p)))
    for p in sorted(root.glob("*_suffix_stages.csv.gz")):
        checks.append(dict(kind="suffix", file=p.name, **certified(p.name, p)))
    store("physical", checks)
    store("probe_cost", costs)
    store("linked_cost", (r for p in sorted(root.glob("*_linked*_cost.csv")) for r in read(p)))


def widths(sources):
    for s in sources:
        # Separate changes in each bound from changes in the positive overlap.
        for left, right in (("32a_c4", "64a_c4"), ("64a_c4", "a512"), ("64a_c4", "q512")):
            a, b = [trace(s+"_"+n) for n in (left, right)]
            for e, f in zip(a.events(), b.events(), strict=True):
                assert e["stop"] == f["stop"]
                yield dict(run=a.name, other=b.name, row=e["stop"],
                           release=(f["r1"]-f["r0"])-(e["r1"]-e["r0"]),
                           stop=(f["s1"]-f["s0"])-(e["s1"]-e["s0"]),
                           overlap=(f["high"]-f["low"])-(e["high"]-e["low"]))


if __name__ == "__main__":
    sources = sys.argv[1:]
    runs = comparison(sources)
    across(sources)
    check_costs(runs)
    store("widths", widths(sources))
