"""Assess each independent comparison. All speeds are SI. No solver calls."""
from collections import defaultdict
import csv
import gzip
from pathlib import Path
from math import isfinite

archive = Path(__file__).resolve().parent/"data"
text_keys = {"run", "source", "other", "kind", "batch", "scope", "test", "group", "window", "mode"}


def rows(name):
    with gzip.open(archive/(name+".csv.gz"), "rt") as f:
        for r in csv.DictReader(f):
            for k, v in r.items():
                if v and k not in text_keys and not (k == "stage" and v in ("g", "e", "both")):
                    r[k] = float(v)
                    assert isfinite(r[k]), (name, k, v)
            yield r


def key(r):
    return r["run"], r["other"]


def bucket(name, by=key):
    result = defaultdict(list)
    for r in rows(name):
        result[by(r)].append(r)
    return result


def post_stop(sequence, event, end):
    """Check last move, first hold, first complete post-stop increment, two pairs and end."""
    indices = {int(r["index"]):r for r in sequence}
    first = int(event["first"])
    present = sorted(i for i, r in indices.items() if r["post"])
    later = present[0] if present else end
    start = 2*(later//2+1)
    checks = [later, *range(start, start+4), end]
    missing = sum(i not in indices for i in {first-1, first, *checks})
    following = [indices[i] for i in checks if i in indices]
    last, hold, post = [indices.get(i) for i in (first-1, first, later)]
    info = dict(first=first, later=later, absent=missing, row=event["stop"],
                held_bad=sum(not r["held"] or min(r["R"], r["S"]) <= 0 or r["ratio"] >= .5
                             for r in following), max_following=max((r["ratio"] for r in following), default=0))
    for k, r in zip(("last", "hold", "post", "end"), [last, hold, post, indices.get(end)]):
        if r:
            info.update({k+"_"+f:r[f] for f in ("start", "time", "R", "S", "ratio", "move",
                                                    "other_move", "growth", "net", "crosses", "missed")})
    return info


def raw_scores(r):
    """Keep independent component flags in addition to conservative trajectory screens."""
    force = max(r["peak_force"], r["force"]) < 822
    old = max(r["peak_speed"], r["speed"]) < 1.e-8
    loose = max(r["peak_mixed"], r["mixed"]) <= 1
    tight = max(r["peak_tight"], r["tight"]) <= 1
    transfer = r["support"] == 0 and max(r["full"], r["since"]) < .01 and r["origin"] < 1.e-9
    far = r["remote_unknown"] == 0 and max(r["neighbor"], r["remote"]) < .5
    others = far and r["near_other"] == r["status"] == 0
    order = bool(r["order"] and r["overlap"] > 0)
    common = force and transfer and others
    original = common and old and r["original"] == 0 and r["remainder"] < .5
    coupled = common and old and order and r["coupled"] == 0
    return dict(force=int(force), absolute=int(old), mixed=int(loose), tight=int(tight),
                transfer=int(transfer), neighbors=int(others), complete=int(far),
                order=int(order), common=int(common), original=int(original), coupled=int(coupled))


def evaluate():
    steps = {r["run"]:int(r["steps"]) for r in rows("paths")}
    events = bucket("events", lambda r:r["run"])
    linked = bucket("linked", lambda r:(r["run"], r["other"], r["row"], r["index"]))
    tips = bucket("tips")
    verdicts, downstream = [], []
    for summary in rows("scores"):
        name, ref = key(summary)
        stages = tips[name, ref]
        result = dict(run=name, other=ref, **raw_scores(summary))
        controls = []
        for event in events[name]:
            stop = [r for r in stages if r["row"] == event["stop"]]
            info = post_stop(stop, event, 2*steps[name]-1)
            controls.append(info)
            downstream.append(dict(run=name, other=ref, **info))
        missing = sum(c["absent"] for c in controls)
        following = sum(c["held_bad"] for c in controls)
        failures = covered = last_lost = disagreement = 0
        for r in stages:
            copies = linked[name, ref, r["row"], r["index"]]
            bad = r["interval"]
            if copies:
                # A linked solve traverses the entire requested span. Preserve
                # discrepancies with the probes and across refinements explicitly.
                covered += 1
                disagreement += len({s["net"] > 0 for s in copies}) > 1
                trial = max(copies, key=lambda s:s["factor"])
                last_lost += trial["missing"]
                if r["crosses"]:
                    bad = (trial["missing"] or trial["spurious"] or
                           (not r["move"] and r["R"] <= 0) or (not r["other_move"] and r["S"] <= 0))
                else:
                    bad = bad or trial["missing"] or trial["spurious"]
            failures += int(bad)
        consistent = not (failures or missing or following or disagreement)
        reliable = result["common"] and result["order"] and consistent
        result.update(absent=missing, post_bad=following, linked=covered, missing=last_lost,
                      inconsistent=disagreement, span_bad=failures, raw_bad=summary["interval"],
                      interval=int(reliable and result["absolute"]),
                      relaxed_scale=int(reliable and result["mixed"]),
                      tighter_scale=int(reliable and result["tight"]))
        verdicts.append(result)
    return verdicts, downstream


if __name__ == "__main__":
    from collect import store
    scores, holds = evaluate()
    store("decisions", scores)
    store("following", holds)
