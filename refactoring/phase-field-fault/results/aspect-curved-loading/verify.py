"""Check archived observations with Python and NumPy, without loading the FE solver."""
from collections import defaultdict
import csv
import gzip
from hashlib import file_digest
from math import isfinite
from pathlib import Path
import sys

import numpy as np

if not __debug__:
    raise RuntimeError("Enable assertions")
here = Path(__file__).resolve().parent
data = here/"data"
sys.path.insert(0, str(here.parent/"aspect-curved-overnight"))
sys.path.insert(0, str(here.parent/"aspect-curved-entry"))
import judgments
from entry_limits import limits

judgments.archive = data


def hashes():
    seen = set()
    for line in (here/"checksums.sha256").read_text().splitlines():
        digest, file = line.split("  ", 1)
        with (here/file).open("rb") as stream:
            assert file_digest(stream, "sha256").hexdigest() == digest, file
        seen.add(file)
    assert seen == {str(p.relative_to(here)) for p in here.rglob("*") if p.is_file()
                    and p.name != "checksums.sha256" and "__pycache__" not in p.parts}


def rows(file):
    with gzip.open(data/f"{file}.csv.gz", "rt") as stream:
        for row in csv.DictReader(stream):
            for k, v in row.items():
                try:
                    number = float(v)
                except ValueError:
                    continue
                assert isfinite(number), (file, k)
                row[k] = number
            yield row


def group(file, *keys):
    result = defaultdict(list)
    for r in rows(file):
        result[tuple(r[key] for key in keys)].append(r)
    return result


def physical():
    total, maximum = 0, 0.
    for name in ("control_audit", "missed_audit", "alias_audit", "history_audit", "prefix_audit", "audit", "observations", "physical"):
        for r in rows(name):
            for key in ("phase", "ratio", "projection", "momentum", "divergence", "gauge", "age",
                        "slip", "travel", "variation", "law", "equation", "weak", "wall",
                        "inventory", "identity"):
                assert 0 <= r[key] < limits[key], (name, r["run"], key)
            assert r["wall_probe"] < 1.e-9 and r["raw_error"] < 1.e-18
            assert r["bdf_U"] < 1.e-15 and r["bdf_age"] < 1.e-13
            assert 0 < r["dt_min"] <= r["dt_max"] and r["excursion"] <= .43
            assert min(r["minimum_min_C"], r["minimum_slope"], r["minimum_wall_margin"]) > 0
            assert min(r["minimum_friction"], r["minimum_radiation"], r["minimum_minimum"]) >= 0
            total += int(r["stages"])
            maximum = max(maximum, r["ratio"])
    assert total == cost(), total
    print("Verified stages and worst physical KKT usage", total, maximum)


def cost():
    """Sum end-of-invocation counters once, including unsuccessful attempts."""
    groups = {}
    for file in ("control_work", "prefix_cost", "observation_cost", "missed_cost",
                 "history_cost", "paths", "linked_cost", "suffix_cost"):
        groups[file] = list(rows(file))
    groups["alias_cost"] = [v[-1] for v in group("alias_cost", "batch").values()]
    for file, field in (("cost", "solves"), ("probe_cost", "count")):
        final = []
        for blocks in group(file, "run").values():
            previous = None
            for r in blocks:
                if previous and r["attempts"] == r[field]:
                    final.append(previous)
                    previous = None
                assert r["attempts"] == (previous["attempts"] if previous else 0)+r[field]
                previous = r
            final.append(previous)
        groups[file] = final
    totals = [r for records in groups.values() for r in records]
    pairs = int(sum(r["attempts"] for r in totals))
    discarded = int(sum(r["retry"] for r in groups["paths"]))
    print("Measured pairs, factors, summed worker seconds and peak process KiB", pairs,
          int(sum(r["factors"] for r in totals)), round(sum(r["elapsed"] for r in totals), 2),
          int(max(r["KiB"] for r in totals)))
    return 2*(pairs-discarded)


def controls():
    assert [r["count"] for r in rows("groups")] == [3, 19, 5, 13, 4]
    for (pieces,), series in group("tail", "pieces").items():
        assert len(series) == 97
        assert all(r["time"] < s["time"] for r, s in zip(series, series[1:]))
        assert (max(r["mixed"] for r in series) > 1) == (pieces == 1)
    retries = {(r["first"], r["second"]):r["mixed"] for r in rows("retry")}
    assert abs(retries[2, 1]-.714) < .001 and abs(retries[1, 2]-8.143) < .001
    isolated = {r["other"]:r for r in rows("control_pairs") if r["run"] == "isolated"}
    assert isolated["delayed"]["mixed"] == isolated["delayed"]["force"] == 0
    assert all(isolated[k]["mixed"] < .14 for k in ("compactAligned", "compactShift"))
    missed = list(rows("missed_samples"))
    assert max(r["mixed"] for r in missed if r["run"] == "aligned") < .001
    assert max(r["mixed"] for r in missed if r["run"] == "whole") > 35


def trees():
    costs = group("cost", "run", "knot")
    stages = group("stages", "run", "knot")
    pairs = {}
    with np.load(data/"paired.npz") as p:
        for (run, label, index), sample in zip(p["trial"], p["force_rate"], strict=True):
            pairs[run, int(label), int(index)] = sample
    assert pairs
    for key, table in group("trials", "run", "knot").items():
        cost, = costs.pop(key)
        receipts = stages.pop(key)
        assert cost["solves"] == len(table) == len(receipts)//2
        parent = kept = 0
        for j, r in enumerate(table, 1):
            assert j == r["index"] and 0 <= r["parent"] < j
            g, e = receipts[2*j-2:2*j]
            assert g["stage"] == 0 and e["stage"] == 1 and e["time"] == r["end"]
            assert r["start"] < g["time"] < r["end"] and g["dt"] == e["dt"]
            if r["parent"]:
                assert r["start"] == table[int(r["parent"])-1]["end"]
            if r["accepted"]:
                assert r["parent"] == parent
                parent, kept = j, kept+1
            if r.get("reason") == "shadow":
                assert r["accepted"] == 1
            if r.get("score", "") == "" or key[0] not in ("iAll", "iScreen"):
                continue
            sample = pairs.pop((*key, j))
            assert sample.shape == (2, 2, 64)
            traction, rate = abs(sample[0]-sample[1])
            assert r["speed"] == rate.max() and r["force"] == traction.max()
            for name, eps in (("mixed", 1.e-4), ("tight", 1.e-5)):
                values = rate/(1.e-8+eps*abs(sample[:, 1]).max(axis=0))
                assert r[name] == values.max() and r[name+"_key"] == 1154+values.argmax()
            assert r["score"] == max(r["mixed"], r["force"]/822)
            left, right = (table[int(r[k])-1] for k in ("left", "right"))
            assert left["parent"] == r["parent"] and right["parent"] == left["index"]
            assert r["end"] == right["end"] and left["end"] == (r["start"]+r["end"])/2
            if r["reason"] != "shadow" and r["score"] > .25:
                assert r["accepted"] == left["accepted"] == right["accepted"] == 0
                assert r["depth"] < 10
        assert kept == cost["kept"] and table[parent-1]["end"] == cost["time"]
    assert not costs and not stages and not pairs
    screen = [r for r in rows("screening") if r["run"] == "iScreen" and r["miss"]]
    assert max(r["score"] for r in screen) > 28
    print("Screen missed safety and target", len(screen), sum(r["score"] > 1 for r in screen))


def loading():
    incoming = list(rows("incoming"))
    assert len(incoming) == 81 and incoming[-1]["mixed"] < .01
    failed = False
    for test in ("window", "resolved", "continued"):
        pairs = group(test+"_matched", "run", "other")
        costs = group("cost", "run", "knot")
        for (run, other), samples in pairs.items():
            if run in ("iAll", "iScreen", "iPlain"):
                expected = range(87, 101) if test == "continued" else range(82, 87)
                assert len(samples) == 2*sum(costs[run, k][0]["kept"] for k in expected)
                assert all(r["stage"] == i%2 for i, r in enumerate(samples))
            assert all(r["time"] < s["time"] for r, s in zip(samples, samples[1:]))
            assert all(r["new_V"] == 0 and r["new_f"] == 0 for r in samples)
            worst = max(samples, key=lambda r:r["mixed"])
            force = max(s["force"] for s in samples)
            if run == "iAll":
                failed |= worst["mixed"] > 1 or force >= 822
                print(test, run, other, "mixed, time, key, max Pa", worst["mixed"],
                      worst["time"], int(worst["mixed_key"]), force)
            if test == "continued":
                assert samples[-1]["time"] == 5.71875e-6
    first = [r for r in rows("alias_samples") if r["index"] == 0 and r["pieces"] >= 128]
    assert len(first) == 8 and min(r["mixed"] for r in first) > 1
    history = list(rows("history_samples"))
    assert len(history) == 4
    for r in history:
        assert abs(r["native"]-r["history"]-r["first"]-r["last"]) < 1.e-18
        assert r["mixed"] > 1 and abs(r["history"]) > 10*max(abs(r["first"]), abs(r["last"]))
    for r in rows("local"):
        assert abs(r["rate"]-r["control"]-r["local"]-r["incoming"]) < 1.e-14
    return not failed


def activation():
    paths = {r["run"]:r for r in rows("paths")}
    assert all(r["end"] == 5.75e-6 and r["steps"]+r["retry"] == r["attempts"]
               and r["keys"] == 260 and r["birth"] == 196 for r in paths.values())
    assert len(list(rows("formation"))) == len(paths)
    for r in rows("formation"):
        assert 0 < r["width"] < 2.e-6 and r["count"] == 196
        assert r["spread"] < r["low"] < 2.e-9 and r["high"] < 0
        assert r["entry"] < r["high_time"]
    for r in rows("groups_active"):
        assert r["mode"] == "bounded" and r["factor"] == 4
    assert len(list(rows("linked"))) == 400
    for r in rows("linked"):
        assert r["last"] >= r["first"] and r["net"] >= 0
        assert r["missing"] == int(r["net"] > 0 and r["growth"] == 0)
    for r in rows("suffix"):
        assert (r["growth"] > 0) == (r["net"] > 0)
        if not r["growth"]:
            assert min(r["R"], r["S"]) > 0 and r["ratio"] < .5
    linked = group("reference_links", "run", "other", "factor")
    assert len(linked) == 16
    for key, rs in linked.items():
        run, other, level = key
        assert level in (8, 16) and run.split("_")[0] == other.split("_")[0]
        assert {r["row"] for r in rs if r["missing"]} == ({3689, 4086} if run.endswith("q512") else set())
    for (run,), events in group("events", "run").items():
        assert {e["stop"] for e in events} == {3689, 4086}
        assert len(events) == 2 and paths[run]["others"] == 0
        for e in events:
            assert e["valid"]
            if run.endswith("_old64a"):
                # The depth-four reference pilot fails the strict overlap test.
                assert e["low"] == 0
            else:
                assert e["low"] > 0
            assert abs(e["s0"]-e["r1"]-e["low"]) < 1.e-20
    verdict, holds = judgments.evaluate()
    for records, file in ((verdict, "verdict"), (holds, "holds")):
        for r, saved in zip(records, rows(file), strict=True):
            assert r == saved, (r, saved)
    assert len(verdict) == 8 and len(holds) == 16
    assert all(not r["missing"] and r["interval"] and not r["original"] and not r["coupled"]
               for r in verdict)
    assert all(r["release"] < 0 and r["stop"] < 0 for r in rows("widths"))
    flags = ("original", "coupled", "interval", "relaxed_scale")
    print("Activation", len(verdict), "comparisons", {k:sum(v[k] for v in verdict) for k in flags})
    return {k:all(v[k] for v in verdict if v["run"].endswith("64a_c4")) for k in flags}


if __name__ == "__main__":
    hashes()
    physical()
    controls()
    trees()
    ramp = loading()
    tests = activation()
    tests["loading"] = ramp
    if set(sys.argv[1:]) - {"--strict-"+k for k in tests}:
        raise SystemExit("Unknown check")
    for k, passed in tests.items():
        if "--strict-"+k in sys.argv and not passed:
            raise SystemExit(f"Stage 20C.7 qualification failed under the {k} test.")
