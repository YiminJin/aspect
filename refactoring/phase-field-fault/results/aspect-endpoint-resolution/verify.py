"""Portable checks. The full FE reconstruction is described in RUN.md."""
import argparse
from collections import Counter
import csv
from decimal import Decimal
import gzip
import hashlib
import math
from pathlib import Path

here = Path(__file__).resolve().parent
data = here/"data"
energy = ("wall", "friction", "radiation", "bulk", "spring", "fracture")
exceptions = []


def read(key, run=None):
    file = data/(key+".csv")
    if file.exists():
        stream = file.open()
    else:
        stream = gzip.open(str(file)+".gz", "rt")
    with stream:
        return [row for row in csv.DictReader(stream) if run is None or row["run"] == run]


def check_files():
    for line in (here/"checksums.sha256").read_text().splitlines():
        expected, name = line.split("  ", 1)
        assert hashlib.sha256((here/name).read_bytes()).hexdigest() == expected, name
    with gzip.open(data/"logs/strict.status.gz") as f:
        assert int(f.read()) == 1
    for name in ("build", "original", "source", "native", "parents", "replays", "windows", "independent"):
        assert (data/(name+".sha256")).stat().st_size > 0
    old = [r for r in read("old-differences") if r["group"] != "unmatched"]
    assert sorted((r["stage"], r["quantity"], int(r["step"])) for r in old) == [
        ("end", k, j) for k in ("f", "tau") for j in range(352, 359)]
    assert all(float(r["maximum"]) > 1 and float(r["limit"]) == 1 for r in old)
    print("Preserved historical exceptions", len(old))


def check_attempts(run, summary):
    attempts = read(run+"/attempts")
    accepted = [r for r in attempts if int(r["accepted"])]
    assert len(accepted) == int(summary["accepted"])
    assert len(attempts) == int(summary["attempts"])
    assert len({int(r["step"]) for r in accepted}) == len(accepted)
    for k in ("corrections", "solves", "pairs", "failed_directions", "iterations", "polishes"):
        assert sum(int(r[k]) for r in attempts) == int(summary[k])
    assert all(float(r["phase_ratio"]) < 1 and float(r["residual"]) <= 8.e-13 for r in attempts)
    assert all(not float(r["retry"]) for r in accepted)
    gates = read(run+"/gates")
    assert len(gates) == 2*len(accepted) > 0
    extrema = read("extrema", run)
    assert {r["quantity"] for r in extrema} >= {
        "momentum", "divergence", "gauge_Pa", "ratio", "projection", "inventory", "age",
        "travel", "local", "slip_error", "law_Pa", "weak", "identity", "wall_error", "equation",
        "capacity", "transfer", "row_error", "virtual", "line_work", "ratio_age", "wall_margin",
        "min_C", "slope"}
    for item in extrema:
        name, limit = item["quantity"], float(item["limit"])
        values = [float(r[name]) for r in gates]
        assert all(map(math.isfinite, values))
        assert (max(values) if limit else min(values)) == float(item["value"])
        assert min(values) > 0 if not limit else max(values) <= limit
    masks, = read("masks", run)
    assert float(masks["largest_increment"]) < 1.e-12
    errors = read(run+"/errors")
    fields = set("time d theta V slip travel local f birth displacement A T tau pressure bulk spring fracture".split())
    ledger = {"wall", "friction", "radiation", "defect"}
    if run in ("A", "D"):
        fields.update(ledger)
    for group in ("common", "replay"):
        assert {r["quantity"] for r in errors if r["group"] == group} == fields
    assert {r["quantity"] for r in errors if r["group"] == "interval"} == ledger
    for item in errors:
        assert math.isfinite(float(item["maximum"]))
        if item["quantity"] in ("f", "tau", "T", "pressure"):
            assert float(item["limit"]) == 1.
        if item["group"] != "unmatched" and float(item["maximum"]) > float(item["limit"]):
            exceptions.append((run, item))
    for stage, gate in enumerate(gates):
        step = accepted[stage//2]
        assert step["step"] == gate["step"] and gate["stage"] == ("mid", "end")[stage%2]
        if stage%2:
            assert float(step["end"]) == float(gate["time"])
        if float(step["end"]) > 8.e-6:
            assert float(gate["wall"]) == 0.
    return attempts, accepted


def check_trajectory(run, targets, accepted, attempts):
    trajectory = read(run+"/trajectory")
    states = read("history", run)
    clocks = read(run+"/clocks")
    assert len(trajectory) == len(accepted) == len(states)-1
    assert len(clocks) == 2*len(states)
    assert float(states[0]["us"]) == 0 and float(states[-1]["us"]) == 44
    grants = {int(row["step"]) for row in trajectory if int(row["grant"])}
    assert len(grants) == 7 and len(trajectory) == targets+len(grants)
    assert len(attempts)-len(accepted) == len(grants)
    assert sum(float(r["retry"]) > 0 for r in attempts) == len(grants)
    assert int(trajectory[-1]["target"]) == targets
    free_gates = read(run+"/free-audit")
    assert len(free_gates) == len(accepted)*2
    for bound in read("extrema", run):
        key, limit = bound["quantity"], float(bound["limit"])
        if key in free_gates[0]:
            values = [float(r[key]) for r in free_gates]
            assert min(values) > 0 if not limit else max(values) <= limit
    assert len(read(run+"/restricted")) == 4*len(grants)
    assert len(read(run+"/probes")) == 4*len(grants)
    assert len(read(run+"/reference")) == len(grants)
    for r in read(run+"/reference"):
        assert 0 <= float(r["low"]) < 2.e-9 and float(r["high"]) < 0
        assert r["recovered"] == r["expected"]
    free = read(run+"/free-events")
    events = read(run+"/events")
    searches = read("brackets", run)
    assert len(events) == 2*len(grants) and len(searches) == len(grants)
    for j in grants:
        pair = [r for r in events if int(r["step"]) == j]
        assert {r["origin"] for r in pair} == {"native", "recovered"}
        tied = [r for r in free if int(r["step"]) == j]
        assert len(tied) == 4 and all(float(q["repeat"]) == 0 for q in tied)
        assert min(float(q["low"]) for q in tied) >= 0 > min(float(q["high"]) for q in tied)
        assert 0 < Decimal(tied[0]["hi"])-Decimal(tied[0]["lo"]) <= Decimal("5e-18")
        for p in pair:
            assert 0 <= float(p["low_min"]) < 2.e-9 and max(float(p["high_min"]), float(p["rejected_min"])) < 0
            assert 0 < float(p["relative"]) < 2.e-6 and p["rows"].split() == [r["row"] for r in tied]
            assert max(abs(float(p[key])) for key in ("lo_diff", "hi_diff")) < 1.e-12
        search, = [r for r in searches if int(r["step"]) == j]
        assert float(search["repeat"]) == 0 and float(search["width"]) > 0
        assert float(search["a"]) >= 0 > max(float(search["b"]), float(search["reissued_b"]))
        assert states[j]["stations"] == states[j-1]["stations"]
        assert int(states[j+1]["stations"]) > int(states[j]["stations"])
        if float(states[j]["us"]) > 36.9:
            copies = {int(r["step"]): r for r in read("parents", run)}
            for k in (j-1, j, j+1):
                assert float(copies[k]["time"]) == float(trajectory[k-1]["time"])
                assert bool(copies[k]["pending"]) == (k == j)
                assert copies[k]["target"] == trajectory[k-1]["target"]
    for j, (row, old, end) in enumerate(zip(trajectory, states, states[1:]), 1):
        assert int(row["step"]) == j and float(row["time"]) == float(accepted[j-1]["end"])
        assert float(old["us"]) < float(end["us"]) and not float(old["us"]) < 8 < float(end["us"])
        if float(old["us"]) >= 8:
            assert Decimal(end["wall"]) == Decimal(old["wall"])
        def change(k):
            return Decimal(end[k])-Decimal(old[k])
        defect = change("wall")-sum(change(k) for k in energy[1:])
        for x in (defect-change("signed"), abs(defect)-change("absolute"), defect-Decimal(row["defect"])):
            assert abs(x) < Decimal("1e-9")
    common = Counter()
    for row in clocks:
        x, y = float(row["native"]), float(row["independent"])
        assert float(row["difference"]) == x-y
        assert int(row["common"]) == int(abs(x-y) <= 4*math.ulp(max(x, y)))
        if int(row["common"]) and int(row["step"]):
            common[row["stage"]] += 1
    cumulative = read(run+"/cumulative")
    assert common["end"] == len(cumulative) >= targets
    assert common["mid"] >= targets-len(grants)
    assert [r["step"] for r in cumulative] == [
        r["step"] for r in clocks if r["stage"] == "end" and int(r["step"]) and int(r["common"])]
    for row in cumulative:
        assert all(abs(float(row[k])) <= 1.e-9 for k in (*energy, "defect"))
    if run == "A":
        old = read("old-clocks")
        assert len(old) == len(clocks)
        assert all(p["new_common"] == q["common"] for p, q in zip(old, clocks))
        assert sum(int(r["common"]) for r in old) < sum(int(r["common"]) for r in clocks)
        assert int(read(run+"/identity")[0]["step"]) > 0
    if (data/run/"recovery.csv").exists():
        restart, = read(run+"/recovery")
        parent = int(restart["step"])
        assert int(restart["slot"]) == parent % 64+1 and int(restart["values"]) > 0
        assert parent in {int(r["step"]) for r in read("parents", run)}
        assert all((int(row["step"]) <= parent) == row["segment"].endswith("-sleep") for row in attempts)
        for lost in read(run+"/discarded"):
            assert int(lost["step"]) > parent
            if lost["result"] == "solved":
                assert int(lost["equal_values"]) > 0
                pair = accepted[int(lost["step"])-1]
                assert float(pair["end"]) == float(lost["end"])
                assert int(pair["solves"]) == int(lost["solves"])
    print(run, len(trajectory), "positive pairs,", len(grants), "grants,", dict(common), "common")


def check_passage(run):
    points = read(run+"/observations")
    traces = {(r["step"], r["side"]): r for r in read("traces", run)}
    joint = [r for r in read("passage", run) if r["event"] == "joint"]
    other = [r for r in read(run+"/free-passage") if r["event"] == "joint"]
    assert len(joint) == len(other) == 12
    for item in joint:
        def match(r):
            return all(r[k] == item[k] for k in ("side", "x", "interpolated"))
        series = [p for p in points if match(p)]
        assert len(series)*2 == len(traces)
        passed = [j for j, p in enumerate(series) if
                  float(traces[p["step"], p["side"]]["s020"]) >= float(p["x"]) and
                  float(p["slip_um"]) >= .01 and float(p["travel_um"]) >= 1.]
        if passed:
            j = passed[0]
            assert j == int(item["step"]) and passed == list(range(j, len(series)))
            assert item["lower"] == series[j-1]["us"] and item["upper"] == series[j]["us"]
        else:
            assert not item["upper"] and item["lower"] == series[-1]["us"]
        ref, = [r for r in other if match(r)]
        assert item["step"] == ref["step"]
        for key in ("final_slip", "final_travel"):
            assert abs(float(item[key])-float(ref[key])) < 1.e-5
    for level in ("002", "020"):
        for side in ("-1", "1"):
            row, = [r for r in read("growth", run) if r["level"] == level and r["side"] == side]
            oracle, = [r for r in read(run+"/free-growth") if r["level"] == level and r["side"] == side]
            assert abs(float(row["excess"])-float(oracle["excess"])) < 1.e-7


def check_search():
    probes = read("bisection")
    for j in ("351", "399"):
        for source in ("independent", "ASPECT"):
            rows = [r for r in probes if r["step"] == j and r["source"] == source]
            assert len(rows) >= 3 and rows[-1]["adjacent"] == "1"
            assert min(float(r["width"]) for r in rows) <= 1.e-15
            for row in rows:
                assert float(row["a"]) >= 0 > float(row["b"])
                assert row["rows"] == rows[-1]["rows"]
                assert max(abs(float(row[k])) for k in ("repeat_a", "repeat_b")) < 1.e-12
            assert math.nextafter(float(rows[-1]["low"]), math.inf) == float(rows[-1]["high"])
    event, = [r for r in read("brackets", "A") if r["step"] == "399"]
    assert 66.93 < (float(event["low"])-43.75e-6)*1.e12 < 66.94
    assert math.nextafter(float(event["low"]), math.inf) == float(event["high"])
    for j in ("351", "399"):
        slopes = [r for r in read("inventory") if r["grant"] == j]
        assert len(slopes) >= 3 and min(float(r["error"]) for r in slopes) < 1.e-8
        for r in slopes:
            q, h = float(r["response"]), float(r["h"])
            assert abs((q-h)/(q+h)-float(r["gain"])) < 1.e-13
        radau = [float(r["f"]) for r in read("prescribed") if r["pieces"] == "Radau" and r["grant"] == j]
        assert len(radau) == 2 and abs(radau[-1]-radau[0]) < 1.e-3
    control = read("shift-A")
    assert len(control) == 24
    assert max(abs(float(r[k])) for r in control for k in ("closure_Pa", "unexplained_Pa")) < 1.e-4
    print("Clock, force decomposition, scalar derivative and continuous integration checks passed")


def check_windows(runs):
    jobs = read("independent-cost")
    parts = read("independent-partitions")
    levels = {(int(r["event"]), r["family"], int(r["n"])) for r in jobs}
    assert len(levels) == len(jobs)
    for event in (351, 399):
        for family, sizes in (("first", (1, 2, 4, 8, 16, 32, 64, 128)), ("whole", (2, 4, 8, 16, 32, 64)),
                              ("shifted", (4, 8, 16, 32, 64)), ("before", (2, 4, 8, 16, 32)),
                              ("upstream", (2, 4, 8, 16))):
            assert all((event, family, n) in levels for n in sizes)
        for family, n in (("first", 1), ("first", 2), ("first", 32), ("whole", 2), ("before", 2)):
            assert f"w{event}-{family}-{n}" in runs
        parents = {r["sha256"] for r in jobs if int(r["event"]) == event
                   and r["family"] in ("first", "whole", "shifted")}
        assert len(parents) == 1
    for family, sizes in (("incoming", (1, 2, 4, 8, 16, 32, 64, 128)), ("uniform", (32, 64, 128))):
        assert all((399, family, n) in levels for n in sizes)
    assert {"w399-upstream-2", "w399-upstream-8", "w399-incoming-1", "w399-uniform-32"} <= set(runs)
    for job in jobs:
        series = [p for p in parts if all(p[k] == job[k] for k in ("event", "family", "n"))]
        assert len(series) == int(job["step"])
        assert sum(int(p["cut"]) for p in series) == int(job["retries"])
        assert sum(int(p["grant"]) for p in series) == int(job["grants"])
        assert len(series) == int(job["targets"])+int(job["retries"])+int(job["grants"])
        assert all(float(p["dt"]) > 0 for p in series)
        assert float(series[-1]["end"]) == float(job["time"])
        if job["family"] == "first":
            n = int(job["n"])
            assert int(series[0]["added"]) == 2
            dt = (float(series[n-1]["end"])-float(job["start"]))/n
            assert max(abs(float(p["dt"])-dt) for p in series[:n]) < 2.e-20
    event_rows = read("independent-events")
    assert len(event_rows) == 4*sum(int(j["grants"]) for j in jobs)
    for j in range(0, len(event_rows), 4):
        group = event_rows[j:j+4]
        assert len({r["row"] for r in group}) == 4
        assert all(0 < float(r["relative"]) < 2.e-6 and float(r["repeat"]) == 0 for r in group)
        for source in ("", "recovered_"):
            a, b = [[float(r[source+key]) for r in group] for key in ("low", "high")]
            assert max(a)-min(a) <= 1.e-12 and max(b)-min(b) <= 1.e-12
            if not (0 <= min(a) < 2.e-9 and min(b) < 0):
                exceptions.append(("window witness", group[0]["event"], group[0]["family"],
                                   group[0]["n"], source, min(a), min(b)))
    for name in runs:
        if name in ("A", "D"):
            continue
        rows = read(name+"/intervals")
        assert rows[-1]["common"] == "1"
        assert all(float(r["dt"]) > 0 for r in rows)
        assert sum(int(r["added"]) for r in rows) == 16
        assert sum(int(r["grant"]) > 0 for r in rows) == int(any(key in name for key in ("before", "upstream", "incoming", "uniform")))
        assert len(rows) == int(runs[name]["accepted"])
        clocks = read(name+"/clocks")
        assert len(clocks) == 2*len(rows)
        for r in clocks:
            x, y = float(r["native"]), float(r["independent"])
            assert int(r["common"]) == int(abs(x-y) <= 4*math.ulp(max(x, y)))
        if any(int(r["grant"]) for r in rows):
            pair = read(name+"/events")
            assert len(pair) == 2 and {r["origin"] for r in pair} == {"native", "recovered"}
            assert pair[0]["ties"] and pair[0]["ties"] == pair[1]["ties"]
            for row in pair:
                assert 0 < float(row["relative"]) < 2.e-6
                assert 0 < float(row["search_relative"]) < 2.e-6
                assert abs(float(row["low"])-float(row["reference"])) < 1.e-12
                assert abs(float(row["high"])-float(row["reference_high"])) < 1.e-12
                a = float(row["low_min"])
                b = max(float(row[k]) for k in ("high_min", "rejected_min"))
                if not (0 <= a < 2.e-9 and b < 0):
                    flags = read("flags", name)
                    assert any("witness sign" in f["exception"] and row["origin"] in f["exception"] for f in flags)
            bracket, = read("brackets", name)
            assert float(bracket["repeat"]) == 0 and float(bracket["a"]) >= 0 > float(bracket["b"])
    for name in ("native/quotient", "coupled/quotient", "schedule-quotient"):
        assert max(abs(float(r["closure"])) for r in read(name)) < 1.e-4
    for mode in ("native", "coupled"):
        local = read(mode+"/local")
        for event, key, marks in (("351", "s231", (38, 38.125, 38.25, 38.75, 38.875, 39.25)),
                                  ("399", "s64", (43.875, 44))):
            for n in (1, 2, 32):
                times = {round(float(r["time"])*1.e6, 8) for r in local
                         if r["point"] == key and r["event"] == event and r["family"] == "first"
                         and int(r["n"]) == n}
                assert times.issuperset(marks)
    totals = read("independent-totals")
    for event, point, stop in (("351", "s231", 39.25), ("399", "s64", 44.)):
        final = [p for p in totals if p["point"] == point and p["event"] == event
                 and float(p["end"]) == stop*1.e-6]
        assert len(final) == sum(r["event"] == event for r in jobs)
        assert len({r["start"] for r in final}) == 1
        for row in final:
            dt = float(row["seconds"])
            assert abs(float(row["end"])-float(row["start"])-dt) < 1.e-20
            assert abs(float(row["slip"])-dt*float(row["rate"])) < 1.e-15
            assert abs(float(row["travel"])-dt*float(row["absolute_rate"])) < 1.e-15
            assert float(row["wall"]) == 0
            assert abs(float(row["signed"])+sum(float(row[k]) for k in energy[1:])) < 1.e-9
            assert float(row["absolute"]) >= abs(float(row["signed"]))
        for mode in ("coupled", "native"):
            series = [r for r in read(mode+"/quotient")
                      if r["first"] == f"w{event}-first-1" and r["second"] == f"w{event}-first-2"
                      and r["station"] == point[1:] and float(r["time"]) <= stop*1.e-6]
            assert len(series) == (11 if event == "351" else 2)
            assert all(float(x["dU"])*float(y["dU"]) < 0 for x, y in zip(series, series[1:]))
            for r in series:
                assert abs(float(r["df"])-sum(float(r[k]) for k in ("drive", "compliance", "inventory"))) < 1.e-4
    print("Verified", len(jobs), "independent windows and", len(runs)-2, "ASPECT windows")


def check_witnesses(run):
    restricted = read(run+"/restricted")
    assert len(restricted) == 4*len(read("brackets", run))
    for r in restricted:
        assert float(r["ratio"]) < 1 and float(r["projection"]) < 5.e-10
        assert float(r["age"]) < 1.e-13 and float(r["law_Pa"]) < 1.e-4
        assert abs(float(r["identity"])) < 1.e-9
        if r["stage"] == "end":
            assert float(r["margin"]) < 0
    full_history = run in ("A", "D")
    probes = read(run+"/probes") if full_history else restricted
    for r in probes:
        if full_history:
            assert max(float(r[k]) for k in ("momentum", "divergence")) < 1.e-13
        assert max(float(r[k]) for k in ("capacity", "transfer", "equation")) < 1.e-11
        assert float(r["slope"]) > 0 and float(r["row_error"]) < 1.e-12
        assert max(float(r[k]) for k in ("line_work", "virtual")) < 1.e-9


def check_permission():
    decisions = read("decisions")
    reactions = read("reactions")
    target = 43.75e-6
    cases = ("original", "w399-upstream-2", "w399-upstream-8", "w399-incoming-1", "w399-uniform-32")
    for name in cases:
        rows = [r for r in decisions if r["branch"] == name]
        assert len(rows) == 6
        for t in (target, 43.875*1.e-6, 44.*1.e-6):
            p, q = [r for r in rows if float(r["time"]) == t]
            assert p["solver"] == "independent" and q["solver"] == "ASPECT"
            assert abs(float(p["release"])-float(q["release"])) < 1.e-12
            for r in (p, q):
                assert int(r["added"]) == 16*int(float(r["release"]) < t)
                assert int(r["stations"]) == 176+int(r["added"])
                assert (float(r["max_C"]) > 0) == bool(int(r["added"]))
                assert float(r["s020_right"]) < 2.75 and float(r["s020_left"]) < 2.75
            assert abs(float(p["f64"])-float(q["f64"])) <= 1.
    for solver in ("independent", "ASPECT"):
        left = [r for r in reactions if r["solver"] == solver and float(r["time"]) == target]
        for name in (*cases[:3], "w399-incoming-1"):
            group = [r for r in left if r["branch"] == name]
            assert len(group) == 4 and all((float(r["residual"]) > 0) == (name == "original") for r in group)
    for r in reactions:
        assert abs(1+float(r["penalty"])+float(r["consistency"])-float(r["surface"])) < 1.e-12
        assert abs(float(r["surface"])-float(r["mechanical"])-float(r["residual"])) < 1.e-12
    tied = read("polynomial")
    for name in ("A", "D", *cases[1:]):
        assert {r["row"] for r in tied if r["run"] == name} == {"3635", "3822", "3953", "4140"}
    for r in tied:
        assert float(r["repeat"]) == 0
        assert 0 <= float(r["low"]) < 2.e-9 and float(r["high"]) < 0
        assert abs(float(r["exact"])-float(r["native"])) < 1.e-12
        assert abs(float(r["exact"])-float(r["recovered"])) < 1.e-12
        if r["row"] == "4140" and r["run"] in cases[1:]:
            assert float(r["sampled"]) > 0 > float(r["exact"])
            assert float(r["native"]) > 0 > float(r["recovered"])
            assert abs(float(r["sampled_error"])) < 1.e-17
        diff = float(r["surface_error"])-float(r["load_error"])
        assert abs(float(r["recovered_error"])-diff) < 5.e-19
    print("Checked permission across the target, both face contributions and independent polynomial moments")


def verify(evidence):
    if not __debug__:
        raise RuntimeError("Verification requires Python assertions.")
    check_files()
    runs = {r["run"]: r for r in read("cost") if r["category"] == "all"}
    assert {"A", "D"} <= set(runs)
    for run, summary in runs.items():
        attempts, accepted = check_attempts(run, summary)
        if read("brackets", run):
            check_witnesses(run)
        if run in ("A", "D"):
            check_trajectory(run, {"A": 394, "D": 1562}[run], accepted, attempts)
            check_passage(run)
    check_search()
    check_windows(runs)
    check_permission()
    if (data/"flags.csv").exists():
        exceptions.extend(read("flags"))
    print("Stage, work and coverage checks completed")
    if exceptions:
        print("Outstanding comparison failures", len(exceptions))
        for item in exceptions:
            print(item)
        if not evidence:
            raise SystemExit(1)
    elif not evidence:
        print("Strict matched-discretization checks passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", action="store_true")
    verify(parser.parse_args().evidence)
