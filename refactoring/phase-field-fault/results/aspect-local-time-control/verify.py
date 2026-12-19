"""Check archived coverage, physical bounds, controller decisions and prospective gates."""
import argparse
from collections import defaultdict
import gzip
import hashlib
import math

from comparison import comparison, data, focus, grouped, here, peak, read, uniform, windows, worst

original = "A397-w399-incoming-1-release"
controls = ("A397-1-interior", "D1558-1-interior")
historical = tuple("A397-w399-"+part+"-interior"
                   for part in ("upstream-2", "upstream-8", "uniform-32", "incoming-1"))
bounds = dict(momentum=1.e-13, divergence=1.e-13, gauge_Pa=1.e-5, ratio=1., projection=5.e-10,
              inventory=1.e-15, age=1.e-13, travel=1.e-15, local=1.e-15, slip_error=1.e-15,
              law_Pa=1.e-4, weak=1., identity=1.e-9, wall_error=1.e-9)
section = dict(capacity=1.e-11, equation=1.e-11, transfer=1.e-11, row_error=1.e-12,
               virtual=1.e-9, line_work=1.e-9, ratio_age=.43)
fields = dict(time=1.e-12, birth=1.e-12, d=1.e-7, A=1.e-7, theta=1.e-7, V=1.e-6,
              displacement=1.e-11, slip=1.e-11, travel=1.e-11, local=1.e-7, pressure=1.,
              T=1., tau=1., f=1., bulk=1.e-9, spring=1.e-9, fracture=1.e-9)
ledger = dict.fromkeys(("wall", "friction", "radiation", "defect"), 1.e-9)
failures = []


def check_start():
    for line in (here/"checksums.sha256").read_text().splitlines():
        expected, name = line.split("  ", 1)
        assert hashlib.sha256((here/name).read_bytes()).hexdigest() == expected, name
    for name in ("native", "independent", "inputs"):
        assert (data/(name+".sha256")).stat().st_size > 0
    with gzip.open(data/"logs/strict.status.gz") as stream:
        assert int(stream.read()) == 1
    with gzip.open(data/"logs/strict.gz", "rt") as stream:
        log = stream.read()
        assert log.count("witness sign") == 4 and "Preserved historical exceptions 14" in log
        assert "401 positive pairs" in log and "1569 positive pairs" in log
    parents = read("parents")
    assert len(parents) == 17
    for case in windows:
        block = [r for r in parents if r["case"] == case]
        first = int(case[1:])
        assert [int(r["step"]) for r in block] == list(range(first, first+(4 if case in focus else 1)))
        assert not block[0]["pending"] and float(block[0]["time"]) == float(block[0]["reference"])
        for r in block:
            assert float(r["time"]) < float(r["proposal"])
            assert abs(float(r["time"])-float(r["reference"])) < 1.e-12
            assert all(len(r[k]) == 64 for k in ("sha256", "native_hash", "independent_hash"))
        if case in focus:
            a, b, c, d = block
            assert not a["pending"]+b["pending"]+d["pending"]
            assert c["pending"] == ("8 27" if focus[case] == 231 else "7 28")
            assert b["target"] == c["target"] and int(d["size"]) == int(c["size"])+16
    clean = read("clean-identical")
    assert len(clean) == 41 and min(int(r["fields"]) for r in clean) > 100000
    fixed = read("fixed")
    assert [int(r["pieces"]) for r in fixed] == [704, 74, 44]
    for row, error in zip(fixed, (0, -.03327849443, -.00120642855)):
        assert abs(float(row["slip"])/float(fixed[0]["slip"])-1-error) < 1.e-10
        assert int(row["stages"]) == 2*int(row["pieces"]) and int(row["corrections"]) > 0
        assert 0 < float(row["wall_lower"]) <= float(row["wall_upper"])
    swaps = read("swaps")
    for r in swaps:
        x = 1+float(r["penalty"])+float(r["consistency"])-float(r["mechanical"])
        assert abs(x-float(r["residual"])) < 1.e-14
    assert abs(float(swaps[2]["residual"])+.0015742433) < 1.e-10
    assert abs(float(swaps[1]["residual"])-.0010154769) < 1.e-10
    print("17 parents, previous strict failure record, algebraic swaps, fixed grant and clean restart verified")


def sums(rows, total, names):
    for field in names.split():
        assert sum(int(r[field]) for r in rows) == int(total[field]), field


def decisions(cost, trials, tests, parts):
    if not trials:
        assert not tests and int(cost["accepted_pairs"]) == int(cost["pairs"])
        return
    scale = {"decision": 0, "control": 1, "loose": 2, "relaxed": 4}[cost["method"]]
    groups = defaultdict(list)
    for r in trials:
        assert int(r["pairs"]) == int(r["pieces"])+int(r["grants"])+int(r["probes"])
        assert int(r["pieces"]) == int(r["n"])+int(r["grants"])
        assert bool(r["low"]) == bool(int(r["grants"]))
        groups[r["decision"]].append(r)
    sums(trials, cost, "pairs corrections probes")
    assert len(groups) == int(cost["decisions"])
    lost = [r for r in trials if r["selected"] == "0"]
    for field in ("pairs", "corrections", "wall"):
        assert math.isclose(sum(float(r[field]) for r in lost), float(cost["discarded_"+field]))
    assert sum(int(r["selected"]) for r in trials) == len(groups)-int(cost["rejected"])
    cursor = float(parts[0]["start"])
    grid = []
    for number, group in groups.items():
        checks = [r for r in tests if r["decision"] == number]
        extra = int(checks[0]["same"]) and int(checks[0]["nearby"])
        assert [int(r["n"]) for r in group] == ([1, 2, 4] if extra else [1, 2])
        assert len(checks) == len(group)-1
        for check, first, second in zip(checks, group, group[1:]):
            assert all(r["start"] == first["start"] and r["end"] == first["end"] for r in (check, second))
            assert float(first["start"]) == cursor and int(check["depth"]) <= 9
            assert (first["grants"] == second["grants"]) == bool(int(check["same"]))
            delta = abs(float(first["low"])-float(second["low"])) if first["low"] and second["low"] else 0.
            assert delta == float(check["timing"])
            error = max(delta/5.e-10, float(check["phase"])/1.e-6, float(check["face"])/2.e-4,
                        float(check["reaction"])/2.e-4, float(check["spring"])/1.e5, float(check["slip_ratio"]))
            assert math.isclose(error, float(check["estimate"]))
            assert math.isclose(error/scale if scale else 0., float(check["ratio"]))
            assert int(check["passed"]) == (int(check["same"]) and (not scale or error <= scale))
        accepted = all(int(c["passed"]) for c in checks)
        assert not any(int(r["selected"]) for r in group[:-1])
        assert int(group[-1]["selected"]) == accepted
        if accepted:
            end, n = float(group[-1]["end"]), int(group[-1]["n"])
            grid.extend(cursor+(end-cursor)*(i/n) for i in range(1, n+1))
            cursor = end
    assert grid == [float(r["end"]) for r in parts if r["grant"] == "0"]


def check_independent():
    parts, events, checks, trials, tests, history, markers = (
        grouped(read(key)) for key in ("partition", "events", "bounds", "trials", "tests", "history", "markers"))
    parents = {r["case"]: r for r in read("parents") if r["case"][1:] == r["step"]}
    costs = read("cost")
    expected = set()
    for case in windows:
        methods = {"1", "decision", "loose", "fine", "shift"}
        if case == "A397":
            methods.update(("2", "4", "8", "16", "control", "relaxed"))
        elif case == "A349":
            methods.update(("4", "8"))
        else:
            methods.add("2")
        expected.update((case, name) for name in methods)
    assert set(parts) == set(history) == set(checks) == set(grouped(costs)) == expected
    assert len(costs) == len(expected)
    for cost in costs:
        case, method = key = cost["case"], cost["method"]
        entry, steps = events[key], parts[key]
        grant_count = int(case in focus)
        assert len(steps) == int(cost["accepted"])
        assert len(entry) == 4*grant_count
        if grant_count:
            assert {r["column"] for r in entry} == ({"8", "27"} if focus[case] == 231 else {"7", "28"})
            assert len({r["row"] for r in entry}) == 4
            assert peak(entry, "repeat") == 0
            assert float(entry[0]["mid_min"]) >= 0
            assert 0 < float(entry[0]["relative"]) < 2.e-6
            assert 0 < float(entry[0]["hi"])-float(entry[0]["lo"]) <= 5.e-18
            for prefix in ("", "recovered_"):
                a, b = [min(float(r[prefix+k]) for r in entry) for k in ("low", "high")]
                if not (0 <= a < 2.e-9 and b < 0):
                    failures.append((key, prefix+"sign", a, b))
                assert all(float(r[prefix+"low"]) <= a+1.e-12 and float(r[prefix+"high"]) <= b+1.e-12
                           for r in entry)
        probes = int(entry[0]["probes"]) if entry else 0
        assert int(cost["accepted_pairs"]) == len(steps)+grant_count+probes
        assert int(cost["pairs"]) == int(cost["accepted_pairs"])+int(cost["discarded_pairs"])
        assert int(cost["corrections"]) > 0 and float(cost["wall"]) >= float(cost["discarded_wall"])
        time = float(parents[case]["time"])
        pending = total = 0
        for r in steps:
            assert time == float(r["start"])
            time = float(r["end"])
            assert 0 < float(r["dt"]) == time-float(r["start"])
            assert int(r["added"]) == 16*pending
            pending = int(r["grant"])
            assert time <= float(r["requested"]) and pending == (time < float(r["requested"]))
            if pending:
                assert time == float(entry[0]["lo"]) and float(r["requested"]) == float(entry[0]["proposed"])
            total += pending
        assert not pending and total == grant_count
        assert time == float(history[key][-1]["time"])
        records = checks[key]
        assert {r["quantity"]: float(r["limit"]) for r in records} == bounds
        assert all(float(r["maximum"]) < bounds[r["quantity"]] for r in records)
        decisions(cost, trials[key], tests[key], steps)
        assert len(history[key]) == {"A397": 3, "A349": 12, "D1370": 45, "D1558": 10, "D1306": 4}[case]
        assert len(markers[key]) == 12*len(history[key])
        lengths = {}
        for r in history[key]:
            assert float(r["wall"]) == 0 and 0 < float(r["phase"]) < 1
            balance = sum(float(r[k]) for k in ("bulk", "spring", "fracture", "friction", "radiation", "defect"))
            assert abs(balance) < 1.e-9
            for side in ("left", "right"):
                lengths[r["time"], side] = float(r[side+"_s020"])
            for i in ("231", "64"):
                assert abs(float(r["du"+i])) <= float(r["travel"+i])+1.e-15
                assert bool(r["age"+i]) == bool(r["V"+i]) == bool(r["f"+i])
        for r in markers[key]:
            length = lengths[r["time"], "left" if r["side"] == "-1" else "right"]
            assert int(r["passed"]) == (length >= float(r["marker"]) and
                                        float(r["slip"]) >= 1.e-8 and float(r["travel"]) >= 1.e-6)
    assert read("comparison") == [{k: str(v) for k, v in row.items()} for row in comparison()]
    phase = grouped(read("phase"))
    assert set(phase) == expected
    for case in windows:
        chosen = phase[case, "loose"]
        fine = phase[case, "fine"]
        assert len(chosen) == len(fine) >= 2
        for a, b in zip(chosen, fine):
            assert a["time"] == b["time"] and a["row"] == b["row"]
            if a["lower"] != b["lower"]:
                failures.append((case, "largest phase error at different bounds", a, b))
        assert sum(int(r["center"]) for r in chosen) == 1
    for key, block in phase.items():
        for r in block:
            assert float(r["increment"]) >= 0 and (float(r["increment"]) == 0) == bool(int(r["lower"]))
        if key[0] == "D1370":
            assert [int(r["lower"]) for r in block] == [1, 0, 0]
            assert all(int(r["row"]) == 4294 for r in block)
            assert float(block[0]["reaction"]) > 0 and peak(block[1:], "reaction") < 1.e-12
    for row in comparison():
        case, name = row["case"], row["method"]
        if name not in ("loose", uniform[case[0]]) or case not in focus:
            continue
        dt, slip = worst(row, "ns"), worst(row, "percent")
        print(case, name, "worst across references %.6g ns, %.6g%%" % (dt, slip))
        if dt > 1 or slip > 1 or row["membership_peak"]:
            failures.append((case, name, "timing / slip / eligibility", dt, slip, row["membership_peak"]))
        for method in ("fine", "shift"):
            ids = ("time", "side", "marker", "rule", "passed")
            if [tuple(r[k] for k in ids) for r in markers[case, method]] != [
                    tuple(r[k] for k in ids) for r in markers[case, name]]:
                failures.append((case, name, "marker discrepancy with "+method))
    # From the shared decision-only pre-grant state, even four pieces of
    # the next interval cannot reveal the earlier integration error.
    early = [r for r in trials["A349", "decision"] if r["low"]]
    assert [r["n"] for r in early] == ["1", "2", "4"]
    assert len({r["low"] for r in early}) == 1
    assert float(events["A349", "fine"][0]["lo"])-float(early[0]["low"]) > 3.e-9
    assert not int(tests["A397", "loose"][0]["same"])
    assert int(history["A397", "1"][0]["stations"]) == 176
    assert int(history["A397", "loose"][0]["stations"]) == 192
    print(len(costs), "independent paths checked including rejections and branch work")


def check_native(summary):
    name = summary["run"]
    def load(table):
        return read(name+"/"+table)
    attempts, gates, clocks = load("attempts"), load("gates"), load("clocks")
    kept = [r for r in attempts if int(r["accepted"])]
    intervals = load("intervals")
    assert len(kept) == len(intervals) == int(summary["accepted"])
    assert len(attempts) == int(summary["attempts"]) == len(kept)+int(summary["rejected"])
    assert int(summary["ranks"]) == 1 and int(summary["iterations"]) == 0
    sums(attempts, summary, "pairs probes corrections solves iterations polishes failed_directions")
    assert math.isclose(sum(float(r["wall"]) for r in attempts), float(summary["wall"]))
    assert all(float(r["phase_ratio"]) < 1 and float(r["residual"]) <= 8.e-13 for r in attempts)
    assert all(not float(r["retry"]) for r in kept)
    assert sum(float(r["retry"]) > 0 for r in attempts) == 1
    assert len(clocks) == len(gates) == len(kept)*2
    for i, (gate, clock) in enumerate(zip(gates, clocks)):
        step = kept[i//2]
        assert clock["step"] == gate["step"] == step["step"]
        assert gate["stage"] == clock["stage"] == ("mid", "end")[i%2]
        assert float(gate["time"]) == float(clock["native"])
        assert int(clock["repeated"]) == 1 and float(gate["wall"]) == 0
        assert int(clock["common"]) == (abs(float(clock["difference"])) <= 4*math.ulp(float(clock["native"])))
        if i%2:
            assert float(gate["time"]) == float(step["end"])
        for quantity, limit in {**bounds, **section}.items():
            assert abs(float(gate[quantity])) <= limit, (name, quantity, gate[quantity])
        assert all(float(gate[k]) > 0 for k in ("slope", "min_C", "wall_margin"))
    errors = load("errors")
    for group, limits in (("common", fields), ("replay", fields), ("interval", ledger), ("cumulative", ledger)):
        rows = [r for r in errors if r["group"] == group]
        assert {r["quantity"]: float(r["limit"]) for r in rows} == limits
        for r in rows:
            if not 0 <= float(r["maximum"]) <= limits[r["quantity"]]:
                failures.append((name, r))
    assert all(math.isfinite(float(r["maximum"])) for r in errors)
    if (data/name/"masks.csv.gz").exists():
        masks = load("masks")
        assert max(peak(masks, k) for k in ("increment", "prior")) < 1.e-12
    pending = total = 0
    for step, row in zip(kept, intervals):
        assert step["step"] == row["step"] and float(row["dt"]) > 0
        assert int(row["added"]) == 8*pending
        pending = int(row["pending"])
        total += pending
        assert pending == int(step["grants"]) and pending in (0, 2)
        assert float(row["end"]) <= float(row["requested"])
        assert bool(pending) == (float(row["end"]) < float(row["requested"]))
    assert not pending and total == 2 and int(intervals[-1]["shared"]) == 1
    events = load("events")
    assert {r["origin"] for r in events} == {"native", "recovered"}
    for r in events:
        assert len(r["ties"].split()) == 4 and len(r["columns"].split()) == 2
        assert max(float(r["high_min"]), float(r["rejected_min"])) < 0
        assert all(0 < float(r[k]) < 2.e-6 for k in ("relative", "reissued"))
        assert all(abs(float(r[k])-float(r[h])) < 1.e-12 for k, h in (("time", "ref"), ("high", "ref_high")))
        if name == original and r["origin"] == "recovered":
            assert float(r["low_min"]) < 0
        elif not 0 <= float(r["low_min"]) < 2.e-9:
            failures.append((name, r))
    for r in load("restricted"):
        for k, limit in {**bounds, **section}.items():
            if k in r:
                assert abs(float(r[k])) <= limit
        assert float(r["slope"]) > 0
    if name.endswith("-interior"):
        repeats = load("repeat")
        assert len(repeats) == 4 and all(int(r["values"]) > 0 for r in repeats)
    print(name, len(kept), "accepted,", len(gates), "same-parent stages,",
          sum(int(r["common"]) for r in clocks), "common")


def signs():
    rows = read("evaluations")
    summary = read("signs")
    assert {r["name"] for r in summary} == set(historical+controls)
    old = set()
    for case in summary:
        name = case["name"]
        probes = defaultdict(dict)
        for r in rows:
            if r["name"] == name:
                probes[r["probe"]][r["row"]] = r
        assert len(probes) == 11
        for probe, group in probes.items():
            assert set(group) == {"3635", "3822", "3953", "4140"}
            # The long proposal that caused the rejection may already have
            # lost virgin admissibility at its midpoint.
            if probe != "discarded":
                assert all(float(r["mid"]) > 0 for r in group.values())
            for method in ("native", "recovered", "exact", "sampled"):
                values = [float(r[method]) for r in group.values()]
                assert max(values)-min(values) <= 1.e-12
                if probe in ("accepted", "selected-low"):
                    assert 0 <= min(values) < 2.e-9 and min(values) > float(case["spread"])
                elif probe in ("old-low", "original-low", "repeat-low"):
                    negative = name in historical and method in ("recovered", "exact")
                    assert (min(values) < 0) == negative
                    if negative:
                        assert float(group["4140"][method]) < 0
                        old.add(float(case["old_low"]))
                else:
                    assert min(values) < 0
        for left, right in (("old-low", "original-low"), ("original-low", "repeat-low"),
                            ("search-high", "repeat-high"), ("accepted", "selected-low"),
                            ("reissued", "selected-high")):
            for row in probes[left]:
                for k in ("time", "native", "recovered", "exact", "sampled"):
                    assert float(probes[left][row][k]) == float(probes[right][row][k])
        assert float(case["shift_fs"]) <= 0 and float(case["repeated_error"]) == 0
        assert float(case["new_min"]) > float(case["spread"]) > 0 and int(case["matched"]) > 0
    assert len(old) == 3
    print("Four old negative lows at three clocks. Repeated interior signs and ties checked on six grids.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", action="store_true", help="check coverage and print all prospective failures")
    args = parser.parse_args()
    if not __debug__:
        raise SystemExit("Run without -O. Assertions are part of this test.")
    check_start()
    check_independent()
    jobs = [r for r in read("native-cost") if r["category"] == "all"]
    assert {r["run"] for r in jobs} == {original, *historical, *controls, "A397-loose-release", "A349-loose-release"}
    for row in jobs:
        check_native(row)
    flags = read("flags")
    assert sum(r["run"] == original and "witness sign" in r["exception"] for r in flags) == 1
    failures.extend(r for r in flags if r["run"] != original)
    signs()
    print("Prospective failures", len(failures))
    for failure in failures:
        print(failure)
    if failures and not args.evidence:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
