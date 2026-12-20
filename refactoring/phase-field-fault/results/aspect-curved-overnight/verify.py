"""Offline checks of the archived measurements. Qualification requires separate flags."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import file_digest
from math import isclose, ulp
from pathlib import Path
import sys

from judgments import bucket, evaluate, key, rows

here = Path(__file__).resolve().parent
sys.path.append(str(here.parent/"aspect-curved-entry"))
from entry_limits import limits

# Follow-up resolutions after the initial screen, outside the 68 comparisons.
additional_resolution = {"pending_128x_c4", "pending_256x_c4"}

if not __debug__:
    raise RuntimeError("Run with assertions enabled")


def hashes():
    found = set()
    for line in (here/"checksums.sha256").read_text().splitlines():
        sha, name = line.split("  ", 1)
        with (here/name).open("rb") as f:
            assert sha == file_digest(f, "sha256").hexdigest(), name
        found.add(name)
    expected = {str(p.relative_to(here)) for p in here.rglob("*") if p.is_file()
                and p.name != "checksums.sha256" and "__pycache__" not in p.parts}
    assert found == expected


def physical():
    receipts = list(rows("physical"))
    costs = {p["run"]:p for p in rows("paths")}
    for r in receipts:
        for k in ("phase", "ratio", "projection", "momentum", "divergence", "gauge", "age", "slip",
                  "travel", "variation", "law", "equation", "weak", "wall", "inventory", "identity"):
            assert 0 <= r[k] < limits[k], (r["run"], k)
        assert r["wall_probe"] < 1.e-9 and r["raw_error"] < 1.e-18
        assert r["reflected"] == 0
        assert r["bdf_U"] < 1.e-15 and r["bdf_age"] < 1.e-13
        assert 0 < r["dt_min"] <= r["dt_max"] and r["excursion"] <= .43
        assert min(r["minimum_min_C"], r["minimum_slope"], r["minimum_wall_margin"]) > 0
        assert min(r["minimum_friction"], r["minimum_radiation"], r["minimum_minimum"]) >= 0
        if r["kind"] == "path":
            p = costs.pop(r["run"])
            assert r["stages"] == 2*p["steps"] and p["steps"]+p["retry"] == p["attempts"]
            assert p["birth"] == 196 and p["keys"] == 260 and p["end"] <= 5.75e-6
            assert abs(p["width"]-.0418769071041652) < 1.e-14
            assert p["peak_time"] <= p["end"] and p["max_rate"] >= p["other_peak"]
            assert p["distance"] >= abs(p["signed"])-1.e-18
    assert not costs
    for r in rows("formation"):
        assert 0 < r["width"] < 2.e-6 and r["count"] == 196
        assert r["spread"] < r["low"] < 2.e-9 and r["high"] < 0
        assert r["entry"] < r["high_time"]
    for r in rows("reassembly"):
        assert r["error"] < 1.e-12
    print("Verified", int(sum(r["stages"] for r in receipts)), "stage receipts, worst KKT usage",
          max(r["ratio"] for r in receipts))


def loading():
    historical = list(rows("old"))
    assert len(historical) == 10 and sum(r["common"] for r in historical) == 1
    peak = max(historical, key=lambda r:r["f"])
    assert abs(peak["f"]-4818.76479) < .001 and peak["f_key"] == 1156
    assert abs(peak["V"]-.0009162471) < 1.e-10
    costs = bucket("load_cost", lambda r:r["run"])
    for name, items in bucket("load_signals", lambda r:r["run"]).items():
        assert len(items) == len(costs[name]) == 100
        assert items[-1]["time"] == 5.71875e-6
        assert sum(r["parts"] for r in items) == costs[name][-1]["attempts"]
        assert abs(items[-1]["raw"]+items[-1]["numerical"]+items[-1]["obstacle"]) < 1.e-12
    digest = {(r["run"], r["other"], r["scope"]):r for r in rows("load_digest")}
    for pair, samples in bucket("load_samples").items():
        for scope, group in (("all", samples), ("knots", [r for r in samples if r["common"]]),
                             ("handoff", samples[-1:])):
            r = digest[(*pair, scope)]
            assert r["n"] == len(group)
            assert len({m["time"] for m in group}) == len(group)
            assert sum(m["force"] > 822 for m in group) == r["force_excess"]
            for field in ("force", "speed", "mixed", "tight", "theta", "slip", "damage", "slow"):
                assert r[field] == max(m[field] for m in group), (pair, field)
        assert digest[(*pair, "knots")]["n"] == 100
    assert digest["r16", "r32", "all"]["force"] > 2300
    assert digest["prefix", "r32", "all"]["force"] < .001
    for r in rows("load_split"):
        assert abs(r["rate_effect"]+r["age_effect"]-r["force"]) < 1.e-4
        assert abs(r["mean_C"]*r["force"]-r["compliance"]-r["moment"]-r["stored_slip"]) < 1.e-15
    for table in ("dense", "lateral"):
        samples = list(rows(table))
        assert {"internal", "end", "embedded", "tight"} <= {r["kind"] for r in samples}
        assert not any(r["support"] for r in samples)
        assert {48, 49, 50, 76, 77, 78, 84, 85, 86, 87} <= {r["knot"] for r in samples}
    assert {0, 1} == {r["stage"] for r in rows("anchors")}
    assert all(r["attempts"] > 0 for r in rows("local_cost"))
    assert len({r["window"] for r in rows("local")}) >= 2
    primary = [digest["i256", "i512", scope] for scope in ("all", "handoff", "peak")]
    for r in primary:
        print("Independent loading", r["scope"], "Pa, m/s and mixed utilizations",
              *(f"{r[k]:.7g}" for k in ("force", "speed", "mixed", "tight")))
    return primary


def timing():
    events = bucket("events", lambda r:r["run"])
    for name, pair in events.items():
        assert {r["stop"] for r in pair} == {3689, 4086}
        assert {r["release"] for r in pair} == {3768, 4007}
        assert all(pair[0][k] == pair[1][k] for k in ("r0", "r1", "s0", "s1"))
        for r in pair:
            assert abs(r["low"]-(r["s0"]-r["r1"])) < 1.e-20
            assert abs(r["high"]-(r["s1"]-r["r0"])) < 1.e-20
            assert r["last_growth"] > 0 and r["first_R"] > 0
    hulls = {}
    for name, seq in bucket("boxes", lambda r:r["source"]).items():
        previous = None
        for box in seq:
            n = int(box["n"])
            if box["first"]:
                assert box["common"] == 0 and min(box["first"], box["other_count"]) > 20
                assert box["dt"] < (.251e-12 if n == 512 else .501e-12)
                controls = [r for p in ("a", "q" if n == 512 else "v") for r in events[name+"_"+p+str(n)]]
                assert len(controls) == 4 and all(r["valid"] for r in controls)
                for f, op in (("low", min), ("high", max), ("r0", min), ("s0", min), ("r1", max), ("s1", max)):
                    assert box[f] == op(r[f] for r in controls)
            if previous:
                for a, b in (("r0", "r1"), ("s0", "s1"), ("low", "high")):
                    assert 0 < box[b]-box[a] < previous[b]-previous[a], (name, n, a)
            previous = box
        assert n == 512 and box["low"] > 0
        print(name, "reference overlap in ps", *(round(box[k]*1.e12, 5) for k in ("low", "high")))
        hulls[name] = box
    assert set(hulls) == {"pending", "r8", "i256", "i512"}
    return hulls


def controls():
    trials = list(rows("halves"))
    assert len(trials) == 29 and sum(r["depth"] == -1 for r in trials) == 12
    assert all(not r["missed"] for r in trials)
    assert all(r["coarse"] == r["refined"] == 0 for r in trials if r["depth"] == -1)
    for r in rows("pairs"):
        assert r["kkt"] < 1 and r["row"] in (3689, 4086)
        if r["earlier"] or r["scale"] != 1 or not r["other"].endswith("a256"):
            continue
        if r["n"] == 1:
            assert (r["dg"] == 0) == (r["source"] == "r8")
        if r["n"] == 4:
            assert r["dg"] > 0 and abs(r["ratio_g"]-(.0134 if r["source"] == "r8" else .019)) < .0002
        if r["n"] == 2 and r["source"] == "r8":
            assert abs(r["ratio_g"]-.03494) < .0001
    seen = set()
    for r in rows("linked"):
        assert r["net"] >= 0 and r["growth"] >= 0
        assert abs(r["last"]-r["first"]-r["net"]) < 1.e-46
        assert r["missing"] == (r["net"] > 0 and r["growth"] == 0)
        if r["missing"]:
            seen.add((r["run"], r["row"]))
    assert {(n, j) for n in ("r8_old64a", "pending_64a_g4", "pending_64a_u4",
                             "r8_64a_g4", "r8_64a_u4", "pending_a512", "i256_q512", "i512_q512")
            for j in (3689, 4086)} <= seen
    for r in rows("groups"):
        if r["repeated"]:
            assert r["equal"] == r["within"]
        if r["mode"] == "bounded" and r["tau"]:
            assert r["tau"] <= 1.5*r["spacing"]
    assert {r["stage"] for r in rows("tighter")} == {0, 1}


def common_suffix():
    """Each independent duration generates both stages, including the held tail."""
    tests = bucket("common_suffix", lambda r:(r["run"], r["row"]))
    assert len(tests) == 6
    for (name, row), stages in tests.items():
        assert row in (3689, 4086) and len(stages) == 70
        assert stages[0]["growth"] > 0 and stages[0]["net"] > 0
        assert all(r["growth"] == r["net"] == 0 and r["ratio"] < .5 for r in stages[1:])
        assert stages[-1]["time"] == 5.75e-6
        if name == "i512_64a_c4":
            assert all(r["speed"] == r["force"] == 0 and r["growth"] == r["net"] for r in stages)


def decision_boundary():
    """Recover the common slowing warning at the first disputed 0.41 placement."""
    stages = bucket("stage", lambda r:r["run"])
    warnings = {r["run"]:r for r in rows("groups") if r["tau"]}
    first = warnings["r8_64x_c2"]["prior"]
    for name in ("r8_64x_c2", "i256_64x_c2", "i512_64x_c2"):
        choice = warnings[name]
        seq = stages[name]
        i, = [i for i, r in enumerate(seq) if r["time"] == first]
        start, g, e = seq[i-2:i+1]
        assert g["stage"] == 0 and e["stage"] == 1
        t0, t1, t2 = (r["time"] for r in (start, g, e))
        rates = [(r["inc3689"]+r["inc4086"])/dt for r, dt in ((g, t1-t0), (e, t2-t1))]
        slope = (rates[1]-rates[0])/((t2-t0)/2)
        remaining = -rates[1]/slope-(t2-t1)/2
        predicted = remaining/choice["spacing"]
        print(name, "predicted horizon in leaf widths", predicted)
        assert (predicted <= 1.5) == (choice["prior"] == first)
        if choice["prior"] == first:
            assert isclose(remaining, choice["tau"], rel_tol=1.e-10)


def sampled(hulls):
    signals = bucket("clocks")
    earlier = {key(r):r for r in rows("screen_scores")}
    origins = {r["run"]:r["origin"] for r in rows("paths")}
    stages = bucket("stage", lambda r:r["run"])
    observed = Counter()
    exceptions = defaultdict(Counter)
    for r in rows("tips"):
        h = hulls[r["run"].split("_")[0]]
        a, b = ("s0", "s1") if r["row"] in (3689, 4086) else ("r0", "r1")
        assert r["inside"] == (h[a] <= r["time"] <= h[b])
        assert r["crosses"] == (r["start"] < h[b] and r["time"] >= h[a])
        assert r["move"] == (r["growth"] > 0)
        x, y = r["R"], r["S"]
        invalid = (not r["move"] and x <= 0) or (not r["other_move"] and y <= 0)
        ratio = abs(x-y)/min(x, y) if r["held"] and min(x, y) > 0 else 0.
        assert isclose(ratio, r["ratio"], abs_tol=1.e-12)
        forward = abs(r["forward"]/x) if not r["move"] and x > 0 else 0
        backward = abs(r["reverse"]/y) if not r["other_move"] and y > 0 else 0
        assert r["original"] == (invalid or max(forward, backward) >= .5)
        different = invalid or r["move"] != r["other_move"] or ratio >= .5
        assert r["coupled"] == (different and not r["inside"])
        if r["measured"]:
            assert r["missed"] == (r["net"] > 0 and not r["move"])
            assert r["spurious"] == (r["net"] <= 0 and r["move"])
        assert r["interval"] == (bool(r["unresolved"] or r["missed"] or r["spurious"] or invalid)
                                 if r["crosses"] else different)
        for k in ("original", "coupled", "interval", "missed", "spurious", "unresolved"):
            exceptions[key(r)][k] += r[k]
    for s in rows("scores"):
        group = signals.pop(key(s))
        assert len(group) == s["samples"]
        name = s["run"]
        if name in additional_resolution:
            assert key(s) not in earlier
            previous_count = 0
        else:
            previous_count = earlier.pop(key(s))["samples"]
            assert previous_count <= s["samples"]
        if not name.endswith(("_a256", "_v256")):
            # Permission is always rediscovered separately. Never predict
            # the new keys at the other history's slightly different low.
            actual = {r["index"]:r["time"] for r in stages[name]}
            for r in group:
                assert actual.pop(r["index"]) == r["time"]
            assert len(actual) == s["omitted"] <= 1
            assert all(t == origins[name] for t in actual.values())
            observed.update(paths=1, stages=len(group), probes=s["probes"], lows=len(actual),
                            added=len(group)-previous_count if previous_count else 0)
        for k in ("force", "speed", "mixed", "tight", "new_V", "new_f", "neighbor", "remote"):
            assert max(r[k] for r in group) == s[k]
        for k, v in exceptions.pop(key(s)).items():
            assert s[k] == v
    assert not exceptions and not signals and not earlier
    print("Candidate coverage against both placements", dict(observed))
    decisions, downstream = evaluate()
    old = {key(r):r for r in rows("screen_decisions")}
    for test in ("original", "coupled", "interval"):
        changed = [key(r) for r in decisions if key(r) in old and r[test] != old[key(r)][test]]
        print(test, len(changed), "changes after additional probes")
    for computed, table in ((decisions, "decisions"), (downstream, "following")):
        archived = list(rows(table))
        assert len(archived) == len(computed)
        for x, y in zip(computed, archived):
            assert all(y[k] == v for k, v in x.items())
    return decisions


def refinement():
    probe = [r for r in rows("anchors") if key(r) == ("i256", "i512")]
    assert {r["stage"] for r in probe} == {0, 1}
    extra = {k:max(r[k] for r in probe) for k in ("force", "speed", "mixed", "tight")}
    counts = Counter()
    for r in rows("budget"):
        if key(r) == ("i256", "i512") and r["scope"] == "clock":
            counts[r["level"]] += r["observations"]
            assert not r["untied"] and not r["veto"]
    assert counts == {0:5706, 1:7877, 2:114, 3:44}
    primary = [r for r in rows("load_samples") if key(r) == ("i256", "i512")]
    assert len(primary) == sum(counts.values())
    native = list(rows("load_controlling"))
    assert [r["time"] for r in native] == [r["time"] for r in primary]
    for record in rows("clock_conversions"):
        assert abs(record["delta"]) == ulp(record["time"])
        assert record["time"]+record["delta"] == record["previous"]
    switches = [r for r in native if r["dominant"] != r["other_dominant"]]
    assert len(switches) == 1894 and sum(r["limiting"] != r["peer"] for r in primary) == 1383
    assert all({r["dominant"], r["other_dominant"]} == {1185, 1186} for r in switches)
    for field, scale, expected in (("speed", 1.e-8, 8035), ("mixed", 1., 44), ("tight", 1., 158)):
        assert sum(r[field] > scale for r in primary) == expected
    trials = bucket("one_comparisons")
    initial, = trials["a1", "a2"]
    assert initial["force"] < 822 and initial["speed"] > 2.e-6 and initial["mixed"] > 7
    assert all(len(trials[f"a{n}", f"a{2*n}"]) == n for n in (1, 2, 4, 8, 16, 32, 64, 128, 256))
    for a, b in (("a128", "a256"), ("a256", "a512"), ("a512", "q512")):
        assert trials[a, b] and max(r["speed"] for r in trials[a, b]) < 1.e-8
    print("Largest independent stage-probe gaps", *(f"{v:.7g}" for v in extra.values()))
    return extra


def budget_replays():
    cells = list(rows("budget_grid"))
    assert {r["knot"] for r in cells} == {84, 85} and len(cells) == 512
    costs = bucket("budget_cost", lambda r:r["run"])
    paths = {r["run"]:r for r in rows("physical")}
    for name in ("mixed", "tight", "shift"):
        logs = costs[name]
        assert len(logs) == 16 and logs[-1]["end"] == cells[-1]["time"]
        count = sum(r["attempts"] for r in logs)
        assert 2*count == paths["budget_"+name]["stages"]
        assert count == sum(2*r["tight_n"]+1 if name == "shift" else r[name+"_n"] for r in cells)
    groups = bucket("budget_points")
    assert set(groups) == {("mixed", "tight"), ("mixed", "shift"), ("tight", "shift")}
    for pair, points in groups.items():
        assert {r["time"] for r in cells} <= {r["time"] for r in points}
        assert all(r["speed"] >= 0 and r["tight"] >= r["mixed"] for r in points)
        assert not any(r["opposite"] or r["status"] for r in points)
        if pair[1] == "shift":
            assert len(points) == len(cells) and all(r["stage"] == 1 for r in points)
            counts = tuple(sum(r[k] > threshold for r in points)
                           for k, threshold in (("speed", 1.e-8), ("mixed", 1.), ("tight", 1.)))
            assert counts == ((512, 11, 80) if pair[0] == "mixed" else (512, 0, 45))
        print(*pair, len(points), "local clocks, force and speed",
              *(f"{max(r[k] for r in points):.7g}" for k in ("force", "speed")))


def loading_switches():
    """Separate sub-tolerance changes from resolved discrepancies in the loaded region."""
    samples = list(rows("load_rows"))
    early = [r for r in samples if r["time"] < 1.e-6]
    assert sum(r["move"] != r["other_move"] for r in early) == 9888
    assert sum(r["ratio"] >= .5 for r in early) == 287
    assert max(max(abs(r["R"]), abs(r["S"])) for r in early if r["move"] != r["other_move"]) < 2.4e-13
    late = [r for r in samples if r["time"] >= 1.e-6]
    clocks = sorted({r["time"] for r in late})
    assert len(clocks) == 2
    paired = bucket("held_comparison", lambda r:(r["end"], r["row"], r["source"]))
    for time in clocks:
        group = [r for r in late if r["time"] == time]
        assert {r["row"] for r in group} == {3693, 3758, 4017, 4082}
        for r in group:
            if time == clocks[0]:
                assert r["move"] == r["other_move"] == 0 and .71 < r["ratio"] < .72
            else:
                assert r["move"] and not r["other_move"] and r["S"] > 1.e-7
            for source, pieces, field in (("i256", 1, "R"), ("i512", 2, "S")):
                tests = paired.pop((time, r["row"], source))
                assert {t["pieces"] for t in tests} == {1, 2, 8, 32, 128}
                assert sum(t["shift"] == .23 and t["pieces"] == 128 for t in tests) == 1
                replay, = [t for t in tests if t["pieces"] == pieces]
                assert replay["R"] == r[field]
                assert all(t["growth"] >= t["final_growth"] >= 0 for t in tests)
    assert not paired


def reference_checks(envelopes):
    for r in rows("stop"):
        assert r["kkt"] < 1 and r["row"] in (3689, 4086)
        if r["pieces"] <= 4:
            assert r["net"] == 0
        else:
            assert r["net"] > 0
        if r["pieces"] == 32:
            assert 3.e-41 < r["net"] < 3.1e-41
    for name, group in bucket("refined", lambda r:r["run"].split("_")[0]).items():
        h = envelopes[name]
        assert len(group) == 4
        assert all(r["dt"] <= .06251e-12 and r["switches"] == 4 and r["first_R"] > 0
                   and r["last_growth"] > 0 for r in group)
        for start, end in (("low", "high"), ("s0", "s1"), ("r0", "r1")):
            a, b = min(r[start] for r in group), max(r[end] for r in group)
            assert 0 < b-a < h[end]-h[start]
            assert max(a, h[start]) <= min(b, h[end])
    for trial in rows("tighter"):
        assert trial["ratio"] < 1
    assert {r["run"] for r in rows("refined")} == {s+"_"+p+"512" for s in envelopes for p in ("a", "q")}
    for key_, cases in bucket("across_clocks").items():
        summary, = [r for r in rows("across_scores") if key(r) == key_]
        assert len(cases) == summary["samples"]
        for k in ("force", "speed", "mixed", "tight", "new_V", "new_f"):
            assert max(r[k] for r in cases) == summary[k]


def first_growth():
    """Trace first movement and the later release and stop on the two independent inputs."""
    changes = bucket("switches", lambda r:r["run"])
    formation = {r["run"]:r for r in rows("formation")}
    paths = {r["run"]:r for r in rows("paths")}
    for name, p in paths.items():
        free = not name.startswith("pending_")
        if free:
            assert p["origin"] == formation[name]["entry"] and p["end"] == 5.75e-6
        before = [r for r in changes[name] if r["time"] < p["origin"]]
        assert len(before) == p["before"] == (4 if free else 0)
        if free:
            assert {r["row"] for r in before} == {2746, 2755, 5020, 5029}
            assert len({r["time"] for r in before}) == 1 and all(r["move"] for r in before)
        after = [r for r in changes[name] if r["time"] > p["origin"]]
        expected = [(3689, 1), (4086, 1), (3768, 1), (4007, 1), (3689, 0), (4086, 0)]
        assert [(r["row"], r["move"]) for r in after] == expected
        assert p["after"] == 4 and not p["others"]
    for grid in ("64a_c4", "a512", "q512"):
        names = ("i256_"+grid, "i512_"+grid)
        record, = [r for r in rows("across_scores") if key(r) == names]
        if (record["support"] or record["origin"] >= 1.e-9 or record["overlap"] <= 0
                or not record["order"] or max(record["full"], record["since"]) >= .01):
            return False
    return True


def cost_groups():
    """Select by the recorded horizon, before reading any of the scores."""
    groups = {r["run"]:r for r in rows("groups") if r["tau"]}
    selected = set()
    for source in ("pending", "r8"):
        for level in (32, 64):
            for letter in "abvqx":
                name = f"{source}_{level}{letter}"
                trial = name+"_c4" if name+"_c4" in groups else name+"_p4"
                assert groups[trial]["within"]
                selected.add(trial)
        selected.update([source+"_128a_c4", source+"_256a_c4"])
    for source in ("i256", "i512"):
        selected.update(source+"_"+p+"_c4" for p in ("32a", "32x", "64a", "64x", "128a"))
    return selected


def economy_groups():
    """Cheaper two-piece confirmation on the original and new inputs."""
    groups = {r["run"]:r for r in rows("groups") if r["tau"]}
    chosen = set()
    for s in ("pending", "r8", "i256", "i512"):
        letters = "abvqx" if s in ("pending", "r8") else "ax"
        chosen.update(f"{s}_32{letter}_c2" for letter in letters)
        aligned = s+("_64a_p2" if s in ("pending", "r8") else "_64a_c2")
        assert groups[aligned]["within"]
        chosen.update((aligned, s+"_128a_c2"))
        chosen.update(f"{s}_64{letter}_c2" for letter in letters if letter != "a")
    return chosen


def conditional(candidates, chosen, pieces):
    selected = [r for r in candidates if r["run"] in chosen]
    assert len(selected) == 2*len(chosen)
    events = {r["run"]:r for r in rows("events") if r["stop"] == 3689}
    bounds = {r["source"]:r for r in rows("boxes") if r["n"] == 512}
    narrower = True
    intersect = True
    series = defaultdict(dict)
    for name in sorted(chosen):
        source, grid, _ = name.split("_")
        e, h = events[name], bounds[source]
        intersect &= max(e["low"], h["low"]) <= min(e["high"], h["high"])
        series[source, grid[-1]][int(grid[:-1])] = e["high"]-e["low"]
    for placement, widths in sorted(series.items()):
        ordered = [widths[k] for k in sorted(widths)]
        if any(y >= x for x, y in zip(ordered, ordered[1:])):
            print("Overlap fails to narrow", *placement, {k:round(v*1.e12, 5) for k, v in widths.items()})
            narrower = False
    n = sum(r["interval"] and r["linked"] >= 6 for r in selected)
    links = bucket("linked", lambda r:(r["run"], r["other"], r["row"]))
    errors = []
    for test in selected:
        for tip in (3689, 4086):
            checks = links[test["run"], test["other"], tip]
            best = max(c["factor"] for c in checks)
            last = max((c for c in checks if c["factor"] == best and c["net"] > 0),
                       key=lambda c:c["time"])
            errors.append(abs(last["growth"]/last["net"]-1))
    print("Largest relative final growth error", max(errors), "in", len(errors), "comparisons")
    print(f"{pieces} pieces, fixed inputs, {n}/{len(selected)} interval checks, "
          f"narrowing {narrower}, reference intersection {intersect}")
    return n == len(selected) and narrower and intersect


def event_widths(chosen):
    """Test the two event intervals themselves, separately from the duration of overlap."""
    events = {r["run"]:r for r in rows("events") if r["stop"] == 3689}
    boxes = {r["source"]:r for r in rows("boxes") if r["n"] == 512}
    series = defaultdict(list)
    for name in sorted(chosen):
        source, grid, _ = name.split("_")
        series[source, grid[-1]].append((int(grid[:-1]), events[name]))
    result = True
    for (source, _), samples in sorted(series.items()):
        h = boxes[source]
        for a, b, label in (("r0", "r1", "release"), ("s0", "s1", "stop")):
            last = None
            for _, e in sorted(samples):
                width = e[b]-e[a]
                if not (width > 0 and max(e[a], h[a]) <= min(e[b], h[b])):
                    print(e["run"], label, "outside reference envelope")
                    result = False
                if last is not None and width >= last:
                    print(e["run"], label, "bracket widened in ps", last*1.e12, width*1.e12)
                    result = False
                last = width
    return result


def review():
    paths = {r["run"]:r for r in rows("paths")}
    events = {r["run"]:r for r in rows("events") if r["stop"] == 3689}
    table = {r["run"]:r for r in rows("review")}
    assert set(table) == {name for name in paths if not name.startswith("i128_")}
    for name, r in table.items():
        a, b = paths[name], paths[r["other"]]
        assert r["change"] == a["max_rate"]-b["max_rate"]
        assert r["release"] == events[name]["r1"] and r["stop"] == events[name]["s1"]
        assert r["W"] == a["external"] and r["steps"]+r["retries"] == r["attempts"]
        if r["net"]:
            assert r["missed"] == (r["actual"] == 0)
            assert isclose(r["deficit"], r["net"]-r["actual"], abs_tol=1.e-46)
        if name.startswith(("i256_", "i512_")):
            assert r["handoff_speed"] < 1.e-8 < r["load_speed"] and r["load_force"] < 822
            assert r["full_seconds"] > r["elapsed"] and abs(r["full_W"]-24396.600804) < 1.e-5
    assert table["r8_old64a"]["missed"] and table["r8_old64a"]["low"] == 0
    assert table["r8_old64a"]["load_force"] > 4800
    for name in ("i256_32a_c4", "i512_32a_c4", "i256_64a_c4", "i512_64a_c4"):
        r = table[name]
        assert r["actual"] > 0 and r["net"] > 0 and min(r["R"], r["S"]) > 0
        assert r["low"] > 0 and r["release"] < r["stop"]
    assert all(r["key"] in (1185, 1186) for r in rows("stage") if r["run"].startswith(("i256_", "i512_")))
    assert all(not 1154 <= r["key"] <= 1217 for r in rows("reversals"))


def qualification(candidates, ramp):
    chosen = {s+"_"+p for s in ("pending", "r8", "i256", "i512") for p in ("64a_c4", "128a_c4", "64x_c4")}
    selected = [r for r in candidates if r["run"] in chosen]
    assert len(selected) == 2*len(chosen)
    paths = [r for r in rows("across_scores") if key(r) == ("i256_64a_c4", "i512_64a_c4")]
    assert len(paths) == 1
    other = paths[0]
    common = (max(r["force"] for r in ramp) < 822 and max(other["force"], other["peak_force"]) < 822
              and other["origin"] < 1.e-9 and max(other["full"], other["since"]) < .01 and not other["support"])
    handoff = ramp[1]
    assert handoff["scope"] == "handoff"
    results = dict(growth=first_growth(),
                   handoff=handoff["force"] < 822 and handoff["speed"] < 1.e-8,
                   loading=all(r["force"] < 822 and r["speed"] < 1.e-8 for r in ramp))
    print("First growth", results["growth"], "absolute handoff", results["handoff"],
          "absolute loading", results["loading"])
    for name, flag, field, limit in (("original", "original", "speed", 1.e-8),
                                     ("coupled", "coupled", "speed", 1.e-8),
                                     ("interval", "interval", "speed", 1.e-8),
                                     ("mixed", "relaxed_scale", "mixed", 1.),
                                     ("tight", "tighter_scale", "tight", 1.)):
        n = sum(bool(r[flag]) for r in selected)
        hist = max(r[field] for r in ramp) <= limit
        across = max(other[field], other["peak_"+field]) <= limit
        results[name] = common and hist and across and n == len(selected)
        print(name, f"{n}/{len(selected)} conditional comparisons, input {hist}, continuation {across}, joint {results[name]}")
    return results


if __name__ == "__main__":
    parser = ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    for command in ("growth", "handoff", "loading", "original", "coupled", "interval", "mixed",
                    "tight", "warning", "economy", "events"):
        group.add_argument("--strict-"+command, dest="strict", action="store_const", const=command)
    args = parser.parse_args()
    hashes()
    physical()
    measurements = loading()+[refinement()]
    loading_switches()
    budget_replays()
    refs = timing()
    controls()
    decision_boundary()
    common_suffix()
    reference_checks(refs)
    decisions = sampled(refs)
    review()
    tests = qualification(decisions, measurements)
    initial = conditional(decisions, cost_groups(), 4)
    followup = conditional(decisions, {"pending_32x_c4", "pending_64x_c4"} | additional_resolution, 4)
    tests["warning"] = initial and followup
    events = event_widths(cost_groups() | additional_resolution)
    tests["events"] = events and tests["warning"]
    tests["economy"] = conditional(decisions, economy_groups(), 2)
    event_widths(economy_groups())
    if args.strict and not tests[args.strict]:
        raise SystemExit("Stage 20C.6 qualification failed under the "+args.strict+" test.")
    print("Evidence verified.")
