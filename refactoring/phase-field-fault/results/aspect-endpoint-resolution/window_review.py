"""Offline gate and replay checks for a capped ASPECT window."""
import argparse
from pathlib import Path

import numpy as np

from integrate import configuration, prior, recover, table, wide
from qualification import Review, rejected_pair, match, collect
from windows import experiment, offset
from brackets import native_log


def check_event(review, previous, pair, target, reference):
    j, o = review.j, review.o
    high = prior.read(review.folder/f"high{j:04d}.bin", o)
    rejected = prior.read(review.folder/f"rejected{j:04d}.bin", o)
    end = pair.end.state.time
    assert not len(previous.pending) and pair.target == previous.target
    assert rejected.retry == end-previous.end.state.time
    assert end < high.end.state.time <= rejected.end.state.time <= target
    # The actual search is bounded against the attempted proposal. On
    # repeat grant() issues its high relative to the queued loading target.
    bracket = native_log(review.folder.parent/"logs"/review.folder.name, j)
    attempted = rejected.end.state.time-previous.end.state.time
    width = (high.end.state.time-end)/(target-previous.end.state.time)
    assert 0 < width < 2.e-6 and 0 < bracket["width"]/attempted < 2.e-6
    assert abs(end-reference) < prior.limits["time"]
    row = next(r for r in table(review.ref/"events.csv") if float(r["lo"]) == reference)
    ref_high = float(row["hi"])
    assert abs(high.end.state.time-ref_high) < prior.limits["time"]
    assert np.array_equal(np.unique(pair.ties//9 % o.nx), pair.pending)
    for origin in ("native", "recovered"):
        def signs(stage):
            rows = stage.rows if origin == "native" else recover(review.solver, stage.state)["phase"]
            return prior.virgin(o, stage, rows)

        a, b, c = [signs(p.end) for p in (pair, high, rejected)]
        # Keep the exact sign criterion. Collect its failures without
        # discarding the evidence for the rest of the window.
        if not (0 <= a[0] < 2.e-9 and max(b[0], c[0]) < 0):
            review.flags.append(("witness sign", j, origin, float(a[0]), float(b[0]), float(c[0])))
        assert np.array_equal(np.intersect1d(a[1], b[1]), pair.ties)
        review.record("events", step=j, origin=origin, low=end, high=high.end.state.time,
                      low_min=a[0], high_min=b[0], rejected_min=c[0], relative=width,
                      reference=reference, reference_high=ref_high,
                      target=target, proposed=rejected.end.state.time,
                      search_relative=bracket["width"]/attempted, ties=" ".join(map(str, pair.ties)))
    for label, trial in (("high", high), ("rejected", rejected)):
        for key, row in zip(("mid", "end"), rejected_pair(review.solver, review.old, trial)):
            stage = getattr(trial, key)
            fields = recover(review.solver, stage.state)
            checks = prior.section(o, review.solver, review.old, stage, fields, key == "mid")
            assert max(fields["momentum"], fields["divergence"]) < 1.e-13
            assert fields["gauge_Pa"] < 1.e-5
            review.record("restricted", step=j, stage=key, kind=label, **row, **checks)


def review_window(root, history, event, family, level):
    label = experiment(event, family, level)
    spec = configuration("A")
    window = root/"windows"/label
    review = Review(root, label, spec)
    folder, o, solver = review.folder, review.o, review.solver
    review.ref = window
    start = event-offset[family]
    match(folder/"restored.bin", history/"A"/f"step{start:04d}.bin")
    previous = prior.read(folder/"restored.bin", o)
    requested = np.loadtxt(folder/"partition.txt", ndmin=1)
    with np.load(window/"start.npz") as initial:
        required = initial["queue"]
    assert requested[-1] <= required[-1]
    assert np.max(abs(requested-required[:len(requested)])) < prior.limits["time"]
    expected = table(window/"audit.csv")[1::2]
    ref_times = np.array([float(row["time"]) for row in expected])
    last = max(review.energy)
    work = prior.ledger(history/"A")[start]
    ref_work = {key: wide(0) for key in (*prior.external, "defect")}
    actual = ref_work.copy()
    summed = 0
    reference_parent = review.oracle(0)
    shared = prior.common(previous.end.state.time, reference_parent.end.time)
    partition_index = 0
    intervals = []
    for j in range(start+1, last+1):
        review.j = j
        pair = prior.read(folder/f"step{j:04d}.bin", o)
        if level == 1 and family == "first":
            match(folder/f"step{j:04d}.bin", history/"A"/f"step{j:04d}.bin")
        review.old = old = previous.end.state
        mid, end = pair.mid.state, pair.end.state
        target = review.targets[previous.target]
        assert old.time < end.time <= target and end.time <= requested[partition_index]
        assert pair.retry == 0 and pair.target == previous.target+int(end.time == target)
        added = np.setdiff1d(pair.end.labels, previous.end.labels)
        release = np.isin(np.arange(o.nx), previous.pending)
        assert np.array_equal(added, np.flatnonzero(release[o.x.cell]))
        assert np.all(end.birth[added] == old.time) and np.all(mid.birth[added] == old.time)
        replay = solver.trial(old, end.time, spec.shear(end.time), release)
        rows, change, _ = prior.audit(spec, solver, old, recover(solver, old), mid, end)
        idx = int(np.argmin(abs(ref_times-end.time)))+1
        oracle = review.oracle(idx)
        common = prior.common(end.time, oracle.end.time)
        if len(pair.pending):
            assert np.array_equal(pair.pending, oracle.pending)
            check_event(review, previous, pair, target, oracle.end.time)
        for k, key in enumerate(("mid", "end")):
            stage = getattr(pair, key)
            review.stage, review.time = key, stage.state.time
            fields = recover(solver, stage.state)
            review.compare("replay", stage.state, replay[k], fields)
            other = getattr(oracle, key)
            same_time = prior.common(stage.state.time, other.time)
            review.record("clocks", step=j, stage=key, native=stage.state.time, independent=other.time,
                          common=int(same_time), repeated=1, difference=stage.state.time-other.time,
                          max_f=np.max(abs(stage.state.f-other.f)))
            review.compare("common" if same_time else "unmatched", stage.state, other, fields)
            if same_time:
                mask = getattr(oracle, key+"_mask")
                if not np.array_equal(stage.lower, mask):
                    prior_state = review.oracle(idx-1).end if k == 0 else oracle.mid
                    for i in np.flatnonzero(stage.lower != mask):
                        x = stage.state.d[i]-(old if k == 0 else mid).d[i]
                        y = other.d[i]-prior_state.d[i]
                        review.record("masks", step=j, stage=key, row=i, increment=x, prior=y)
                        if max(abs(x), abs(y)) > 1.e-12:
                            review.flags.append(("mask", j, key, i))
            checks = prior.section(o, solver, old, stage, fields, k == 0)
            assert np.array_equal(stage.lower, stage.state.d == (old if k == 0 else mid).d)
            row = dict(**rows[k], **change, **checks)
            assert all(row[q] < value for q, value in prior.bounds.items())
            review.record("gates", step=j, stage=key, **row)
        assert change["wall"] == 0 and review.energy[j][0] == work[0]
        for i, key in enumerate(prior.external):
            assert abs(review.energy[j][i]-work[i]-change[key]) < 1.e-9
        for i, key in enumerate(prior.storage):
            assert abs(review.energy[j][i+3]-rows[1][key]) < 1.e-9
        for key in actual:
            actual[key] += change[key]
        if common:
            for key in actual:
                ref_work[key] += sum(wide(r[key]) for r in expected[summed:idx])
                if shared:
                    review.measure("interval", key, actual[key]-ref_work[key])
                actual[key] = ref_work[key] = wide(0)
            summed, shared = idx, True
        reached = end.time == requested[partition_index]
        intervals.append(dict(step=j, start=old.time, end=end.time, dt=end.time-old.time,
                              target=pair.target, requested=requested[partition_index],
                              grant=len(pair.pending), added=len(added), common=int(common),
                              cut=int(not reached and not len(pair.pending))))
        partition_index += int(reached)
        work, previous = review.energy[j], pair
    assert partition_index == len(requested) and common and not len(pair.pending)
    review.results["intervals"] = intervals
    attempts, cost = collect(root, root, label, [(label, None)], 1, start)
    review.results.update(attempts=attempts, cost=cost)
    review.write()
    print(label, "accepted", len(intervals), "flags", len(review.flags), review.flags[:2])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("history", type=Path)
    parser.add_argument("event", type=int)
    parser.add_argument("family", choices=offset)
    parser.add_argument("level", type=int)
    review_window(**vars(parser.parse_args()))
