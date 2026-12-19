"""Reconstruct capped ASPECT stages and compare independent free partitions."""
import sys

import numpy as np

from cases import configuration, prior, root, source, table
from integrate import recover, wide
from qualification import Review, rejected_pair, compare_native, match, collect
from brackets import native_log
from polynomial import exact_terms, sampled_row


def witness(review, name, trial, ties, geometry):
    """The same displacement and damage enter all four integrations."""
    o = review.o
    mid = prior.virgin(o, trial.mid, trial.mid.rows)[0]
    stage = trial.end
    fields = recover(review.solver, stage.state)
    native, recovered = [prior.virgin(o, stage, rows) for rows in (stage.rows, fields["phase"])]
    for i in ties:
        values = {}
        if 4140 in ties:
            surface, _, exact, _ = exact_terms(stage.state, i)
            sampled, error = sampled_row(stage.state, i, geometry, surface)
            values = dict(exact=float(exact), sampled=sampled, mass_error=error)
        review.record("witness", step=review.j, probe=name, time=stage.state.time, mid=mid, row=i,
                      native=stage.rows[i]/o.mass[i], recovered=fields["phase"][i]/o.mass[i], **values)
    return native, recovered


def event(review, pair, previous, oracle, index):
    folder, o, j = review.folder, review.o, review.j
    target = review.targets[previous.target]
    low = pair.end.state.time
    def read(stem):
        return prior.read(folder/(stem+".bin"), o)
    high, rejected = read(f"high{j:04d}"), read(f"rejected{j:04d}")
    original_end = rejected.end.state.time
    assert not len(previous.pending) and pair.target == previous.target
    assert rejected.retry == low-review.old.time
    assert low < high.end.state.time <= target and low < original_end <= target
    assert np.array_equal(pair.pending, oracle.pending)
    assert np.array_equal(np.unique(pair.ties//9 % o.nx), pair.pending)
    entries = [r for r in table(review.ref/"events.csv") if int(r["step"]) == index]
    assert np.array_equal(pair.ties, [int(r["row"]) for r in entries])
    assert abs(oracle.end.time-low) < 1.e-12
    assert abs(float(entries[0]["hi"])-high.end.state.time) < 1.e-12

    geometry = np.loadtxt(source/"A/geometry0.txt")
    probes = {"accepted": pair, "reissued": high, "discarded": rejected}
    if (folder/"selected-low.bin").exists():
        for name in ("original-low", "search-high", "repeat-low", "repeat-high", "selected-low", "selected-high"):
            probes[name] = read(name)
        # Compare every native entry, ignoring the padding in long double.
        for p, q in (("original-low", "repeat-low"), ("search-high", "repeat-high"),
                     ("selected-low", f"step{j:04d}"), ("selected-high", f"high{j:04d}")):
            count = match(folder/(p+".bin"), folder/(q+".bin"))
            review.record("repeat", left=p, right=q, values=count)
        boundary = probes["search-high"].end.state.time
        original = probes["original-low"]
        assert original.end.state.time >= low
        assert np.array_equal(original.ties, pair.ties)
        assert prior.virgin(o, pair.end, pair.end.rows)[0] >= 5.e-14
    else:
        info = native_log(root/"logs"/folder.name, j)
        boundary = info["high"]
        assert info["repeat"] == 0
    relative = (boundary-low)/(original_end-review.old.time)
    reissued = (high.end.state.time-low)/(target-review.old.time)
    assert 0 < relative < 2.e-6 and 0 < reissued < 2.e-6
    signs = {name: witness(review, name, trial, pair.ties, geometry) for name, trial in probes.items()}
    for k, origin in enumerate(("native", "recovered")):
        a, b, c = [signs[q][k] for q in ("accepted", "reissued", "discarded")]
        if not (0 <= a[0] < 2.e-9 and max(b[0], c[0]) < 0):
            review.flags.append(("witness sign", j, origin, float(a[0]), float(b[0]), float(c[0])))
        assert np.array_equal(np.intersect1d(a[1], b[1]), pair.ties)
        if "search-high" in signs:
            search = signs["search-high"][k]
            assert search[0] < 0 and np.array_equal(np.intersect1d(a[1], search[1]), pair.ties)
            assert np.array_equal(np.intersect1d(signs["original-low"][k][1], search[1]), pair.ties)
        review.record("events", origin=origin, time=low, high=high.end.state.time, step=j,
                      low_min=a[0], high_min=b[0], rejected_min=c[0], relative=relative,
                      reissued=reissued, ref=oracle.end.time, ref_high=entries[0]["hi"],
                      ties=" ".join(map(str, pair.ties)), columns=" ".join(map(str, pair.pending)))
    for kind in ("reissued", "discarded", "search-high"):
        if kind not in probes:
            continue
        trial = probes[kind]
        for side, row in zip(("mid", "end"), rejected_pair(review.solver, review.old, trial)):
            stage = getattr(trial, side)
            fields = recover(review.solver, stage.state)
            checks = prior.section(o, review.solver, review.old, stage, fields, side == "mid")
            assert max(fields["momentum"], fields["divergence"]) < 1.e-13 and fields["gauge_Pa"] < 1.e-5
            review.record("restricted", step=j, stage=side, kind=kind, **row, **checks)


def audit_native(name):
    case, rest = name.split("-", 1)
    part, binary = rest.rsplit("-", 1)
    start = int(case[1:])
    spec = configuration(case[0])
    baseline = source/case[0]
    archived = part.startswith("w399-")
    ref = source/"windows"/part if archived else root/"windows"/(case+"-"+part)
    audit = Review(root, name, spec)
    audit.ref = ref
    folder, solver, o = audit.folder, audit.solver, audit.o
    restored = match(folder/"restored.bin", baseline/f"step{start:04d}.bin")
    previous = prior.read(folder/"restored.bin", o)
    oracle = audit.oracle(0)
    assert previous.end.state.time == oracle.end.time and not len(previous.pending)
    assert np.array_equal(oracle.pending, previous.pending)
    grid = np.loadtxt(folder/"partition.txt", ndmin=1)
    assert np.array_equal(grid, oracle.queue[:len(grid)])
    if archived and binary == "release":
        audit.record("identity", restored=restored, **compare_native(folder, source/part))
    expected = table(ref/"audit.csv")[1::2]
    assert len(expected) == len(audit.energy)
    previous_work = prior.ledger(baseline)[start]
    total = dict.fromkeys((*prior.external, "defect"), wide(0))
    oracle_total = total.copy()
    offset = total.copy()
    cursor = 0
    for j in range(start+1, max(audit.energy)+1):
        audit.j = j
        pair = prior.read(folder/f"step{j:04d}.bin", o)
        earlier, oracle = oracle, audit.oracle(j-start)
        audit.old = old = previous.end.state
        mid, end = pair.mid.state, pair.end.state
        assert old.time < end.time <= grid[cursor] <= audit.targets[previous.target]
        assert pair.retry == 0 and pair.target == previous.target+int(end.time == audit.targets[previous.target])
        added = np.setdiff1d(pair.end.labels, previous.end.labels)
        grant = np.isin(np.arange(o.nx), previous.pending)
        assert np.array_equal(added, np.flatnonzero(grant[o.x.cell]))
        assert np.all(end.birth[added] == old.time) and np.all(mid.birth[added] == old.time)
        assert np.array_equal(pair.pending, oracle.pending)
        if len(pair.pending):
            event(audit, pair, previous, oracle, j-start)
        replay = solver.trial(old, float(end.time), spec.shear(end.time), grant)
        rows, work, _ = prior.audit(spec, solver, old, recover(solver, old), mid, end)
        for k, key in enumerate(("mid", "end")):
            audit.stage = key
            stage = getattr(pair, key)
            checks = audit.check_stage(stage, oracle, old if k == 0 else mid, earlier, replay[k])
            values = dict(**rows[k], **work, **checks)
            assert all(values[q] < limit for q, limit in prior.bounds.items())
            assert values["min_C"] > 0 and values["slope"] > 0
            audit.record("gates", step=j, stage=key, **values)
        assert work["wall"] == 0 and audit.energy[j][0] == previous_work[0]
        for k, key in enumerate(prior.external):
            assert abs(audit.energy[j][k]-previous_work[k]-work[key]) < 1.e-9
        for k, key in enumerate(prior.storage):
            assert abs(audit.energy[j][k+3]-rows[-1][key]) < 1.e-9
        for key in total:
            total[key] += work[key]
            oracle_total[key] += wide(expected[j-start-1][key])
        shared = prior.common(end.time, oracle.end.time)
        if shared:
            for key in total:
                change = total[key]-oracle_total[key]
                audit.measure("interval", key, change-offset[key])
                audit.measure("cumulative", key, change)
                offset[key] = change
        reached = end.time == grid[cursor]
        assert reached or len(pair.pending)
        audit.record("intervals", step=j, end=end.time, requested=grid[cursor], dt=end.time-old.time,
                     pending=len(pair.pending), added=len(added), shared=int(shared), target=pair.target)
        cursor += int(reached)
        previous_work, previous = audit.energy[j], pair
    assert cursor == len(grid) and shared and not len(pair.pending)
    attempts, costs = collect(root, root, name, [(name, None)], 1, start)
    audit.results.update(attempts=attempts, cost=costs)
    audit.write()
    print(name, len(audit.energy), "pairs", len(audit.flags), "flags", audit.flags[:2], flush=True)


if __name__ == "__main__":
    for label in sys.argv[1:]:
        audit_native(label)
