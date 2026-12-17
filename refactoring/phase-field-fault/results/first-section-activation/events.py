"""Equality, event location, clock ownership and a native-array restart."""
from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np

from obstacle import Obstacle, Phase, cohesion
from ramp import State, pre_event, trial, aged_slope, resistance, fields
from midpoint import age_after
from front import save


def checkpoint(path, state):
    """Round-trip all independent data. Z and A follow algebraically from the state."""
    data = vars(state).copy()
    phase = data.pop("phase")
    arrays = {}
    if phase:
        data["phase"] = dict(p=phase.p, surface=phase.surface, rows=phase.rows)
        arrays = dict(D=phase.D, y=phase.y)
    np.savez(path, metadata=json.dumps(data), **arrays)
    with np.load(path, allow_pickle=False) as archive:
        restored = json.loads(str(archive["metadata"]))
        if "phase" in restored:
            D, y = archive["D"], archive["y"]
            D.setflags(write=False)
            y.setflags(write=False)
            restored["phase"] = Phase(D, y, **restored["phase"])
    return State(**restored)


def identical(one, two):
    assert replace(one, phase=None) == replace(two, phase=None)
    if one.phase:
        assert np.array_equal(one.phase.D, two.phase.D)
        assert np.array_equal(one.phase.y, two.phase.y)
        assert (one.phase.p, one.phase.surface, one.phase.rows) == (
            two.phase.p, two.phase.surface, two.phase.rows)
    else:
        assert two.phase is None


def cases(folder, N):
    ob = Obstacle(128)

    def record(name, state, fraction="", rejected=0):
        if state.age is None:
            assert state.phase is None and not state.U and not state.f and not state.travel
            assert not state.starts and not state.updates and not state.birth
            assert all(not array.any() for array in fields(ob, state))
        else:
            assert state.starts == 1 and state.updates > 0 and state.U > 0
            assert state.phase.D.max() > 0 and not state.phase.D.flags.writeable
        return dict(N=N, case=name, fraction=fraction, time=state.time, S=state.S,
                    directional=ob.intact(state.S) if state.age is None else "",
                    birth=state.birth, age=state.age, starts=state.starts, updates=state.updates,
                    rejected=rejected, U=state.U, V=state.V, travel=state.travel,
                    peak=float(state.phase.D.max()) if state.phase else 0.,
                    elastic=state.elastic, wall=state.wall)

    virgin = State()
    equality = pre_event(ob, virgin, 90.)
    assert equality.S == 85 and equality.time == .03
    yield record("equality", equality)
    held = pre_event(ob, equality, equality.S, 1.)
    yield record("hold_at_equality", held)
    unloaded = pre_event(ob, held, virgin.S)
    assert unloaded.wall == 0.
    yield record("unload", unloaded)
    # Counterexample to using accurate event location as an integration check.
    coarse, _ = trial(ob, N, equality, 90.)
    yield record("single_outgoing_step", coarse, .75)

    end = 85.0625
    clean, _ = trial(ob, N, equality, end)
    for name, left in (("before_midpoint", 84.96875), ("midpoint", 84.9375),
                       ("after_midpoint", 84.8125), ("boundary", 85.)):
        start = pre_event(ob, virgin, left)
        root = pre_event(ob, start, end)
        assert root.age is None and root.S == equality.S
        accepted, _ = trial(ob, N, root, end)
        assert abs(root.time-equality.time) < 1.e-16
        identical(replace(accepted, time=clean.time, birth=clean.birth,
                          elastic=clean.elastic, wall=clean.wall), clean)
        assert abs(accepted.wall-clean.wall) < 1.e-12
        yield record(name, accepted, (root.S-left)/(end-left))

    for delay in (.25, 100.):
        wait = pre_event(ob, pre_event(ob, virgin, 80.), 80., delay)
        yield record("wait", wait)
        start = pre_event(ob, wait, end)
        candidate, _ = trial(ob, N, start, end)
        assert abs(candidate.birth-clean.birth-delay) < 2.e-14
        identical(replace(candidate, time=clean.time, birth=clean.birth,
                          elastic=clean.elastic, wall=clean.wall), clean)
        yield record("after_wait", candidate)

    # Reject an otherwise valid post-event step after both solves. No trial owns
    # the accepted parent. Restart across the split and again immediately after.
    before = checkpoint(folder/f"intact-{N}.npz", equality)
    rejected, _ = trial(ob, N, equality, 85.125)
    assert rejected.U > clean.U
    identical(before, equality)
    retry, _ = trial(ob, N, equality, end)
    identical(retry, clean)
    yield record("retry", retry, rejected=1)
    restarted, _ = trial(ob, N, before, end)
    identical(restarted, clean)
    after = checkpoint(folder/f"formed-{N}.npz", restarted)
    identical(after, clean)
    continued, _ = trial(ob, N, after, 85.125)
    direct, _ = trial(ob, N, clean, 85.125)
    identical(continued, direct)
    identical(after, restarted)
    assert continued.updates == 2 and continued.age > after.age
    yield record("restart", continued)

    for eps in (5., .1, .001, 1.e-7, 1.e-11):
        start = pre_event(ob, virgin, cohesion-3*eps)
        target = cohesion+eps
        root = pre_event(ob, start, target)
        assert abs(root.time-.03) < 1.e-15
        formed, _ = trial(ob, N, root, target)
        yield record(f"split_{eps}", formed, (root.S-start.S)/(target-start.S))


def tangent():
    parent = State(age=1.01)
    for N, h, V in ((70, .0001, 3.e-22), (70, .0003, 5.), (6, .0002, 290.)):
        def reaction(v):
            return resistance(N, v, age_after(parent, h, v, True))
        slope = aged_slope(N, parent, h, V)
        frozen = aged_slope(N, replace(parent, age=age_after(parent, h, V, True)), 0., V)
        for relative in (1.e-3, 1.e-4, 1.e-5):
            delta = relative*V
            numerical = (reaction(V+delta)-reaction(V-delta))/(2*delta)
            error = abs(numerical/slope-1)
            if relative == 1.e-4:
                assert error < 1.e-8
                if V > 1:
                    assert abs(numerical/frozen-1) > .001
            yield dict(N=N, h=h, V=V, step=relative, slope=slope, relative=error,
                       frozen=abs(numerical/frozen-1))


if __name__ == "__main__":
    out = Path(sys.argv[1])
    save(out, "events", [row for N in (6, 70) for row in cases(out.parent, N)])
    save(out, "age", list(tangent()))
