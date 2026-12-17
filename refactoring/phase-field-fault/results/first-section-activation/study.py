"""Matched physical clocks, shortened marker trials and independent refinements."""
from pathlib import Path
import sys

from scipy.optimize import brentq

from obstacle import Obstacle, branch, unit
from continuous import check, marker, ramp, clocks
from ramp import State, pre_event, trial
from experiments import K, Case
from front import save
import midpoint


def locate(ob, N, parent, target):
    """Replay from the same parent. Do not fragment the regular clock grid."""
    trials = 0
    def crossing(S):
        nonlocal trials
        if S == parent.S:
            return parent.U-marker
        trials += 1
        return trial(ob, N, parent, S)[0].U-marker
    S = brentq(crossing, parent.S, target, xtol=1.e-14)
    state, stages = trial(ob, N, parent, S)
    assert abs(state.U-marker) < 1.e-13
    return state, stages, trials+1


def sample(state, ref):
    comparison = dict(label=ref["label"], time=state.time, S=state.S, T=state.T, U=state.U,
                      V=state.V, age=state.age, f=state.f, travel=state.travel,
                      local=state.local_travel, p=state.phase.p,
                      time_error=state.time-ref["time"], T_error=state.T-ref["T"],
                      U_relative=state.U/ref["U"]-1, V_relative=state.V/ref["V"]-1,
                      age_error=state.age-ref["age"])
    if ref["label"] == "clock":
        assert abs(comparison["time_error"]) < 2.e-13
    assert abs(state.local_travel/state.U-1) < 2.e-10
    device = (state.T**2-70.**2)/(2*K)
    ledger = state.wall-device-state.spring-state.surface-state.friction-state.damping
    assert abs(ledger-state.defect) < 1.e-9
    return dict(**comparison, elastic=state.elastic, wall=state.wall, device=device,
                slip_work=state.slip_work, spring=state.spring, surface=state.surface,
                friction=state.friction, radiation=state.damping, defect=state.defect,
                ledger_error=ledger-state.defect, rejected=0, updates=state.updates)


def diagnostics(stages):
    # Accumulate extrema over both stages of every accepted regular step.
    maxima = ("relative", "residual_m", "rate_error", "free_scaled", "normalization",
              "free_J_m2", "projection", "phase_work_J_m2", "weakening", "identity", "device")
    minima = ("min_bound_J_m2", "min_bound_scaled", "denominator", "intact_points")
    extremes = {key: max(abs(row[key]) for row in stages) for key in maxima}
    extremes.update({key: min(row[key] for row in stages) for key in minima})
    difference = max(abs(row["p"]-branch.reduction(row["U"])*unit/row["U"]) for row in stages)
    return dict(**extremes, solves=sum(row["solves"] for row in stages),
                corrections=sum(row["corrections"] for row in stages), p_fit_error=difference)


def run(out, reference):
    results, checks, records, trace, paired = [], [], [], [], []
    for N in clocks:
        cap = .0625 if N == 6 else .25
        for n, step in [(32, cap), (64, cap), (256, cap)]+[(128, cap/2**i) for i in range(4)]:
            ob = Obstacle(n)
            state = pre_event(ob, State(), 90.)
            event = state.S
            assert state.age is None and ob.intact(event) == 0.
            steps = round((clocks[N][-1]-event)/step)
            case = Case("A", ramp, "formation")
            reduced = midpoint.State(0., 1., 0.)
            meta = dict(N=N, cells=n, cap=step)
            all_stages = []
            searches = 0
            for j in range(steps):
                parent = state
                S = event+(j+1)*step
                state, stages = trial(ob, N, parent, S)
                all_stages.extend(stages)
                if N == 70:
                    reduced, _ = midpoint.step(case, reduced, j*step, ramp, step/ramp, True)
                if parent.U < marker <= state.U:
                    target, final, searches = locate(ob, N, parent, S)
                    ref = reference[N, "10nm"]
                    results.append(dict(**meta, **sample(target, ref)))
                    if n == 128 and step == cap/8:
                        records.extend(dict(N=N, sample="10nm", **row) for row in final)
                if n == 128 and step == cap/8:
                    if j == 0 or S in clocks[N]:
                        records.extend(dict(N=N, sample="regular", **row) for row in stages)
                    if j == 0 or (j+1) % 4 == 0 or S in clocks[N]:
                        trace.append(dict(N=N, time=state.time, S=S, T=state.T, U=state.U,
                                          V=state.V, age=state.age, peak=float(state.phase.D[-1])))
                if S in clocks[N]:
                    ref = reference[N, S]
                    results.append(dict(**meta, **sample(state, ref)))
                    if N == 70:
                        speed = midpoint.balance(case, S-event, reduced, True)
                        paired.append(dict(**meta, S=S, U=reduced.U, V=speed, age=reduced.age,
                                           U_relative=state.U/reduced.U-1, V_relative=state.V/speed-1,
                                           age_error=state.age-reduced.age))
            assert searches and state.starts == 1 and state.updates == steps
            checks.append(dict(**meta, steps=steps, marker_trials=searches, **diagnostics(all_stages)))
            print(meta, steps, state.U, state.V, flush=True)
    save(out, "comparison", results)
    save(out, "checks", checks)
    save(out, "stages", records)
    save(out, "trajectory", trace)
    save(out, "paired", paired)
    assert max(row["wrong_C_m"] for row in records) > 1.e-13
    for N in clocks:
        fine = [row for row in results if row["N"] == N and row["cells"] == 128]
        for S in clocks[N]:
            data = [row for row in fine if row["S"] == S]
            assert len(data) == 4
            ratios = [abs(x["U_relative"]/y["U_relative"]) for x, y in zip(data, data[1:])]
            assert min(ratios) > 3.5 and max(ratios) < 4.5
            assert abs(data[-1]["U_relative"]) < .0005
        events = [row for row in fine if row["label"] == "10nm"]
        assert abs(events[-1]["T_error"]) < .0001
    assert max(abs(row["U_relative"]) for row in paired if row["cells"] == 128) < 1.e-8


if __name__ == "__main__":
    out = Path(sys.argv[1])
    references = check(out)
    run(out, {(row["N"], row["S"] if row["label"] == "clock" else "10nm"): row
              for row in references})
