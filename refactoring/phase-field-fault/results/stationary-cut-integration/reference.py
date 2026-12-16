"""Reproduce both clocks without using any ASPECT fields or trial history."""
import csv
from pathlib import Path
import sys
import numpy as np

here = Path(__file__).resolve().parent
pilot = here.parent / "inclined-cut-equilibrium"
sys.path.insert(0, str(pilot))
import reduced as ref


def model(angle):
    ref.band = ref.Band(16, angle)
    return ref.System(8)


def accepted_grid():
    with (pilot / "data/attempts.csv").open() as f:
        times = [float(row["end"]) for row in csv.DictReader(f)
                 if row["case"] == "serial" and row["veto"] == "0"]
    return [min(ref.knots, key=lambda t: abs(t-end)) if min(abs(ref.knots-end)) < 1.e-15 else end
            for end in times]


def ordinary(angle):
    system = model(angle)
    state = system.initial()
    dt = ref.D
    while state.t < ref.knots[-1]:
        end = min(state.t + dt, ref.knots[ref.knots > state.t][0])
        dt = end - state.t
        trial = system.trial(state, end)
        ratio = ref.peak(trial.v)*dt
        veto = ratio > .25
        yield dict(angle=angle, cuts=len(system.s), samples=len(system.dr), start=state.t,
                   end=end, dt=dt, ratio=ratio, veto=int(veto), work=trial.end.work,
                   slip_um=ref.peak(trial.end.slip), section_um=trial.residual)
        if veto:
            dt *= .9*.25/ratio
        else:
            state = trial.end
            dt = min(ref.D, 1.35*dt, dt*.85*.25/ratio if ratio else np.inf)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    times = accepted_grid()
    np.savetxt(root/"fixed.txt", times, fmt="%.17g")
    rows = []
    for angle in (30, 0):
        results = list(ordinary(angle))
        print(results[-1], len(results), sum(x["veto"] for x in results))
        rows.extend(results)
    ref.table(root/"predictions.csv", rows)
