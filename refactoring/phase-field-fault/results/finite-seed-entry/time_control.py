"""Stage 18A ramp. Limit variation of the asinh argument including the midpoint."""
import csv
from math import sinh
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"first-section-activation"))
from ramp import State, pre_event, trial, a, radiation
from obstacle import Obstacle
from front import save


def run(N, reference, cap, steps):
    mesh = Obstacle(128)
    state = pre_event(mesh, State(), 90.)
    maximum = count = discarded = 0
    argument = 0.
    width = 5/steps
    while state.S < 90:
        candidate, stages = trial(mesh, N, state, min(90., state.S+width))
        mid, end = [(r["f"]-radiation*r["V"])/(N*a) for r in stages]
        variation = abs(mid-argument)+abs(end-mid)
        if cap and variation > cap:
            width /= 2
            discarded += 1
            continue
        maximum = max(maximum, variation)
        count += 1
        state, argument = candidate, end
    z = 5/(2*count*N*a)
    return dict(N=N, cap=cap, steps=count, discarded=discarded, maximum=maximum,
                U_nm=state.U*1000, V_um_s=state.V, fraction=state.U/reference,
                linear=z/sinh(z), defect=state.defect)


if __name__ == "__main__":
    ref = Path(__file__).resolve().parents[1]/"first-section-activation/data/continuous.csv"
    with ref.open() as stream:
        values = {int(row["N"]): float(row["U"]) for row in csv.DictReader(stream)
                  if row["order"] == "48" and float(row["S"]) == 90.}
    rows = [run(N, values[N], cap, parts) for N in (6, 70)
            for cap, parts in [(0., 1), (0., 8), (.2, 1), (.1, 1)]]
    assert all(r["maximum"] <= r["cap"] and abs(1-r["fraction"]) < .002
               for r in rows if r["cap"])
    save(Path(sys.argv[1]), "scalar", rows)
