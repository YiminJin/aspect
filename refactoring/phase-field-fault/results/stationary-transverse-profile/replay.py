"""Resolve first separations at +25 mm and trace jumps on D/128 clocks."""
from pathlib import Path
import sys
import numpy as np
from mechanics import D, beta4, c, orders, peak, table
from transient import Law, Operator, age, integrate, right_probe, sites


def face_histories(folder, n, profile):
    """Recover G times the F-weighted shear strain on both sides of a face.

    The endpoint inventory gives B U / c = f + slip / c, independently
    on each passive trace. Check it against the active elastic response.
    """
    op = Operator(folder, n, profile, profile, 4, "base", .08)
    right = op.count+op.face
    left = op.count+len(sites)+np.arange(len(right))
    mean = left+len(right)
    slip = np.zeros_like(op.s)
    readings = []

    def record(step, dt, parent, mid, end, velocity, theta):
        slip[:] += dt*velocity
        shear = end+slip/c
        assert peak(shear[mean]-.5*(shear[left]+shear[right])) < 1.e-9
        if step == 4*128:
            locked = beta4*op.J
            response = locked+op.Q@slip[:op.count]/c
            assert peak(shear-response) < 1.e-9
        readings.append(np.stack([shear[left], shear[right]]))

    run, _, _, fields = integrate(op, .009, 128, record)
    assert not run["exceeds"]
    traces = np.array(readings)
    location = np.argmax(abs(traces[:, 0]-traces[:, 1]), axis=0)
    for j, i in enumerate(location):
        l, r = left[j], right[j]
        lhs, rhs = fields[l-op.count], fields[r-op.count]
        yield dict(n=n, profile=profile, s_m=op.s[l], locked4_left_MPa=beta4*op.J[l],
                   locked4_right_MPa=beta4*op.J[r], max_jump_D=(i+1)/128,
                   left_MPa=traces[i, 0, j], right_MPa=traces[i, 1, j],
                   left_slip_um=lhs[0], right_slip_um=rhs[0], left_age_s=lhs[1], right_age_s=rhs[1],
                   left_peak_um_s=lhs[2], right_peak_um_s=rhs[2])


def history(folder, driving, feedback):
    op = Operator(folder, 96, driving, feedback, 4, "base", .08)
    j = op.count+right_probe
    records = []

    def collect(step, dt, parent, mid, end, velocity, theta):
        records.append([end[j], mid[j], velocity[j], theta[j]])

    run, _, _, _ = integrate(op, .009, 128, collect)
    force, mid, v, theta = np.array(records).T
    state = age(v, theta, D/128)
    slip = np.cumsum(v)*D/128
    speed = Law(.009).inverse(force, state)
    assert abs(slip[-1]-run["slip25_um"]) < 1.e-10 and abs(state[-1]-run["age25_s"]) < 1.e-12
    return dict(reaction_MPa=force, rate_um_s=speed, slip_um=slip, age_s=state,
                mid_rate_um_s=v, mid_MPa=mid), run


def first(mask):
    indices = np.flatnonzero(mask)
    return (indices[0]+1)/128 if len(indices) else ""


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    cases = [("flat", "flat"), ("taper", "taper"), ("control", "control")]
    cases.extend((a, b) for a in orders for b in orders if a != b)
    onset, selected = [], []
    for driving, feedback in cases:
        data, run = history(folder, driving, feedback)
        if driving == feedback == "flat":
            base = data
        key = dict(driving=driving, feedback=feedback)
        onset.append(dict(**key, work=run["work"], seconds=run["solve_s"],
            first_delta_MPa=data["reaction_MPa"][0]-base["reaction_MPa"][0],
            first_speed_D=first(abs(data["rate_um_s"])>=1),
            delta_slip_D=first(abs(data["slip_um"]-base["slip_um"])>=.01),
            delta_age_D=first(abs(data["age_s"]-base["age_s"])>=.01)))
        for t in [1, 2, 3, 3.5, 3.75, 4, 4.25, 5, 6, 7, 8, 9, 10, 13]:
            selected.append(dict(**key, end_D=t, **{k: v[int(t*128)-1] for k, v in data.items()}))
        print(onset[-1], flush=True)
    table(folder/"onset.csv", onset)
    table(folder/"events.csv", selected)
    rows = [row for n in (64, 96, 128) for name in orders for row in face_histories(folder, n, name)]
    table(folder/"faces.csv", rows)
