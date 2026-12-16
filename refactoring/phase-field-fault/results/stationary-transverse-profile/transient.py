"""Integrate the locked-load and elastic-feedback form on fixed clocks."""
from pathlib import Path
import sys
import time
from types import SimpleNamespace
import numpy as np
from scipy.sparse import vstack
from mechanics import D, c, evaluate, memory, moderate, panels, peak, scales, table
from history import Law
from reduced import age, beta

# Common positions include both shoulders, central column faces, and both tips.
# The exact endpoints would require an exterior trace. Stay 5 mm inside.
sites = np.unique(np.round(np.r_[np.arange(-74, 75)*.005, np.arange(-11, 12)/32], 12))
right_probe = np.flatnonzero(sites == .025).item()
knots = np.array([0, 4, 8, 9, 13])


def read(folder, n, name, label="base"):
    with np.load(folder/"matrices"/f"{n}-{name}-{label}.npz") as values:
        return SimpleNamespace(**values)


def amplitudes(folder, label="base"):
    """One common scale factor per load. Freeze the N=64 flat calibration."""
    flat = read(folder, 64, "flat", "moderate" if label == "moderate" else "base")
    return flat.means[0]/flat.means


class Operator:
    def __init__(self, folder, n, driving, feedback, panel, label, scale):
        load = read(folder, n, driving, label)
        response = read(folder, n, feedback, label)
        lengths = moderate if label == "moderate" else scales
        col = int(np.flatnonzero(lengths == scale).item())
        self.amplitude = amplitudes(folder, label)[col]
        s, self.ds = panels(n, panel)
        self.count = len(s)
        active = evaluate(n, s)
        left = evaluate(n, sites, -1)
        right = evaluate(n, sites, 1)
        self.face = np.flatnonzero(abs(n*(sites+.375)-np.round(n*(sites+.375))) < 1.e-10)
        # Right-hand probes include every non-face site once. Additional
        # traces and averaged shear have their own age and traction histories.
        sample = vstack((active, right, left[self.face], .5*(left+right)[self.face]))
        self.s = np.r_[s, sites, sites[self.face], sites[self.face]]
        self.J = self.amplitude*(sample@load.J[:, col])
        self.Q = np.ascontiguousarray((sample@response.response@active.T)*self.ds)
        assert abs(sum(self.ds)-.75) < 1.e-13

    def solve(self, law, target, theta, h):
        """Return V and f for c(R-target)+h(V-QV)=0.

        Rows after count are passive. The tangent's local part is positive,
        even if the aged resistance slope is negative. Apply its inverse
        diagonally and iterate the small remaining elastic feedback.
        """
        x = np.arcsinh(law.inverse(target, theta+h)/law.scale)
        for iteration in range(24):
            force, v, df, dv = law.midpoint(x, theta, h)
            error = c*(force-target)+h*(v-self.Q@v[:self.count])
            norm = peak(error)
            if norm < 2.e-13:
                return force, v, norm, iteration
            diagonal = c*df+h*dv
            assert np.all(diagonal > 0) and np.isfinite(norm)
            x -= error/diagonal
        raise ArithmeticError(f"Signed midpoint solve stalled at {norm} um")


def integrate(op, a, split, observe=None):
    """Start from compatible prestress, with zero driving inventory."""
    start = time.monotonic()
    law = Law(a)
    dt = D/split
    h = dt/2
    active = slice(op.count)
    probe = slice(op.count, op.count+len(sites))
    theta = 1+.4*np.sin(10*np.pi*(op.s+.375)/.75)
    force, slip, density = np.zeros((3, len(theta)))
    rate, sample_rate, rate_time, sample_time = np.zeros((4, len(theta)))
    previous = 0.
    phases, clocks = [], []
    defect = 0.
    iterations = 0
    for step in range(1, 13*split+1):
        end = step*dt
        change = beta(end-h)-beta(end-dt)
        mid, v, residual, count = op.solve(law, force+op.J*change, theta, h)
        defect = max(residual, defect)
        iterations += count
        new_force = 2*mid-force
        new_theta = age(v, theta, dt)
        if observe is not None:
            observe(step, dt, force, mid, new_force, v, theta)
        assert np.all(new_theta > 0) and np.all(v*mid >= 0)
        force, theta = new_force, new_theta
        slip += dt*v
        density += dt*v*mid
        # Invert the endpoint law only for observation.
        speed = abs(law.inverse(force, theta))
        sample_time[abs(v) > sample_rate] = (end-h)/D
        rate_time[speed > rate] = end/D
        np.maximum(abs(v), sample_rate, out=sample_rate)
        np.maximum(speed, rate, out=rate)
        if step % (split//4) == 0:
            work = op.ds@density[active]
            j = probe.start+right_probe
            clocks.append([end/D, work, peak(speed[active]), peak(slip[active]), min(theta[active]),
                           slip[j], theta[j], speed[j], force[j]])
        if step in knots[1:]*split:
            phases.append(dict(end_D=int(end/D), work=work-previous, rate_um_s=peak(speed[active]),
                               slip_um=peak(slip[active]), age_s=theta[active].min()))
            previous = work
            if step == 8*split:
                rate8 = speed.copy()
                age8 = theta.copy()

    i = np.argmax(rate[active])
    j = np.argmax(sample_rate[active])
    ratio = dt*sample_rate[j]
    summary = dict(work=work, unload=phases[-1]["work"], slip25_um=slip[probe][right_probe],
                   age25_s=theta[probe][right_probe], rate25_um_s=rate[probe][right_probe],
                   max_slip_um=peak(slip[active]), min_age_s=min(theta[active]),
                   endpoint_um_s=rate[i], endpoint_D=rate_time[i], endpoint_s=op.s[i],
                   midpoint_um_s=sample_rate[j], midpoint_D=sample_time[j], midpoint_s=op.s[j],
                   travel=ratio, exceeds=int(ratio>.25), section_um=defect, corrections=iterations,
                   solve_s=time.monotonic()-start, MiB=memory())
    # Work density in J/m². Positions are passive and never enter the work sum.
    fields = np.column_stack([slip, theta, rate, rate_time, sample_rate, sample_time, density, rate8, age8])
    return summary, phases, np.array(clocks), fields[op.count:]


def cases(group, n):
    for name in ("flat", "taper", "control"):
        laws = [.0137, .009]
        if group == "base":
            splits = [128] if n == 128 else [32, 64, 128]
            if n in (64, 96):
                splits.append(256)
            for a in laws:
                for split in splits:
                    yield name, name, .08, 4, "base", a, split
        elif group == "order":
            for panel, label in [(8, "base"), (4, "normal"), (4, "bulk")]:
                for a in laws:
                    yield name, name, .08, panel, label, a, 128
        elif group == "peaks":
            for panel in ([8, 12] if name == "taper" else [8]):
                for a in laws:
                    yield name, name, .08, panel, "base", a, 128
        elif group == "cross":
            for other in ("flat", "taper", "control"):
                if other != name:
                    yield name, other, .08, 4, "base", .009, 128
        elif group == "wide":
            for scale in scales[1:]:
                for split in [128, 256]:
                    yield name, name, scale, 4, "base", .009, split
        elif group == "moderate":
            for scale in moderate[1:]:
                for split in [128, 256]:
                    yield name, name, scale, 4, "moderate", .009, split
        else:
            raise ValueError(group)


def study(folder, group, n):
    out = folder/f"{group}{n}"
    out.mkdir()
    results, increments = [], []
    for run, case in enumerate(cases(group, n)):
        name, other, scale, panel, label, a, split = case
        op = Operator(folder, n, name, other, panel, label, scale)
        key = dict(run=f"{group}{n}-{run}", n=n, driving=name, feedback=other, scale_m=scale,
                   panel=panel, rule=label, a=a, split=split)
        print(key, flush=True)
        result, pieces, clocks, fields = integrate(op, a, split)
        results.append(dict(**key, amplitude=op.amplitude, **result))
        increments.extend(dict(run=key["run"], **phase) for phase in pieces)
        print(result["work"], result["travel"], result["solve_s"], flush=True)
        np.savez(out/(key["run"]+".npz"), fields=fields, clocks=clocks, face=op.face)
        table(out/"runs.csv", results)
        table(out/"increments.csv", increments)


if __name__ == "__main__":
    np.seterr(over="raise", invalid="raise", divide="raise")
    study(Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]))
