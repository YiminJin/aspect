"""Signed-A trajectories in µm, MPa, s, J/m. No production field inputs.

The Newton variable is asinh(V / scale). The dense Jacobian can be solved
directly or by residual corrections using its positive local diagonal.
Neither update divides by dR/dV. Both test the unscaled section equation.
"""
from pathlib import Path
import sys
import time
import numpy as np
from scipy.linalg import cho_solve
from space import (Grid, Projected, masks, Square, ref, D, probes, center,
                   memory, c, peak)
from study import initial_probe

eta = 4.2031734e-6
compression = 70.
b = .010


class Law:
    def __init__(self, a):
        self.a = a
        self.alpha = compression*a
        self.scale = 2*np.exp(-.75/a)
        self.largest_coordinate = 0.
        if not np.finfo(float).tiny < self.scale <= 2:
            raise ArithmeticError("Unrepresentable reference scale")

    def center(self, theta):
        value = self.scale*theta**(-b/self.a)
        if not np.all(np.isfinite(value) & (value > 0)):
            raise ArithmeticError("Unrepresentable state scale")
        return value

    def inverse(self, f, theta):
        """Invert instantaneous resistance at known age, including damping."""
        scale = self.center(theta)
        x = np.sign(f)*np.minimum(abs(f)/self.alpha, np.arcsinh(abs(f)/eta/scale))
        for _ in range(40):
            velocity = scale*np.sinh(x)
            residual = self.alpha*x+eta*velocity-f
            if peak(residual) < 1.e-12:
                return velocity
            x -= residual/(self.alpha+eta*np.hypot(scale, velocity))
        raise ArithmeticError("Instantaneous inversion")

    def midpoint(self, x, theta, h):
        # Dc = 1 µm. Use the exponential integral differentiated in log speed.
        # Keep a margin for multiplication by theta and for the Newton tangent.
        if not peak(x) < np.log(np.finfo(float).max)-2:
            raise ArithmeticError("Unrepresentable signed coordinate")
        self.largest_coordinate = max(self.largest_coordinate, peak(x))
        v = self.scale*np.sinh(x)
        dv = self.scale*np.cosh(x)
        mid = ref.age(v, theta, h)
        z = h*abs(v)
        state_slope = ((theta*(1-z)+h)*np.exp(-z)-mid)/mid
        scale = self.center(mid)
        f = self.alpha*np.arcsinh(v/scale)+eta*v
        df = (eta+(self.alpha+compression*b*state_slope)/np.hypot(v, scale))*dv
        return f, v, df, dv

    def solve(self, parent, h, rhs, guess, S=None, direct=False):
        def evaluate(x):
            f, v, df, dv = self.midpoint(x, parent.theta, h)
            change = f-parent.traction
            residual = (c*change if S is None else S@change)+h*v-rhs
            return f, v, df, dv, residual

        x = np.arcsinh(self.inverse(guess, parent.theta+h)/self.scale)
        values = evaluate(x)
        for _ in range(70):
            f, v, df, dv, residual = values
            error = peak(residual)
            if error < 1.e-11:
                return f, v, error
            diagonal = h*dv+c*df
            assert np.all(diagonal > 0)
            direction = residual/diagonal
            if S is not None and direct:
                direction = np.linalg.solve(S*df+np.diag(h*dv), residual)
            elif S is not None:
                for _ in range(40):
                    defect = residual-S@(df*direction)-h*dv*direction
                    if peak(defect) < 1.e-6*error:
                        break
                    direction += defect/diagonal
                else:
                    raise ArithmeticError("Tangent iteration")
            for j in range(40):
                test = x-direction*2.**(-j)
                if peak(test) >= np.log(np.finfo(float).max)-2:
                    continue
                candidate = evaluate(test)
                if np.linalg.norm(candidate[-1]) < np.linalg.norm(residual):
                    x, values = test, candidate
                    break
            else:
                raise ArithmeticError("Reduced descent")
        raise ArithmeticError("Section balance")


def advance(m, law, parent, end, direct=False, shift=None):
    """A supplied K-inverse shift includes the signed midpoint row error."""
    h = (end-parent.t)/2
    assert h > 0 and end <= ref.knots[ref.knots > parent.t][0]+1.e-16
    rhs = m.L*(ref.beta(end-h)-ref.beta(parent.t))
    offset = parent.offset
    if shift is not None:
        rhs += m.B@(shift-parent.offset)
        offset = 2*shift-parent.offset
    guess = parent.traction+cho_solve(m.cholesky, m.ds*rhs)
    f, v, residual = law.solve(parent, h, rhs, guess, m.S, direct)
    delta = 2*h*v
    state = ref.State(end, 2*f-parent.traction, ref.age(v, parent.theta, 2*h), parent.slip+delta,
                      parent.travel+abs(delta), parent.work+m.ds@(delta*f), offset)
    return ref.Return(state, v, f, residual)


def trajectory(m, key, split, direct=False):
    start = time.monotonic()
    law = Law(key["a"])
    parent = m.initial()
    probe = initial_probe()
    phases, trace = [], []
    sampled = instant = (0., 0.)
    error = work = 0.
    for end in np.arange(1, 13*split+1)*D/split:
        trial = advance(m, law, parent, end, direct)
        h = (end-parent.t)/2
        rhs = m.Lp*(ref.beta(end-h)-ref.beta(parent.t))-m.feedback@(trial.f-parent.traction)
        f, v, residual = law.solve(probe, h, rhs, probe.traction+rhs/c)
        probe = ref.State(end, 2*f-probe.traction, ref.age(v, probe.theta, 2*h),
                          probe.slip+2*h*v, probe.travel+2*h*abs(v), probe.work+2*h*v*f, None)
        parent = trial.end
        error = max(error, residual, trial.residual)
        rate = law.inverse(parent.traction, parent.theta)
        sampled = max(sampled, (peak(trial.v), (end-h)/D))
        instant = max(instant, (peak(rate), end/D))
        trace.append([parent.work, peak(parent.slip), parent.theta.min(), peak(rate),
                      *probe.slip[center], *probe.theta[center]])
        if end in ref.knots:
            phases.append(dict(**key, split=split, end_D=end/D, increment=parent.work-work,
                               slip_um=peak(parent.slip), age_s=parent.theta.min(), rate_um_s=peak(rate)))
            work = parent.work
    row = dict(**key, split=split, direct=int(direct), work=parent.work, slip_um=peak(parent.slip),
               age_s=parent.theta.min(), midpoint_um_s=sampled[0], midpoint_D=sampled[1],
               peak_um_s=instant[0], peak_D=instant[1], coordinate=law.largest_coordinate,
               defect_um=error, solve_s=time.monotonic()-start, MiB=memory())
    print(row, flush=True)
    positions = [dict(**key, split=split, s=s, slip_um=d, age_s=t, density=w)
                 for s, d, t, w in zip(probes, probe.slip, probe.theta, probe.work) if abs(s) <= .1]
    return row, phases, positions, np.array(trace)


def study(folder, n, local):
    folder.mkdir()
    runs, phases, profiles, checks = [], [], [], []
    order = 4 if local else 8
    if local:
        grid = Grid(n, order)
    for name, mask in (masks(n) if local else {"cartesian": None}).items():
        start = time.monotonic()
        if local:
            m = Projected(grid, mask)
            m.condense()
        else:
            m = Square(n, order, probes)
        setup = time.monotonic()-start
        for a in ([.009] if local else [.0137, .010, .009]):
            key = dict(n=n, order=order, space=name, a=a)
            for split in ([16, 32, 64] if a == .009 and n == 16 else [32]):
                row, increments, stations, trace = trajectory(m, key, split)
                runs.append(dict(**row, setup_s=setup))
                phases.extend(increments)
                profiles.extend(stations)
                np.save(folder/f"{name}-{a}-{split}.npy", trace)
                if not local and split == 32:
                    control, _, _, other = trajectory(m, key, split, direct=True)
                    diff = abs(trace-other)
                    assert peak(diff) < 1.e-6
                    checks.append(dict(**key, solve_s=control["solve_s"], work=peak(diff[:, 0]),
                                       slip_um=peak(diff[:, 1]), age_s=peak(diff[:, 2]),
                                       rate_um_s=peak(diff[:, 3]), probe=peak(diff[:, 4:])))
                    ref.table(folder/"direct.csv", checks)
                for table, data in [("runs", runs), ("phases", phases), ("probes", profiles)]:
                    ref.table(folder/f"{table}.csv", data)
        del m


if __name__ == "__main__":
    np.seterr(over="raise", invalid="raise", divide="raise")
    study(Path(sys.argv[1]), int(sys.argv[2]), "--edge" in sys.argv)
