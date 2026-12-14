"""Uniform Cartesian translation of a DGQ2 field in x. Test only."""
from pathlib import Path
from time import perf_counter
import sys

import numpy as np
from numpy.polynomial.legendre import leggauss, legvander

from check import write
from mobile import advect, along, bounded, moments, nodes, values, weights
from records import check, peak


PHASE_ROUNDOFF = 128*np.finfo(float).eps


def modal(u):
    return along(moments, along(moments, u), 3)


def evaluate(c):
    return along(values, along(values, c), 3)


def translate(u, motion, inlet=0., limit=False):
    """Integrate upstream and test polynomials on both donor overlaps.

    motion is in cell widths. The exterior is a known constant. The data
    layout is x cell, x point, y cell, y point. Use the diagonal Legendre
    mass on the receiver. Translation leaves transverse modes untouched.
    """
    whole = int(np.floor(motion))
    fraction = motion-whole
    z, w = leggauss(3)
    source = modal(u)
    result = np.zeros_like(source)
    for start, stop, offset in ((0., fraction, whole+1), (fraction, 1., whole)):
        if stop == start:
            continue
        x = start+(.5+.5*z)*(stop-start)
        test = legvander(2*x-1, 2)
        donor = legvander(2*(x+offset-motion)-1, 2)
        matrix = np.diag([1., 3., 5.]) @ (test.T*(w*(stop-start)/2)) @ donor
        upstream = np.roll(source, offset, axis=0)
        if offset:
            outside = slice(None, offset) if offset > 0 else slice(offset, None)
            upstream[outside] = 0.
            upstream[outside, 0, :, 0] = inlet
        result += along(matrix, upstream)
    return evaluate(bounded(result) if limit else result)


def range_check(u):
    """Independent Q2 enclosure from nodal data, without the limiter's modal hull.

    Interpolate at left, middle and right of subintervals using three native
    nodes. Bernstein b1 = 2*midpoint - (b0+b2)/2. Certify the full tensor
    product, and return a sampled witness if a negative value occurs.
    """
    cells = u.transpose(0, 2, 1, 3).reshape(-1, 6, 6)
    cells = cells[np.any(cells != 0., axis=(1, 2))]
    if len(cells) == 0:
        return dict(lower=0., upper=0., sampled_min=0.)
    sample = [0, 2, 5]
    data = cells[:, sample][:, :, sample]
    lo, hi, witness = np.inf, -np.inf, np.inf
    for pieces in (1, 32):
        points = np.linspace(-1, 1, 2*pieces+1)
        rule = np.vander(points, 3) @ np.linalg.inv(np.vander(nodes[sample], 3))
        hull = rule.copy()
        hull[1::2] = 2*rule[1::2]-.5*(rule[::2][1:]+rule[::2][:-1])
        for i in range(0, len(data), 64):
            batch = data[i:i+64]
            witness = min(witness, (rule @ batch @ rule.T).min())
        bounds = hull @ data @ hull.T
        low, high = bounds.min((1, 2)), bounds.max((1, 2))
        use = (low >= -PHASE_ROUNDOFF) & (high <= 1.+PHASE_ROUNDOFF) if pieces == 1 else np.ones(len(data), bool)
        lo = min(lo, low[use].min(initial=np.inf))
        hi = max(hi, high[use].max(initial=-np.inf))
        data = data[~use]
        if not len(data):
            break
    return dict(lower=min(lo, u.min()), upper=max(hi, u.max()), sampled_min=min(witness, u.min()))


def check_bounds(row):
    assert row["lower"] >= -PHASE_ROUNDOFF and row["upper"] <= 1.+PHASE_ROUNDOFF, row


def fit(edges, function, knots):
    """Best cell quadratics of continuous data in a separate monomial basis.

    Integrate the exact pieces, not the sampled receiver. Also integrate the
    squared representation error on the same cuts to avoid cancellation.
    """
    z, w = leggauss(5)
    gram = np.array([[1, 0, 1/3], [0, 1/3, 0], [1/3, 0, 1/5]])
    fitted, lost, norm = [], [], []
    for left, right in zip(edges, edges[1:]):
        cuts = sorted({left, right, *(k for k in knots if left < k < right)})
        a, b = np.array(cuts[:-1])[:, None], np.array(cuts[1:])[:, None]
        x = (a+b+(b-a)*z)/2
        dx = ((b-a)*w/2).ravel()
        y = function(x.ravel())
        basis = np.vander((2*x.ravel()-left-right)/(right-left), 3, increasing=True)
        coeff = np.linalg.solve(gram, basis.T @ (dx*y)/(right-left))
        fitted.append(coeff @ np.array([nodes*0+1, nodes, nodes**2]))
        lost.append(dx @ (basis @ coeff-y)**2)
        norm.append(dx @ (y*y))
    return np.array(fitted), sum(lost), sum(norm)


def timed(operation):
    elapsed = []
    for _ in range(3):
        start = perf_counter()
        result = operation()
        elapsed.append(perf_counter()-start)
    return result, 1000*np.median(elapsed)


def errors(field, best, target, area, loss, initial, net_flux):
    delta = field-best
    coeff = modal(delta)
    diff = np.max(abs(coeff), axis=(1, 3))
    # Orthogonality gives the continuous squared error as projection loss
    # plus the squared distance between the two discrete polynomials.
    rms = np.sqrt((loss+np.sum(area*delta**2))/area.sum())
    means = modal(field)[:, 0, :, 0]
    exact_means = modal(best)[:, 0, :, 0]
    row = dict(mass=np.sum(area*(field-initial))-net_flux, **range_check(field),
               affected_cells=int((diff > 1.e-12).sum()), mean=peak(coeff[:, 0, :, 0]),
               first=peak(coeff[:, 1, :, 0]), second=peak(coeff[:, 2, :, 0]),
               extra_cells=int(((means > 1.e-13) & (exact_means <= 1.e-13)).sum()),
               extra_nodes=int(((field > 1.e-13) & (target == 0.)).sum()),
               peak=peak(field-target), rms=rms, best_rms=np.sqrt(loss/area.sum()))
    return row


def controls():
    from finite_slip import BREAKS, spline
    rows = []
    # Unit square with known inflow. Reflect the physical
    # polynomial and upwind direction together for right-to-left flow.
    def polynomial(x):
        return .2+.1*x+.05*x**2

    def primitive(x):
        return .2*x+.05*x**2+.05*x**3/3

    for n in (32, 64, 128):
        edges = np.arange(n+1)/n
        x = edges[:-1, None]+(nodes+1)/(2*n)
        shape = (n, 6, 1, 6)
        area = np.broadcast_to(weights[:, None, None]*weights/(4*n), shape)
        for name, f, cuts, inlet in [
            ("constant", lambda x: np.full_like(x, .375), [], .375),
            ("quadratic", polynomial, [], .2),
            ("edge", lambda x: .4*spline(8*(x-.5)), .5+BREAKS/8, 0.),
        ]:
            for dx in (.03, -.03):
                motion = dx*n
                steps = int(np.ceil(abs(motion)*10))
                coordinate = (lambda x: x) if dx > 0 else (lambda x: 1-x)
                def expand(u):
                    return np.broadcast_to(u[:, :, None, None], shape)
                initial = expand(f(coordinate(x)))
                true = expand(f(coordinate(x-dx)))
                receiver_cuts = [coordinate(k)+dx for k in cuts]
                best, loss, _ = fit(edges, lambda u: f(coordinate(u-dx)), receiver_cuts)
                best = expand(best)
                incoming = outgoing = abs(dx)*inlet
                padding = 0
                data = initial
                if name == "quadratic":
                    # A stage reads one upstream neighbor. Pad beyond the
                    # entire numerical domain of dependence to prescribe the
                    # true time-varying inlet without changing Stage 3 DG.
                    padding = 3*steps+1
                    outside = (np.arange(-padding, 0)[:, None]+(nodes+1)/2)/n
                    upstream = np.broadcast_to(f(outside)[:, :, None, None], (padding, 6, 1, 6))
                    data = np.concatenate((upstream, initial)) if dx > 0 else np.concatenate((initial, upstream[::-1, ::-1]))
                    incoming = primitive(0.)-primitive(-abs(dx))
                    outgoing = primitive(1.)-primitive(1.-abs(dx))

                def move(method, limited):
                    if method == "DG":
                        u = data if dx > 0 else data[::-1, ::-1]
                        field = advect(u, abs(motion), steps, inlet, limited)
                        if dx < 0:
                            field = field[::-1, ::-1]
                    else:
                        field = translate(data, motion, inlet, limited)
                    return field[padding:] if dx > 0 else field[:n]

                for method in ("DG", "overlap"):
                    for limited in (False, True):
                        result, ms = timed(lambda: move(method, limited))
                        row = errors(result, best, true, area, loss, initial, incoming-outgoing)
                        rows.append(dict(case=name, cells=n, shift_m=dx, method=method, bounded=int(limited),
                                         in_m2=incoming, out_m2=outgoing, ms=ms, **row))
                        assert abs(row["mass"]) < 1.e-11
                        if limited:
                            check_bounds(row)
                        if method == "overlap":
                            check(row["mean"], 0.)
                            if not limited:
                                check(result, best)
                            else:
                                check(modal(result)[:, 0, :, 0], modal(best)[:, 0, :, 0])
                        if name in ("constant", "quadratic"):
                            check(result, true)
    assert any(r["sampled_min"] < -1.e-6 for r in rows if r["method"] == "overlap" and r["case"] == "edge")
    return rows


if __name__ == "__main__":
    write(Path(sys.argv[1])/"controls.csv", controls())
