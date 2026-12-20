"""Exact signed splits of loading errors. Force terms use Pa, consistency terms use m."""
import sys
import numpy as np

from fe_stream import established, knots, peak, read, root, wide, write
from signals import block, clocks
from stages import a, b, Dc, eta, compression


def resistance(v, theta):
    factor = np.exp((.75+b*np.log(theta*1.e-6/Dc))/a)/2.e-6
    return compression*a*np.arcsinh(v*factor)+eta*v


def split(x, y):
    C, D, U, theta, travel, F, v = x.astype(wide)
    c, d, u, age, length, f, speed = y.astype(wide)
    age_first = resistance(v, theta)-resistance(v, age)
    age_last = resistance(speed, theta)-resistance(speed, age)
    age_effect = (age_first+age_last)/2
    rate_effect = (resistance(v, theta)-resistance(speed, age))-age_effect
    assert abs(age_effect+rate_effect-(F-f)) < 1.e-4
    mean = (C+c)/2
    terms = dict(moment=D-d, compliance=-(C-c)*(F+f)/2, stored_slip=-(U-u))
    assert abs(sum(terms.values())-mean*(F-f)) < 1.e-15
    return dict(force=F-f, rate_effect=rate_effect, age_effect=age_effect, order_spread=age_first-age_last,
                change=v-speed, V=v, theta=theta, age_gap=theta-age,
                travel_gap=travel-length, mean_C=mean, **terms)


def investigate(left, right):
    rows = []
    previous = None
    signs = np.zeros(972, np.uint8)
    for k in range(1, 101):
        x, y = block(left, k, True), block(right, k, True)
        p, q = clocks(x.t, y.t)
        f = abs(x.x[p, 5]-y.x[q, 5])
        v = abs(x.x[p, 6]-y.x[q, 6])
        usage = v/(1.e-8+1.e-4*np.maximum(abs(x.x[p, 6]), abs(y.x[q, 6])))
        moves = x.signs[:, 0]
        switches = np.unpackbits(moves ^ np.r_[signs[None, :], moves[:-1]], axis=1).sum(axis=1)
        pred = x.x[0] if previous is None else previous
        history = np.concatenate([pred[None, :], x.x])
        for name, field in zip(("force", "speed", "mixed"), (f, v, usage)):
            i, j = np.unravel_index(field.argmax(), field.shape)
            t = x.t[p[i]]
            err = split(x.x[p[i], :, j], y.x[q[i], :, j])
            rates = history[:, 6, j]
            ages = history[:, 3, j]
            times = np.r_[knots[k-1], x.t]
            secant = np.diff(rates)/np.diff(times)
            rows.append(dict(run=left, other=right, knot=k, time=t, key=established[j], test=name,
                             usage=usage[i, j], elapsed=t-knots[k-1], switches=switches.sum(),
                             max_acceleration=peak(secant), initial_rate=rates[0], final_rate=rates[-1],
                             max_age_rate=peak(1-abs(rates)*ages/Dc),
                             age_change=ages[-1]-ages[0], dt=x.rows[p[i]]["dt"], **err))
        previous = x.x[-1]
        signs = moves[-1]
    write(root/f"{left}-{right}_split.csv.gz", rows)


if __name__ == "__main__":
    for pair in sys.argv[1:]:
        investigate(*pair.split(":"))
