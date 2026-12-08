"""Receiving-slab midpoint virtual work, strip impedance and direction from the arriving tensor."""
import argparse
import csv
import math
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

DT = .01
H = DT / 2
SPEED = 6.
G = 1e5
B = 1 / (1 + H*G/1e8)
IMPEDANCE = 1000.
# AT1 Kf = Gc/(8/3*ell); m = 2 G Kf / cohesion².
M = 2*G*(26.6666666667/(8/3*.25))/1e8


def table(output, pattern, keys):
    records = {}
    for path in sorted(output.glob(pattern)):
        with path.open() as stream:
            for row in csv.DictReader(stream):
                key = tuple(row[k] for k in keys)
                if key in records:
                    raise ValueError(f"Repeated {key} in {path}")
                records[key] = {k: float(v) for k, v in row.items() if k not in keys}
    if not records or not all(math.isfinite(v) for row in records.values() for v in row.values()):
        raise ValueError(f"Missing or nonfinite values in {pattern}")
    return records


def incoming_tensor(x, translate, ramp):
    # Strong P2 derivative on a unit cell at 0,1/2,1. The left face lift
    # is M^{-1} times evaluation at 0 (mass from exact polynomial integration).
    derivative = np.array([[-3, 4, -1], [-1, 0, 1], [1, -4, 3]])
    lift = np.array([9., -1.5, 3.])
    initial = np.array([15., -8., 30.])
    old = np.broadcast_to(initial, (2, 3, 3)).copy()

    def action(a, time):
        incoming = np.stack((initial+time*ramp, a[0,-1]))
        return SPEED*(-derivative @ a + lift[None,:,None]*(incoming-a[:,0])[:,None,:])

    if translate:
        stage = old + DT*action(old, 0.)
        stage = .75*old + .25*(stage+DT*action(stage, DT))
        old = old/3 + 2/3*(stage+DT*action(stage, H))
    cell = (x >= 1).astype(int)
    z = x-cell
    basis = np.stack(((1-z)*(1-2*z), 4*z*(1-z), z*(2*z-1)), axis=1)
    return np.einsum('qi,qij->qj', basis, old[cell])


def predicted(points, gradients, phi0, angle, translate, ramp):
    x, y, area, phi1 = (points[:,i] for i in range(4))
    xx, yy, xy = incoming_tensor(x, translate, ramp).T
    ux, vx, uy, vy = gradients.T
    div3 = (ux+vy)/3
    xx = B*(xx+2*G*H*(ux-div3))
    yy = B*(yy+2*G*H*(vy-div3))
    xy = B*(xy+G*H*(vx+uy))
    phi = (phi0+phi1)/2
    n, d = M*phi*(1+phi), (1-phi)**2
    fraction, locked = n/(n+d), d/(n+d)
    kernel = np.maximum(0, 1-((x-.74)**2+(y-.5)**2)/.5**2)**2

    def response(beta):
        shear = .5*(yy-xx)*math.sin(2*beta)+xy*math.cos(2*beta)
        weight = area*math.cos(beta)*fraction/(G*B*H)
        rate = np.dot(weight,shear)/(1+sum(weight)*IMPEDANCE)
        excess = shear-IMPEDANCE*rate
        work = np.dot(area, xy-fraction*excess*math.cos(2*beta))
        score = np.dot(area*kernel, (locked*excess)**2)
        return rate, work, score

    # Independent pointwise score. Scan for all peaks before polishing.
    grid = np.linspace(-math.pi/4, math.pi/4, 257)
    scores = [response(a)[2] for a in grid]
    k = np.argmax(scores)
    if k in (0,len(grid)-1):
        raise ValueError("Independent maximum lies outside the supported sector")
    peak = minimize_scalar(lambda a: -response(a)[2], bounds=grid[k-1:k+2:2],
                           method="bounded", options={"xatol": 1e-14}).x
    return (*response(angle)[:2], peak)


def check(output, uniform, stationary):
    ramp = np.zeros(3) if uniform else np.array([50000., 0., 30000.])
    points = table(output, 'points-0001-r*.csv', ('cell','q'))
    initial = table(output, 'points-0000-r*.csv', ('cell','q'))
    grads = table(output, 'parcel-0001-r*.csv', ('cell','q'))
    section = table(output, 'sections-0001.csv', ('section',))[('1',)]
    if initial.keys() != points.keys() or initial.keys() != grads.keys():
        raise ValueError("Native identities differ between the initial and accepted outputs")

    keys = sorted(k for k in points if points[k]['section'] == 1)
    p = np.array([[points[k][v] for v in ('x','y','weight','phi')] for k in keys])
    d = np.array([[grads[k][v] for v in ('ux','vx','uy','vy')] for k in keys])
    phi0 = np.array([initial[k]['phi'] for k in keys])
    if not all(1 < x < 2 for x in p[:,0]) or abs(sum(p[:,2])-1) >= 1e-12:
        raise ValueError("Incorrect receiving slab or area")
    if any(abs(row['tauzz']+7) > 1e-10 for row in initial.values()):
        raise ValueError("Initial out-of-plane deviator differs from -7 Pa")
    if any(abs(row['tauzz']+row['tauyy']+row['tauxx']) > 1e-9 for row in points.values()):
        raise ValueError("Accepted plane-strain deviator has nonzero trace")

    observed = np.array([section['V'], float((output/'parcel-work-0001.txt').read_text()), section['beta']])
    reference = np.array(predicted(p,d,phi0,section['beta'],True,ramp))
    local = np.array(predicted(p,d,phi0,section['beta'],False,ramp))
    print('quantity                     measured            arriving              stale')
    for name, a, b, c in zip(('strip rate (m/s)','momentum (Pa m^2)','peak angle (rad)'),observed,reference,local):
        print(f'{name:23} {a:19.12g} {b:19.12g} {c:19.12g}')
    # Check that slip history advances only by the solved whole-step rate.
    if not stationary and abs(section['slip'] - DT*reference[0]) > 1e-12:
        raise ValueError("Published signed slip disagrees with integrated arriving rate")
    tol = np.array([1e-11,1e-8,2e-7])
    err = np.abs(observed-(local if stationary else reference))
    if not np.all(np.isfinite(err) & (err<=tol)):
        raise ValueError(f'Failed receiving-slab comparison: {err} vs {tol}')
    if not uniform and not np.all(np.abs(reference-local) > 10*tol):
        raise ValueError('Receiving action did not discriminate all three observables')
    return observed,reference,local


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--uniform',action='store_true',help='the exterior equals the initial prestress')
    parser.add_argument('--stationary-reference',action='store_true',help='check the stationary-tensor negative control')
    args = parser.parse_args()
    check(args.output,args.uniform,args.stationary_reference)
