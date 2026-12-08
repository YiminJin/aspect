"""Evaluate both accepted angles on each captured decision field in physical units."""
import argparse
import csv
import sys
from pathlib import Path

import mpmath as mp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4]/"benchmarks/growing_fault"))
from transport.cartesian import basis


def binary(value):
    return mp.mpf(float(value))


def rows(directory, step):
    with (directory/f'sections-{step:04}.csv').open() as stream:
        return {int(r['section']): r for r in csv.DictReader(stream)}


def reference(directory, call, section, magnitude):
    points, counts = {}, []
    for shard in sorted(directory.glob(f'direction-{call}-r*')):
        count = 0
        for line in shard.read_text().splitlines():
            k, cell, q, *fields = line.split()
            if int(k) != section:
                continue
            area, kernel, phi, u, v = map(binary, fields)
            phi = min(1, max(0, phi))
            n, d = magnitude*phi*(1+phi), (1-phi)**2
            w = area*kernel*(d/(n+d))**2
            assert (cell, q) not in points
            points[cell,q] = (area*n/(n+d), w, u, v)
            count += int(w > 0)
        counts.append(count)
    return list(points.values()), counts


def values(points, beta, h, width, pressure, age):
    s, c = mp.sin(2*beta), mp.cos(2*beta)
    resolved = [(a, w, u*s+v*c) for a, w, u, v in points]
    force = 0
    if age is not None:
        # Loaded-remesh RSF input. Solve V + mobility*f(V) = free by bisection.
        scale = mp.mpf(10)**6*h/(1+h/100)*width/mp.cos(beta)
        mobile = mp.fsum(a for a, _, _ in resolved)/scale
        free = mp.fsum(a*t for a, _, t in resolved)/scale
        dc, vref, a, b, mu = map(binary, [.01,.001,.015,.02,.6])

        def friction(speed):
            x = abs(speed)*h/dc
            age_mid = age*mp.exp(-x) + h*(-mp.expm1(-x)/x if x else 1)
            state = (mu+b*mp.log(vref*age_mid/dc))/a
            return pressure*a*mp.asinh(speed*mp.exp(state)/(2*vref))+1000*speed

        lo, hi = sorted((mp.mpf(0), free))
        for _ in range(200):
            rate = (lo+hi)/2
            if rate+mobile*friction(rate) < free:
                lo = rate
            else:
                hi = rate
        force = friction((lo+hi)/2)
    return mp.fsum(w*(t-force)**2 for _, w, t in resolved)


def audit(work, case, ranks):
    near = case == 'near'
    run = lambda name: work/name/'output'
    old = run(f'native-oldnear-{ranks}' if near else f'base-remesh-{ranks}')
    new = run(f'near{ranks}' if near else f'new-remesh-{ranks}')
    captures = [('candidate', run(f'native-{case}-{ranks}'))]
    if not near:
        captures += [('baseline', run(f'native-base-{ranks}'))]
    for side, directory in captures:
        source = new if side == 'candidate' else old
        choices = {}
        for f in directory.glob('direction-*-choices'):
            call = int(f.name.split('-')[1])
            for line in f.read_text().splitlines():
                step, k, before, after, score, _, mass, m, h, width, pressure = line.split()
                if before != after:
                    choices[int(k), int(step), after] = (call, *map(binary, [score, mass, m, h, width, pressure]))
        for step in range(1, 2 if near else 4):
            with (directory/f'balance-{step:04}.csv').open() as stream:
                time = next(csv.DictReader(stream))['time']
            A, B = rows(old, step), rows(new, step)
            assert rows(source, step) == rows(directory, step)
            for k in A:
                aa, bb = (binary(records[k]['beta']) for records in (A, B))
                if aa == bb:
                    continue
                picked = rows(source, step)[k]['beta']
                if step > 1 and rows(source, step-1)[k]['beta'] == picked:
                    continue  # A formed plane retains the prior decision and its score.
                call, score, mass, m, h, width, pressure = choices[k,step,picked]
                points, counts = reference(directory, call, k, m)
                age = None if near else binary(rows(directory, step-1)[k]['age'])
                a, b = (values(points, angle, h, width, pressure, age) for angle in (aa, bb))
                abs_err = abs(score - (b if side == 'candidate' else a))
                if near:
                    assert min(counts) > 0 and sum(counts) == 72
                    peak = mp.atan2(2*mp.fsum(w*u*v for _, w, u, v in points),
                                    mp.fsum(w*(v*v-u*u) for _, w, u, v in points))/4
                    assert abs(bb-peak) < binary(1.e-8) and abs_err < b*binary(1.e-14)
                else:
                    peak = None
                yield [case,ranks,step,time,k,side,call,'+'.join(map(str, counts)),aa,bb,bb-aa,
                       a,b,b-a,score,abs_err,mass,abs(mass-mp.fsum(p[1] for p in points)),peak]


def stress_row(directory):
    """Reconstruct the xx endpoint at the first differing DG coefficient."""
    def cell_rows(table, step):
        result = []
        for path in directory.glob(f'{table}-{step:04}-r*.csv'):
            with path.open() as stream:
                result.extend(r for r in csv.DictReader(stream) if r['cell'] == '25_0:')
        return result

    fields = {(int(r['component']), int(r['local'])): float(r['value']) for r in cell_rows('fields', 1)}
    parent, end = (sorted(cell_rows('points', step), key=lambda r: int(r['q'])) for step in (0,1))
    assert all(float(p[name]) == 0 for p in parent for name in ('tauxx','tauyy','tauxy','Axx','Ayy','Axy'))
    xy = np.array([[float(p['x']),float(p['y'])] for p in end])
    shape, dx, dy = basis(*((xy-[1.25,.5])/.25).T)
    velocity = np.array([[fields[c,i] for c in (0,1)] for i in (0,4,2,6,8,7,1,5,3)])
    ux, vx = (dx @ velocity/.25).T
    uy, vy = (dy @ velocity/.25).T
    # Zero transported stress, .005 s step, Pa and seconds throughout.
    gbh = 1.e6*.0025/(1+.0025/100)
    xx = 2*gbh*(ux-(ux+vy)/3)
    yy = 2*gbh*(vy-(ux+vy)/3)
    xy_stress = gbh*(uy+vx)
    sections = rows(directory,1)
    sec = [sections[int(p['section'])] for p in end]
    beta = np.pi/6 + np.array([float(r['beta']) for r in sec])
    sin2, cos2 = np.sin(2*beta), np.cos(2*beta)
    excess = .5*(yy-xx)*sin2 + xy_stress*cos2 - np.array([float(r['force']) for r in sec])
    phi = np.array([.5*(float(p['phi'])+float(e['phi'])) for p,e in zip(parent,end,strict=True)])
    m = 2*1.e6*(26.6666666667/((8/3)*.25))/1000**2
    n = m*phi*(1+phi)
    endpoint = 2*(xx+sin2*(n/(n+(1-phi)**2))*excess)
    weighted = shape.T*np.array([float(p['weight']) for p in end])
    predicted = np.linalg.solve(weighted @ shape, weighted @ endpoint)[8]
    print(f'{directory}: xx[8] {fields[4,8]:.17g}, independent {predicted:.17g} Pa')
    assert abs(fields[4,8]-predicted) < 1.e-10


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    for ranks in (1,2):
        for side in ("base", "new"):
            stress_row(args.work/f"{side}-remesh-{ranks}"/"output")
    mp.mp.dps = 55
    with args.output.open('w') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow('case ranks step accepted_s strip field call disk_points_by_rank old_rad new_rad delta_rad '
                        'reference_old_Pa2m2 reference_new_Pa2m2 delta_score_Pa2m2 measured_Pa2m2 '
                        'abs_score_error_Pa2m2 disk_mass_m2 abs_mass_error_m2 analytic_peak_rad'.split())
        for case in ('near','remesh'):
            for ranks in (1,2):
                for row in audit(args.work, case, ranks):
                    writer.writerow([mp.nstr(v, 20) if isinstance(v, mp.mpf) else v for v in row])


if __name__ == '__main__':
    main()
