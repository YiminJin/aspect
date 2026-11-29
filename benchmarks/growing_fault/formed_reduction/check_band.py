#!/usr/bin/env python3
"""Integrate excess shear through each resolved band and compare accepted line slip."""
import argparse
import csv
from pathlib import Path
import json

import numpy as np
from scipy.integrate import quad
from check import next_age, read
from granite_transect import write


def check_granite_profile(path, frame, magnitude):
    """Evaluate the captured Bernstein field and integrate its excess compliance in metres."""
    if path is None:
        raise ValueError("The SI replay requires the captured --granite-profile")
    y = frame["y"]
    expected = np.full(len(y), np.nan)
    peak, integral = 0., 0.
    with path.open() as stream:
        for row in csv.DictReader(stream):
            lo, hi, b0, b1, b2 = (float(row[k]) for k in ("lo_m","hi_m","b0","b1","b2"))
            def polynomial(u):
                return (1-u)**2*b0 + 2*u*(1-u)*b1 + u*u*b2

            def normal_integrand(u):
                v = polynomial(u)
                return magnitude*v*(1+v)/(1-v)**2

            mask = (y >= lo) & (y <= hi)
            expected[mask] = polynomial((y[mask]-lo)/(hi-lo))
            peak = max(peak,b0,b2)
            curvature = b0-2*b1+b2
            if curvature < 0:
                peak = max(peak,polynomial(np.clip((b0-b1)/curvature,0,1)))
            integral += (hi-lo)*quad(normal_integrand,0.,1.,epsabs=1e-13)[0]
    np.testing.assert_allclose(frame["phase"],expected,rtol=0,atol=3e-14)
    return peak, integral


def mature_section_rows(labels, parent, traction, resistance):
    """Test all Q1 shear rows against an independent fixed-age friction integral.

    The normal mass is independent of x in this fixture. The Q8 tangent rule
    matches the ordinary solver and each straight segment spans one cell in x.
    """
    gx, gw = np.polynomial.legendre.leggauss(8)
    t = (1+gx)/2
    dx = np.diff(labels[:,1])[:,None]
    def interp(v):
        return (1-t)*v[:-1,None]+t*v[1:,None]
    speed, age = interp(labels[:,5]), interp(parent[:,3])
    f = resistance(speed, age)
    stress = interp(traction)
    moment = (stress-f)*(dx*gw/2)
    nodes = np.zeros(len(labels))
    nodes[:-1] += np.sum(moment*(1-t),axis=1)
    nodes[1:] += np.sum(moment*t,axis=1)
    mass = np.convolve(np.diff(labels[:,1])/2,[1,1])
    return moment.sum(), nodes/mass


def measure(folder, granite_profile):
    mature, growing = folder/'mature', folder/'growing'
    if 'method: coupled Newton' not in (folder/'mature.log').read_text() or 'Growing fault midpoint linear solver' not in (folder/'growing.log').read_text():
        raise ValueError(f"Missing production solve in {folder}")
    prm = json.loads((growing/'parameters.json').read_text())
    get = lambda name: float(prm['Material model']['Phase field fault'][name]['value'])
    G = get('Shear modulus')
    gc, ell = (float(prm['Phase field'][key]['value']) for key in ('Fracture energy','Length scale'))
    p = float(prm['Adiabatic conditions model']['Function']['Function expression']['value'].split(';')[1])
    si = p == 7e7
    m = 2*G*gc/((8/3)*ell*get('Cohesion')**2)
    a, b = get('Direct effect'), get('Evolution effect')
    v0, dc = get('Reference speed'), get('Slip distance')
    mu, damping = get('Reference friction coefficient'), get('Radiation damping')

    def resistance(speed, age):
        argument = speed/(2*v0)*np.exp((mu+b*np.log(age*v0/dc))/a)
        return p*a*np.arcsinh(argument)+damping*speed

    steps = sorted(growing.glob('band-*.csv'))
    previous_m = np.loadtxt(mature/'fault-labels-00000.txt')
    previous_sections = read(growing/'sections-0000.csv')
    initial_phase = read(growing/'accepted-0000.csv')
    mature_initial = read(mature/'accepted-0000.csv')
    for key in ('cell','q'):
        np.testing.assert_array_equal(initial_phase[key],mature_initial[key])
    for key in ('x','y','phase','ux','uy','xx','yy','xy'):
        np.testing.assert_allclose(initial_phase[key],mature_initial[key],atol=1e-12,rtol=2e-14)
    clocks = np.loadtxt(mature/'statistics')
    if not steps or len(steps)+1 != len(clocks):
        raise ValueError(f"Missing accepted interval in {folder}")
    np.testing.assert_allclose(clocks[-1,1],float(prm['End time']['value']),atol=1e-16,rtol=1e-12)
    initial_native = read(growing/'points-0000-r0.csv')
    native_order = np.lexsort((initial_native['q'],initial_native['cell']))
    old_time = 0.
    excess_work = 0.
    unsigned_work = 0.
    for step, path in enumerate(steps,1):
        band = read(path)
        book = read(growing/f'balance-{step:04}.csv')
        time = book['time'].item()
        dt = time-old_time
        np.testing.assert_allclose(clocks[step,:3],[step,time,dt],atol=1e-16,rtol=1e-12)
        sections = read(growing/f'sections-{step:04}.csv')
        labels = np.loadtxt(mature/f'fault-labels-{step:05}.txt')
        np.testing.assert_array_equal(sections['formed'],1)
        np.testing.assert_array_equal(sections['beta'],0)
        np.testing.assert_array_equal(labels[:,:3],previous_m[:,:3])
        np.testing.assert_allclose(labels[:,4]-previous_m[:,4],dt*labels[:,5],rtol=2e-13,atol=1e-25)
        np.testing.assert_allclose(sections['slip']-previous_sections['slip'],dt*sections['V'],rtol=2e-13,atol=1e-25)
        area, rate, phase, k = (band[key] for key in ('area','rate_per_s','phase','section'))
        k = k.astype(int)
        stage_order = np.lexsort((band['q'],band['cell']))
        for key in ('cell','q'):
            np.testing.assert_array_equal(initial_native[key][native_order],band[key][stage_order])
        np.testing.assert_allclose(phase[stage_order],initial_native['phi'][native_order],rtol=0,atol=1e-13)
        active = phase>0.
        if not np.all(active | (rate==0)):
            raise ValueError("Inactive material carried slip")
        H = m*phase*(1+phase)/(1-phase)**2
        q = band['traction_Pa']-band['resistance_Pa']
        excess_work += dt * (area @ (rate*q))
        unsigned_work += dt * (area @ np.abs(rate*q))
        np.testing.assert_allclose(q[active], G*band['cohesive_shear'][active]/H[active],
                                   rtol=0,atol=2e-6 if si else 3e-10)
        np.testing.assert_allclose(np.bincount(k,weights=area*rate)/sections['ds'],sections['V'],
                                   atol=1e-15 if si else 2e-12,rtol=0)
        np.testing.assert_allclose(band['resistance_Pa'], sections['force'][k], atol=2e-6 if si else 1e-10,rtol=0)
        np.testing.assert_allclose(area @ (rate*band['resistance_Pa'])*dt,book['Df'],rtol=1e-8,atol=1e-15)
        traction = np.loadtxt(mature/f'section-shear-{step:04}.txt')
        moment, rows = mature_section_rows(labels, previous_m, traction, resistance)
        np.testing.assert_allclose(rows,0.,atol=2e-4 if si else 1e-9,rtol=0)
        stage_age = next_age(sections['V'],previous_sections['age'],dt/2,dc)
        np.testing.assert_allclose(sections['force'],resistance(sections['V'],stage_age),
                                   atol=2e-6 if si else 3e-10,rtol=0)
        previous_m, previous_sections, old_time = labels, sections, time

    for route in (growing,mature):
        frame = read(route/f'accepted-{step:04}.csv')
        for key in ('cell','q'):
            np.testing.assert_array_equal(frame[key], initial_phase[key])
        np.testing.assert_allclose(frame['phase'],initial_phase['phase'],atol=2e-13,rtol=0)
    pts = read(growing/f'points-{step:04}-r0.csv')
    native_order = np.lexsort((pts['q'],pts['cell']))
    stage_order = np.lexsort((band['q'],band['cell']))
    for key in ('cell','q'):
        np.testing.assert_array_equal(pts[key][native_order],band[key][stage_order])
    np.testing.assert_allclose(pts['phi'][native_order],phase[stage_order],rtol=0,atol=1e-13)
    last = read(growing/f'incoming-{step:04}.csv')
    np.testing.assert_array_equal([last['formed'],last['eligible']],[[len(sections['ds'])],[0]])
    peak = np.max(phase)
    center = .375 if si else .5
    uniform = np.ptp(phase)<1e-14
    if si:
        # Compare the replay to every normal Bernstein patch of the
        # captured field, including the zero tails, then integrate the
        # actual piecewise polynomial with independent adaptive panels.
        peak, exact_I = check_granite_profile(granite_profile,initial_phase,m)
    elif uniform:
        exact_I = center*2*m*peak*(1+peak)/(1-peak)**2
    else:
        peak /= (1-np.min(abs(pts['y']-center))/(2*ell))**2
        expected = peak*np.maximum(0,1-np.abs(initial_phase['y']-center)/(2*ell))**2
        np.testing.assert_allclose(initial_phase['phase'],expected,rtol=0,atol=3e-14)
        exact_I = 4*ell*quad(lambda u:m*peak*u*u*(1+peak*u*u)/(1-peak*u*u)**2,0,1,epsabs=1e-13)[0]
    weights = sections['ds']
    length = sum(weights)
    velocity = weights @ sections['V']
    if velocity<=0:
        raise ValueError("Expected positive net slip in the forward-drive fixture")
    # Work weighting retains local reversals. Its ratio has units Pa.
    q_work = area @ (rate*q)/velocity
    middle = k == (len(weights)-1)//2
    center_work = (area[middle]*rate[middle])@q[middle]/(area[middle]@rate[middle])
    shoulder = active & (phase < peak/2)
    shoulder_power = (area[shoulder]*rate[shoulder])@q[shoulder]
    result = dict(case=folder.name,peak=round(peak,10),length_m=length,ny=int(prm['Geometry model']['Box']['Y repetitions']['value']),
                  steps=step,time_s=time,stage_time_s=time-dt/2,dt_s=dt,I_native_m=area@H/length,I_exact_m=exact_I,
                  mature_excess_Pa=moment/length,mature_row_max_Pa=max(abs(rows)),
                  chi_excess_Pa=(area*H)@q/(area@H),work_excess_Pa=q_work,
                  area_excess_Pa=area[active]@q[active]/area[active].sum(),
                  local_min_Pa=q[active].min(),local_max_Pa=q[active].max(),
                  friction_Pa=area@(rate*band['resistance_Pa'])/velocity,
                  mature_slip_m=np.trapezoid(labels[:,4],labels[:,1])/length,growing_slip_m=weights@sections['slip']/length,
                  midstrip_work_excess_Pa=center_work,
                  interval_work_excess_Pa=excess_work/(weights@sections['slip']),
                  interval_unsigned_work_per_slip_Pa=unsigned_work/(weights@sections['slip']),
                  low_phase_spring_work_fraction=shoulder_power/(velocity*q_work),
                  low_phase_slip_fraction=area[shoulder]@rate[shoulder]/velocity,
                  cohesive_J_m=book['cohesive'].item())
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('table',type=Path)
    parser.add_argument('runs',nargs='+',type=Path)
    parser.add_argument('--granite-profile',type=Path)
    args=parser.parse_args()
    write(args.table,[measure(folder,args.granite_profile) for folder in args.runs])


if __name__=='__main__':
    main()
