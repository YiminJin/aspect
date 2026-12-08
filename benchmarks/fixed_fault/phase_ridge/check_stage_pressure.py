"""Compare computed midpoint pressure in Q8 section and strip friction with hydrostatic and RSF oracles."""
import argparse
import csv
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

here = Path(__file__).resolve().parent
growing = here.parents[1] / 'growing_fault'
sys.path.insert(0, str(growing))
from check_adiabatic_pressure import resistance
from compare import continuation
from parameter_file import subsection

YEAR = 365.2425 * 24 * 3600


def settings(route, case, ridge_plugin, retry_plugin):
    years = case == 'years'
    scale = YEAR if years else 1.
    dt = .05 if case == 'clean' else .1
    t = f'(clock*{scale:.17g})'
    surface = '100' if case == 'static' else f'100+20*{t}'
    if case not in ('linear', 'static'):
        surface += f'+400*{t}^2'
    temperature = f'293+100*{t}' if case == 'thermal' else '293'
    profile = subsection('Surface condition function',
                         'set Variable names = depth,clock\nset Function expression = '+surface+';'+temperature)
    column = subsection('Adiabatic conditions model', 'set Model name = compute profile\n' + subsection(
        'Compute profile', 'set Number of points = 65\nset Use surface condition function = true\n'+profile))
    if case == 'unsupported':
        column = subsection('Adiabatic conditions model', 'set Model name = function\n' + subsection(
            'Function', 'set Variable names = depth,clock\nset Function expression = 293;100+clock;1000'))
    forcing = 'function, reject long first fault step' if case == 'retry' else 'function'
    schedule = subsection('Time stepping', f'set List of model names = {forcing}\n' +
                          subsection('Function', f'set Function expression = {dt/scale:.17g}'))
    # An end-step cutoff keeps exactly one accepted physical interval, even after a repeat.
    clock = (f'\nset Use years instead of seconds = {str(years).lower()}\nset End time = {1./scale:.17g}\n'
             f'set Maximum first time step = {dt/scale:.17g}\nset Maximum time step = {dt/scale:.17g}\n'
             + subsection('Termination criteria', 'set Termination criteria = end step\nset End step = 1'))
    pressure = 'set Friction normal stress = adiabatic pressure'
    post = subsection('Depth average', 'set Number of zones = 2\nset Time between graphical output = 0\n'
                      'set Output format = txt\nset List of output variables = adiabatic pressure, adiabatic temperature')
    if route == 'growing':
        base = (growing / 'growing_seed.prm').read_text()
        # Match the original 5 ms seed strain increment on the 100 ms clock.
        wall = subsection('Boundary velocity model', subsection('Function',
                          f'set Function constants = xc=1,yc=.5,tx=.86602540378443871,ty=.5,'
                          f'extension={.00015*scale:.17g},shear={.001*scale:.17g}'))
        extra = wall
        output = 'phase field fault history'
        plugins = []
    else:
        base = (here.parent / 'fixed_fault.prm').read_text()
        output = 'fault friction pressure samples'
        plugins = [ridge_plugin]
        extra = (subsection('Material model', 'set Model name = observed ridge\n' +
                 subsection('Phase field fault', pressure + '''
set Background compression =
set Background shear traction = 105
set Fault geometry = fixed interior
set Fault vertices = .2,.2; .35,.35; .5,.5; .65,.65; .8,.8
set Fit trace to phase = false
set Direct effect = .1
set Radiation damping = 100''') +
                 subsection('Simple model','set Reference density = 1000\nset Reference temperature = 293\n'
                            'set Thermal expansion coefficient = .01'))
                 + subsection('Gravity model', subsection('Vertical', 'set Magnitude = '+('.05' if case == 'thermal' else '0')))
                 + subsection('Mesh refinement', 'set Initial global refinement = 2')
                 + subsection('Compositional fields', 'set Types of fields = stress, stress, stress, phase field')
                 + subsection('Boundary traction model', 'set Prescribed traction boundary indicators =')
                 + subsection('Boundary velocity model', 'set Prescribed velocity boundary indicators = left:function, right:function, bottom:function, top:function')
                 + '\nset Pressure normalization = volume\nset Nonlinear solver tolerance = 1e-10\n')
    if case == 'retry':
        plugins.append(retry_plugin)
    if plugins:
        extra += '\nset Additional shared libraries = '+', '.join(map(str,plugins))+'\n'
    if case == 'late':
        clock += '\nset Start time = .2\n'
    return base+clock+column+schedule+extra+subsection('Postprocess','set List of postprocessors = '+output+', depth average\n'+post)


def pressure(case, t, depth=0.):
    p = 100.
    if case != 'static':
        p += 20*t
        if case != 'linear':
            p += 400*t*t
    # With adiabatic heating disabled the column is isothermal. Its linear
    # EOS gives rho=1000*(1-.01*(T-293)) kg/m^3 and p=p_surface+rho*g*depth.
    if case == 'thermal':
        p += 50*(1-t)*depth
    return p


def read_rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def check_mature(out, case, step, midpoint):
    rows = read_rows(out/f'trace-pressure-{step}-r0.csv')
    assert rows
    residual, scale = np.zeros(5), np.zeros(5)
    error = 0.
    for row in rows:
        a, b = (np.array([float(row[f'{j}x']),float(row[f'{j}y'])]) for j in ('a','b'))
        point = np.array([float(row['x']),float(row['y'])])
        foot = a + np.clip((point-a)@(b-a)/sum((b-a)**2),0,1)*(b-a)
        target = pressure(case,midpoint,1-foot[1])
        n, v, xi, chi, tau, stiffness, volume = (float(row[f]) for f in ('N','V','xi','chi','shear','stiffness','volume'))
        np.testing.assert_allclose(n,target,rtol=0,atol=8e-12,err_msg=f"cell {row['cell']}, q {row['q']}")
        np.testing.assert_equal([float(row['delta_pressure']),float(row['delta_normal'])],[0.,0.])
        error = max(error,abs(n-target))
        # Both initialization and the first positive step read the same accepted age of 10 s.
        traction = target*.1*math.asinh(v/.002*math.exp((.6+.015*math.log(10*.001/.008))/.1))+100*v
        left = int(row['left'])
        weights = volume*chi*np.array([1-xi,xi])
        residual[left:left+2] += weights*(tau-stiffness*chi*v-traction)
        scale[left:left+2] += weights*abs(tau)
    defect = max(abs(residual)/scale)
    if not defect <= 1.e-8:
        raise ValueError(f'Mature friction Q1 relative residual {defect}')
    print(f'  step {step}: {len(rows)} Q8 rows, max pressure error {error:.3g} Pa, relative Q1 residual {defect:.3g}')


def check_growing(out, case, dt):
    def section_rows(name):
        records = read_rows(out/name)
        indexed = {int(row['section']): row for row in records}
        if len(records) != 9 or indexed.keys() != set(range(9)):
            raise ValueError(f'Expected one row for each of nine strips in {out/name}')
        return indexed

    pressures = section_rows('friction-pressure-0001.csv')
    strips = section_rows('sections-0001.csv')
    target = pressure(case,dt/2)
    error, power, response = 0., 0., 0.
    for section, strip in strips.items():
        row = pressures[section]
        n, v, f = float(row['compression']),float(strip['V']),float(strip['force'])
        if not math.isclose(n,target,rel_tol=0.,abs_tol=2e-12):
            raise ValueError(f"strip {row['section']}, consumed {n} Pa, expected {target} Pa")
        f_ref = resistance(v,target,h=dt/2)
        np.testing.assert_allclose(f,f_ref,rtol=0,atol=2e-10)
        power += float(strip['ds'])*f_ref*v
        error = max(error,abs(n-target))
        response = max(response,abs(f-f_ref))
    ledger, = read_rows(out/'balance-0001.csv')
    np.testing.assert_allclose(float(ledger['Df']),dt*power,rtol=1.e-7,atol=2.e-15)
    print(f'  {len(strips)} strips, max pressure error {error:.3g} Pa, resistance defect {response:.3g} Pa, signed work {dt*power:.9g} J/m')


def verify(work, route, case):
    out = work/'output'
    dt = .05 if case in ('clean','retry') else .1
    # Depth average writes at six significant digits on the ordinary physical output clock.
    table = np.loadtxt(out/'depth_average.txt')
    assert table.shape==(4,4)
    start = .2 if case == 'late' else 0.
    for step,t in enumerate((start,start+dt)):
        frame = table[2*step:2*step+2]
        np.testing.assert_allclose(frame[:,0], t/(YEAR if case=='years' else 1.), rtol=5.e-6, atol=0.)
        endpoint = np.array([pressure(case,t,d) for d in frame[:,1]])
        np.testing.assert_allclose(frame[:,3],endpoint,rtol=0,atol=5.1e-4)
        np.testing.assert_allclose(frame[:,2],293+(100*t if case=='thermal' else 0),rtol=0,atol=1.e-9)
        if route=='mature':
            check_mature(out,case,step,(start+t)/2)
    if route=='growing':
        check_growing(out,case,dt)
    log = (work/'log').read_text()
    if log.count('Repeating the current time step') != int(case=='retry'):
        raise ValueError('Unexpected number of rejected attempts in '+str(work))
    print(f'{route} {case}: t={start+dt:g} s, surface midpoint {pressure(case,start+dt/2):g} Pa, ordinary endpoint {pressure(case,start+dt):g} Pa')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('aspect','ridge_plugin','retry_plugin','destination'):
        parser.add_argument(name,type=lambda p:Path(p).resolve())
    parser.add_argument('--routes',nargs='+',choices=['mature','growing'],default=['mature','growing'])
    parser.add_argument('--cases',nargs='+',choices=['static','linear','quadratic','years','thermal','clean','retry','late','unsupported'],
                        default=['static','linear','quadratic','years','thermal','clean','retry','late','unsupported'])
    args = parser.parse_args()
    for route in args.routes:
        for case in args.cases:
            if route=='growing' and case in ('thermal','late'):
                continue
            work = args.destination/f'{route}-{case}'
            work.mkdir(parents=True)
            (work/'input.prm').write_text(settings(route,case,args.ridge_plugin,args.retry_plugin)+'\nset Output directory = output\n')
            env = dict(os.environ, OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',DEAL_II_NUM_THREADS='1')
            with (work/'log').open('w') as log:
                result = subprocess.run([args.aspect,'input.prm'],cwd=work,stdout=log,stderr=subprocess.STDOUT,
                                        env=env,timeout=120)
            if case == 'unsupported':
                diagnostic = 'Adiabatic conditions model / Function uses time in its pressure expression'
                if not result.returncode or diagnostic not in ' '.join((work/'log').read_text().split()):
                    raise ValueError(f'{route} failed to identify the time-dependent pressure provider')
                print(route, diagnostic)
            else:
                result.check_returncode()
                verify(work,route,case)
        if 'retry' in args.cases and 'clean' in args.cases:
            clean = args.destination/f'{route}-clean'/'output'
            retry = args.destination/f'{route}-retry'/'output'
            if route == 'growing':
                continuation(clean,retry,[1])
                assert (clean/'friction-pressure-0001.csv').read_bytes() == (retry/'friction-pressure-0001.csv').read_bytes()
            else:
                # Reassembled Picard stresses can differ in their last binary digit.
                left,right = (read_rows(d/'trace-pressure-1-r0.csv') for d in (clean,retry))
                if len(left) != len(right):
                    raise ValueError('Mature retry changed the section support')
                error = 0.
                for a,b in zip(left,right):
                    shear, other = float(a.pop('shear')), float(b.pop('shear'))
                    if a != b or abs(other-shear) > 8*math.ulp(shear):
                        raise ValueError(f"Mature retry differs from clean at cell {a['cell']}, Q8 point {a['q']}")
                    error = max(error,abs(other-shear))
                print(f'Mature retry: all native rows match within shear roundoff ({error:.3g} Pa maximum)')


if __name__ == '__main__':
    main()
