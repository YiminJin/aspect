"""Check midpoint constraints and geometric hanging-node actions on ordinary growing inputs."""
import argparse
import csv
import math
import os
from pathlib import Path
import re
import subprocess

from compare import continuation
from check_linear_backends import compare
from parameter_file import function, subsection


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('aspect', 'plugin', 'destination'):
        parser.add_argument(key, type=lambda p: Path(p).resolve())
    parser.add_argument('--mpiexec', default='mpiexec',
                        type=lambda command: str(Path(command).resolve()) if '/' in command else command)
    parser.add_argument('--group', choices=['stage', 'hanging', 'pressure', 'all'], default='all')
    args = parser.parse_args()
    base = Path(__file__).with_name('growing_seed.prm').read_text()
    root = args.destination
    root.mkdir(parents=True, exist_ok=False)

    def run(name, extra, ranks=1, diagnostic=None, source=base):
        work = root/name
        work.mkdir()
        (work/'case.prm').write_text(source+f'\nset Additional shared libraries = {args.plugin}\n'
                                    f'set Output directory = {work}/output\n'+extra)
        command = ([args.mpiexec, '-np', str(ranks)] if ranks>1 else [])+[args.aspect, 'case.prm']
        env = os.environ | dict.fromkeys(('OMP_NUM_THREADS', 'DEAL_II_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'), '1')
        with (work/'log').open('w') as f:
            result = subprocess.run(command, cwd=work, env=env, stdout=f, stderr=subprocess.STDOUT, timeout=180)
        if diagnostic:
            if (not result.returncode or diagnostic not in ' '.join((work/'log').read_text().split())
                    or list((work/'output').glob('*-0001*.csv'))):
                raise ValueError(f'{name}: expected rejection before endpoint publication, see {work}/log')
            print(name,diagnostic,flush=True)
        elif result.returncode:
            raise RuntimeError(f'{name}: ASPECT exited {result.returncode}, see {work}/log')
        return work

    if args.group in ('stage', 'all'):
        cases = {}
        for label, years, repeat in [('si', False, False), ('years', True, False),
                                     ('repeat', False, True), ('nonzero-start', False, False)]:
            unit = 365.2425*24*3600 if years else 1
            time = f'(t*{unit:.17g})'
            names = ', '.join(f'{wall} x:{model}' for wall in ['left','right','top','bottom'] for model in ['function','test stage ramp'])
            # Binary ramp amplitudes preserve these physical nodal velocities
            # under the change between seconds and years.
            wall = (f'set Prescribed velocity boundary indicators = {names}\n'+subsection('Function',
                    'set Coordinate system = depth\nset Variable names = depth,y,t\n'
                    f'set Function expression = {unit:.17g}*((1+depth)/1024*({time}/.005));9'))
            # Only one of these two interior Q2 x-rows is constrained at each clock.
            moving = f'if({time}<.00375,abs(x-.75),abs(x-1.25))+abs(y-.5)<1e-8;0'
            interior = subsection('Prescribed solution','set List of model names = velocity function\n'+
                                  subsection('Velocity function', subsection('Indicator function',
                                  f'set Function expression = {moving}')+function(f'{unit:.17g}*(({time}/.005)/4096);0')))
            text = subsection('Boundary velocity model', wall)+interior
            text += subsection('Material model', subsection('Phase field fault', 'set Resistance law = linear dashpot'))
            text += subsection('Postprocess','set List of postprocessors = phase field fault history, midpoint stage prescriptions')
            text += subsection('Termination criteria','set Termination criteria = end step\nset End step = 2')
            text += f'\nset Use years instead of seconds = {str(years).lower()}\nset Maximum first time step = {.005/unit:.17g}\n'
            text += f'set Maximum time step = {(.01 if repeat else .005)/unit:.17g}\nset End time = {.05/unit:.17g}\n'
            start = .001 if label == 'nonzero-start' else 0.
            text += f'set Start time = {start/unit:.17g}\n'
            if repeat:
                text += subsection('Time stepping','set List of model names = retry growing fault')
                text += '\nset Maximum relative increase in time step = 100\n'
            cases[label] = work = run(label,text)
            log = (work/'log').read_text()
            matches = re.findall(r'Stage prescription check: parent ([\d.e+-]+), endpoint ([\d.e+-]+), midpoint ([\d.e+-]+), '
                                 r'active interior x ([\d.e+-]+), datum ([\d.e+-]+) Pa',log)
            expected = [(.0,.005,.0025,.75,102.5),(.005,.01,.0075,1.25,107.5)]
            if label == 'nonzero-start':
                # The unadvanced strip history clock begins at zero. The first
                # boundary query uses the physical start of this simulation.
                expected = [(0.,.006,.0035,.75,103.5),(.006,.011,.0085,1.25,108.5)]
            if repeat:
                expected[1:1] = [(.005,.015,.01,1.25,110.),(.005,.01,.0075,1.25,107.5)]
            if (len(matches)!=len(expected) or
                any(not math.isclose(float(a),b,rel_tol=1e-11,abs_tol=1e-14)
                    for row,ref in zip(matches,expected) for a,b in zip(row,ref))):
                raise ValueError(f'{label}: wrong attempted clocks or rows: {matches}')
            for step, clock in ((1,start+.005),(2,start+.01)):
                with (work/'output'/f'balance-{step:04}.csv').open() as f:
                    book, = csv.DictReader(f)
                if not (abs(float(book['time'])-clock)<1e-14 and abs(float(book['mechanical_residual']))<=1e-9
                        and abs(float(book['phase_KKT']))<=1e-7):
                    raise ValueError(f'{label}: bad accepted balance at step {step}')
            print(label,'verified clock/rows (parent, endpoint, midpoint, active x, datum Pa)',matches,flush=True)
        compare(cases['si']/'output',cases['years']/'output')
        continuation(cases['si']/'output',cases['repeat']/'output',[1,2])
        run('legacy-hook',subsection('Postprocess','set List of postprocessors = test endpoint datum'),
            diagnostic='A post_constraints_creation callback cannot be reevaluated at an explicit stage time.')
        shell = Path(__file__).resolve().parents[2]/'tests/boundary_velocity_function_spherical.prm'
        spherical = subsection('Boundary velocity model',subsection('Function',
                               'set Variable names = r,phi,t\nset Function expression = sin(4*phi);sin(2*phi)+t'))
        spherical += subsection('Postprocess','set List of postprocessors = test spherical stage wall')
        spherical += subsection('Mesh refinement','set Initial global refinement = 1')+'\nset End time = 0\n'
        ordinary = run('ordinary-spherical',spherical,source=shell.read_text())
        if 'Spherical wall clock and vector basis verified.' not in (ordinary/'log').read_text():
            raise ValueError('Missing the ordinary Stokes spherical-wall check')

    if args.group in ('hanging', 'pressure', 'all'):
        amr = subsection('Mesh refinement','set Strategy = minimum refinement function\n'
                         'set Initial adaptive refinement = 1\nset Refinement fraction = .01\nset Coarsening fraction = 0\n'
                         +subsection('Minimum refinement function','set Coordinate system = cartesian\n'
                                     'set Function expression = if(x<1.25 & y<.75,1,0)'))
    if args.group in ('pressure', 'all'):
        for solver in ('direct', 'distributed Krylov'):
            settings = amr + subsection('Solver parameters', f'set Growing fault linear solver = {solver}')
            settings += subsection('Material model', subsection('Phase field fault', 'set Target strip width = .125'))
            settings += subsection('Boundary velocity model', function('.002+.001*y;.001*x'))
            settings += subsection('Postprocess', 'set List of postprocessors = phase field fault history, hanging pressure velocity')
            settings += subsection('Termination criteria', 'set Termination criteria = end step\nset End step = 1')
            for ranks in (1, 2):
                work = run(f'pressure-{solver.split()[0]}-{ranks}', settings, ranks)
                lines = [line.strip() for line in (work/'log').read_text().splitlines()
                         if 'Hanging pressure-velocity oracle' in line]
                if len(lines) != 1:
                    raise ValueError(f'{work}: missing physical pressure coupling check')
                log = (work/'log').read_text()
                backend = 'UMFPACK direct' if solver == 'direct' else solver
                if not (f'Growing fault midpoint linear solver: {backend}' in log and
                        re.search(r'Growing Newton work: directions=\d+ prescribed_solves=[1-9]', log)):
                    raise ValueError(f'{work}: no prescribed-row Newton solve using {solver}')
                with (work/'output'/'balance-0001.csv').open() as f:
                    book, = csv.DictReader(f)
                if not (math.isclose(float(book['time']), .005, abs_tol=1e-14) and
                        abs(float(book['mechanical_residual'])) <= 1e-9 and abs(float(book['phase_KKT'])) <= 1e-7):
                    raise ValueError(f'{work}: positive step failed its accepted residual checks')
                print(f'{solver} np={ranks}', lines[0], flush=True)

    if args.group in ('hanging', 'all'):
        for solver in ('direct','distributed Krylov'):
            settings = amr+subsection('Solver parameters',f'set Growing fault linear solver = {solver}')
            settings += subsection('Material model',subsection('Phase field fault','set Target strip width = .125'))
            settings += subsection('Postprocess','set List of postprocessors = midpoint hanging constraints')
            settings += subsection('Termination criteria','set Termination criteria = end step\nset End step = 1')
            work = run('hanging-'+solver.split()[0],settings,2)
            lines=[line.strip() for line in (work/'log').read_text().splitlines() if 'Hanging constraint oracle' in line]
            if len(lines)!=1:
                raise ValueError(f'{work}: missing hanging-interface check')
            print(solver,lines[0],flush=True)

        rejected = amr + subsection('Material model', subsection('Phase field fault','set Target strip width = .125'))
        rejected += subsection('Postprocess', 'set List of postprocessors = phase field fault history, test dependent stage datum')
        run('dependent-stage-datum', rejected, 2, diagnostic='Explicit stage prescriptions must preserve dependent geometric row')



if __name__=='__main__':
    main()
