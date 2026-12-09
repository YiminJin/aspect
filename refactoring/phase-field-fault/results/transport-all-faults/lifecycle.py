"""Compare the accepted tensors, fields, slip and ledger under restart, retry and remeshing."""
import argparse
from pathlib import Path
import os
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[4]
GROWTH = ROOT/'benchmarks/growing_fault'
sys.path.insert(0, str(GROWTH))
from check_linear_backends import parameter_text
from compare import continuation


def main(args):
    root = args.destination.resolve()
    root.mkdir(parents=True, exist_ok=False)
    base = parameter_text(GROWTH/('loaded_remesh.prm' if args.remesh else 'growing_seed.prm'))
    base += f"""
set Additional shared libraries = {args.plugin.resolve()}
set End time = 0.015
subsection Checkpointing
 set Steps between checkpoint = 1
 set Number of checkpoints to keep = 4
end
"""
    if args.switch:
        if not (args.remesh and args.clean_only):
            raise ValueError('The automatic backend switch uses --remesh --clean-only')
        base += """
set End time = .01
subsection Geometry model
 subsection Box
  set X repetitions = 16
  set Y repetitions = 8
 end
end
"""
    if args.positive:
        # Every strip starts on the formed branch at positive phase. Nonzero
        # recoverable shear may cross a cell face without meeting intact rock.
        base += """
subsection Initial composition model
 subsection Function
  set Function expression = 15;-8;30;0.2
 end
end
subsection Boundary velocity model
 subsection Function
  set Function expression = .3+.02*(y-.5)+.005*(y-.5)^2;0
 end
end
subsection Material model
 subsection Phase field fault
  set Seed tangent angle = 0
  set Forward seed tip = 2,.5
  set Resistance law = linear dashpot
  set Dashpot impedance = 1000
 end
end
"""
    for name in (['clean'] if args.clean_only else ['clean','retry','restart']):
        work = root/name
        work.mkdir()
        output = work/'output'
        prm = base + f'\nset Output directory = {output}\n'
        if name == 'retry':
            prm += """
set Maximum time step = .01
set End time = .05
subsection Termination criteria
 set Termination criteria = end step
 set End step = 3
end
subsection Time stepping
 set List of model names = retry growing fault
end
"""
        if name == 'restart':
            slot = '02'
            shutil.copytree(root/'clean/output/restart'/slot,output/'restart'/slot)
            prm += '\nset Resume computation = true\nsubsection Checkpointing\n set Resume checkpoint = 2\nend\n'
        deck = work/'input.prm'
        deck.write_text(prm)
        command = [str(args.aspect.resolve()),str(deck)]
        if args.ranks > 1:
            command = [args.mpiexec,'-np',str(args.ranks),*command]
        env = dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',DEAL_II_NUM_THREADS='1')
        with (work/'log').open('w') as log:
            subprocess.run(command,cwd=work,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        log = (work/'log').read_text()
        repeats = 2 if name=='retry' else 0
        advances = 2 if args.switch or name=='restart' else 3+repeats
        if log.count('Repeating the current time step') != repeats or log.count('DG physical stress transport:') != args.legs*advances:
            raise ValueError(f'Unexpected repeat or transport count in {work}')
        if args.switch:
            solver = [line for line in log.splitlines() if 'Growing fault midpoint linear solver:' in line]
            if len(solver) != 2 or 'UMFPACK' not in solver[0] or 'distributed Krylov' not in solver[1]:
                raise ValueError(f'Automatic backend selection changed: {solver}')
        print(f'{name}: {args.legs*advances} physical transport calls with {repeats} repeats',flush=True)
        if name != 'clean':
            continuation(root/'clean/output',output,range(2 if name=='restart' else 1,4))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['aspect','plugin','destination']:
        p.add_argument(name,type=Path)
    p.add_argument('--ranks',type=int,default=2)
    p.add_argument('--mpiexec',default='mpiexec')
    p.add_argument('--remesh',action='store_true')
    p.add_argument('--switch',action='store_true')
    p.add_argument('--positive',action='store_true')
    p.add_argument('--legs',type=int,choices=(1,2),default=2,help='Transport legs per completed attempt (one for historical builds)')
    p.add_argument('--clean-only',action='store_true')
    main(p.parse_args())
