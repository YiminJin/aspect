"""Run the Job 1 control trajectories with the ordinary returned-row postprocessor."""
import argparse
from pathlib import Path
import hashlib
import shutil
import subprocess
import time

from prepare import ROOT
from parameter_file import subsection


def digest(folder):
    return {p.relative_to(folder):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in folder.rglob('*') if p.is_file()}


def run(args):
    folder = args.folder.resolve()
    folder.mkdir(parents=True)
    out = folder/'output'
    prm = (ROOT/'benchmarks/growing_fault/growing_seed.prm').read_text()
    # Modify both Cartesian velocity components by the same scalar history.
    scale = {'hold':'min(1,max(0,(t-.005)/.005))',
             'late':'1+.1*min(2,max(0,(t-.005)/.010))',
             'parent':'1+.1*min(1,max(0,(t-.005)/.010))','constant':'1'}[args.history]
    start = prm.index('set Function expression',prm.index('subsection Boundary velocity model'))
    stop = prm.index('\n end',start)
    vx,vy = prm[start:stop].split('=',1)[1].replace('\\\n',' ').split(';')
    prm = prm[:start]+f'set Function expression = ({scale})*({vx.strip()}); ({scale})*({vy.strip()})'+prm[stop:]
    params = [prm, subsection('Phase field','set Crack geometry = CZM'),
              f'set Additional shared libraries = {args.plugin.resolve()}',
              f'set Output directory = {out}', 'set End time = .03',
              f'set Maximum first time step = {args.dt}',f'set Maximum time step = {args.dt}',
              'set Maximum relative increase in time step = 400',
              subsection('Postprocess','set List of postprocessors = phase field fault history, returned phase rows'),
              subsection('Solver parameters',f'set Growing fault linear solver = {args.solver}')]
    split = 12 if args.history=='late' else 4
    end = .025 if args.history=='late' else .015
    n = split+round(.01/args.dt) if args.resume else round(end/args.dt)
    params.append(subsection('Termination criteria',f'set Termination criteria = end step\nset End step = {n}'))
    if args.seed:
        seed = args.seed.resolve()
        params.append(subsection('Initial composition model','set List of model names = ascii data\n'+subsection(
            'Ascii data model',f'set Data directory = {seed.parent}/\nset Data file name = {seed.name}')))
    if args.checkpoint or args.resume:
        settings = 'set Steps between checkpoint = 4\nset Number of checkpoints to keep = 5'
        if args.resume:
            # Each chosen snapshot includes an accepted state and a step
            # already scheduled. Repeat the pending physical step identically.
            saved = args.resume.resolve()
            dest = out/'restart'/saved.name
            shutil.copytree(saved,dest)
            assert digest(saved)==digest(dest)
            settings += f'\nset Resume checkpoint = {int(saved.name)}'
            params.append('set Resume computation = true')
        params.append(subsection('Checkpointing',settings))
    (folder/'case.prm').write_text('\n'.join(params)+'\n')
    cmd = [args.aspect.resolve(),'case.prm']
    if args.ranks>1:
        cmd = [args.mpi,'-np',str(args.ranks),*cmd]
    start=time.monotonic()
    with (folder/'run.log').open('w') as log:
        subprocess.run(cmd,cwd=folder,stdout=log,stderr=subprocess.STDOUT,check=True)
    print(folder, time.monotonic()-start,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('aspect','plugin','folder'):
        p.add_argument(name,type=Path)
    p.add_argument('--dt',type=float,required=True)
    p.add_argument('--history',choices=['constant','hold','parent','late'],required=True)
    p.add_argument('--seed',type=Path)
    p.add_argument('--checkpoint',action='store_true')
    p.add_argument('--resume',type=Path)
    p.add_argument('--solver',choices=['direct','distributed Krylov'],default='direct')
    p.add_argument('--ranks',type=int,choices=[1,2],default=1)
    p.add_argument('--mpi',default='mpiexec')
    run(p.parse_args())
