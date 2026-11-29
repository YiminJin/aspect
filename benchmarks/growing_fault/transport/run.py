"""Launch the receiving-slab experiment in a fresh directory, then verify its accepted output."""
import argparse
import os
from pathlib import Path
import subprocess
from check import check
from repeated import check_repeated

here = Path(__file__).resolve().parent


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('aspect', type=Path)
    p.add_argument('plugin', type=Path)
    p.add_argument('directory', type=Path)
    p.add_argument('--ranks', type=int, choices=[1,2], default=1)
    p.add_argument('--solver', choices=['direct','distributed Krylov'], default='direct')
    p.add_argument('--steps', type=int, choices=[1,2,3], default=2)
    p.add_argument('--uniform',action='store_true')
    p.add_argument('--visualization', action='store_true',
                   help='also write and compare the first growing VTU stress patches')
    args=p.parse_args()
    root=args.directory.resolve()
    root.mkdir(parents=True,exist_ok=False)
    data=(here.parent/'growing_seed.prm').read_text()+(here/'receiving.prm').read_text()
    if args.uniform:
        data+='\nsubsection Material model\n subsection Phase field fault\n  subsection Exterior parent stress\n   set Function expression = 15;-8;30\n  end\n end\nend\n'
    if args.visualization:
        data += """
subsection Postprocess
 set List of postprocessors = phase field fault history, parcel probe, visualization
 subsection Visualization
  set Output format = vtu
  set Interpolate output = true
  set Time between graphical output = 0
 end
end
"""
    end=.01*(1 if args.uniform else args.steps)
    data+=f'\nset End time = {end}\nset Additional shared libraries = {args.plugin.resolve()}\nset Output directory = {root}/output\nsubsection Solver parameters\n set Growing fault linear solver = {args.solver}\nend\n'
    (root/'input.prm').write_text(data)
    cmd=[args.aspect.resolve(),'input.prm']
    if args.ranks>1:
        cmd=[os.environ.get('MPIEXEC','mpiexec'),'-np',str(args.ranks),*cmd]
    with (root/'log').open('w') as out:
        subprocess.run(cmd,cwd=root,env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',DEAL_II_NUM_THREADS='1'),
                       stdout=out,stderr=subprocess.STDOUT,check=True)
    check(root/'output',args.uniform,False)
    if args.visualization:
        from visualization import check_visualization
        check_visualization(root/'output')
    if not args.uniform:
        for step in range(2,args.steps+1):
            check_repeated(root/'output',step)


if __name__=='__main__':
    main()
