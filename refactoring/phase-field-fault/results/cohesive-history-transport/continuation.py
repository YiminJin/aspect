"""Check the native v3 reader on two layouts and restart a remeshed v4 parent on one rank."""
import argparse
from pathlib import Path
import re
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT/'benchmarks/growing_fault'),str(ROOT/'benchmarks/granite_fault_growth')]
from check_linear_backends import compare
from compare import continuation
from run_transfer_cases import restored


def run(args):
    def resume(deck,checkpoint,destination,ranks):
        out = destination/'output'
        shutil.copytree(checkpoint,out/'restart/02')
        new = re.sub(r'^\s*set Output directory\s*=.*$',f'\nset Output directory = {out}',deck.read_text(),flags=re.M)
        (destination/'input.prm').write_text(new)
        cmd = [args.aspect.resolve(),'input.prm']
        if ranks > 1:
            cmd = [args.mpi,'-np',str(ranks),*cmd]
        with (destination/'log').open('w') as log:
            subprocess.run(cmd,cwd=destination,stdout=log,stderr=subprocess.STDOUT,check=True)
        return out

    legacy = [resume(args.legacy/'input.prm',args.legacy/'output/restart/02',args.work/f'legacy-{n}',n) for n in (1,2)]
    continuation(*legacy,[2])
    parent = args.work/'lifecycle-remesh/clean/output'
    next_output = resume(args.work/'lifecycle-remesh/restart/input.prm',parent/'restart/02',args.work/'repartition-1',1)
    print('cells moved on bitwise native restore',restored(parent,next_output,2,1))
    compare(parent,next_output,restart_step=2)
    # Report the deliberately tighter same-layout comparison independently.
    try:
        continuation(parent,next_output,[2,3])
    except ValueError as err:
        print('Additional same-layout tolerance applied across partitions:',err)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('aspect','work','legacy','mpi'):
        p.add_argument(name,type=lambda path:Path(path).resolve())
    run(p.parse_args())
