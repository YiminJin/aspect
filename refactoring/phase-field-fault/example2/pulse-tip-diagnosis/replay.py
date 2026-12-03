"""Relink one private Release unity object and resume nearby copied generations."""
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
WORK = ROOT/'build-granite-tip-diagnosis'
RELEASE = ROOT/'build-granite-warm-release'
BUILD = RELEASE/'release-gcc12'
STAGE = ROOT/'build-granite-pulse-front'
PROD = STAGE/'stage3-warm-from-2583'
BASE = ROOT/'build-granite-continuity/matrix/newton-1250'
CASES = {'incoming': (STAGE/'stage2-from-2511', 2, 2710),
         'shutdown': (PROD, 3, 3318), 'pre': (BASE, 4, 12)}

def build():
    src = RELEASE/'source/source/simulator/solver/midpoint_fault.cc'
    text = src.read_text()
    anchor = '    finish_assembly(evaluation.residual);'
    assert text.count(anchor)==1
    copy = WORK/src.name
    copy.write_text(text.replace(anchor,anchor+'\n#include "'+str(HERE/'stage.inc')+'"'))
    entry, = (e for e in json.loads((BUILD/'compile_commands.json').read_text())
              if 'aspect.exe.release.dir/Unity/' in e['file'] and str(src) in Path(e['file']).read_text())
    unity = WORK/Path(entry['file']).name
    unity.write_text(Path(entry['file']).read_text().replace(str(src),str(copy)))
    cmd = shlex.split(entry['command'])
    cmd[cmd.index(entry['file'])]=str(unity)
    cmd[cmd.index('-o')+1]=str(WORK/'stage.o')
    subprocess.run(cmd,cwd=BUILD,check=True)
    cmd = shlex.split((BUILD/'CMakeFiles/aspect.exe.release.dir/link.txt').read_text())
    cmd[cmd.index(entry['output'])]=str(WORK/'stage.o')
    cmd[cmd.index('-o')+1]=str(WORK/'aspect-release')
    subprocess.run([x for x in cmd if not x.startswith('-Wl,--dependency-file=')],cwd=BUILD,check=True)

def replay(label):
    parent, gen, last = CASES[label]
    dest = WORK/label
    dest.mkdir()
    for name in ('base.prm','to100.prm','run.prm'):
        shutil.copy2(PROD/name,dest)
    restart=dest/'output/restart'
    shutil.copytree(parent/f'output/restart/{gen:02}',restart/f'{gen:02}')
    (restart/'last_good_checkpoint.txt').write_text(str(gen))
    with (dest/'run.prm').open('a') as prm:
        prm.write(f'\nsubsection Termination criteria\n set Termination criteria = end step\n set End step = {last}\nend\n')
    env=dict(os.environ,LD_LIBRARY_PATH='/opt/openmpi/5.0.6/lib',OMP_NUM_THREADS='1',DEAL_II_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    cmd=['/opt/openmpi/5.0.6/bin/mpiexec','--mca','accelerator','null','--bind-to','none','-n','4','bash','-c',
         'cores=(0 1 3 6); exec taskset -c "${cores[OMPI_COMM_WORLD_LOCAL_RANK]}" "$@"','rank',str(WORK/'aspect-release'),'run.prm']
    with (dest/'solver.log').open('w') as log:
        subprocess.run(cmd,cwd=dest,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)

if __name__=='__main__':
    WORK.mkdir(exist_ok=True)
    for label in sys.argv[1:]:
        if label=='build': build()
        else: replay(label)
