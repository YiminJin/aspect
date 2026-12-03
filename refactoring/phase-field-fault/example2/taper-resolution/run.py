"""Build the private recorder and launch either four-rank granite history."""
from pathlib import Path
import importlib.util
import os
import shutil
import subprocess
import sys
import re
from margins import append, extract, table

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
WORK=ROOT/'build-granite-taper-resolution'
PROD=ROOT/'build-granite-pulse-front/stage3-warm-from-2583'

def build(destination=WORK):
    spec=importlib.util.spec_from_file_location('granite_build',HERE.parent/'pulse-tip-diagnosis/replay.py')
    old=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    destination.mkdir(exist_ok=True)
    old.HERE,old.WORK=HERE,destination
    old.build()

def prepare(label):
    dst=WORK/label
    dst.mkdir()
    for name in ('run.prm','base.prm','to100.prm'):
        shutil.copy2(PROD/name,dst)
    if label in ('coarse','fine-late'):
        parent=PROD if label=='coarse' else WORK/'fine'
        source=parent/'output/restart'
        gen=int((source/'last_good_checkpoint.txt').read_text())
        archive=source/f'{gen:02}'
        n=int(next(line.split()[1] for line in (archive/'metadata.txt').read_text().splitlines() if line.startswith('timestep_number ')))-1
        if label=='coarse': assert n==3318
        shutil.copytree(archive,dst/f'output/restart/{gen:02}')
        shutil.copy2(source/'last_good_checkpoint.txt',dst/'output/restart')
        for f in (parent/'output').glob(f'granite-*-{n:04}*.csv'): shutil.copy2(f,dst/'output')
    with (dst/'run.prm').open('a') as prm:
        prm.write('\nset End time = 0.10035\n')
        if label=='fine':
            end=table(ROOT/'build-granite-pulse-front/stage2-from-2511/output/granite-strips-2511.csv')[0]['time_s']
            prm.write(f'set Resume computation = false\nset End time = {end}\n')
            prm.write('subsection Time stepping\n subsection Fault RSF\n set Maximum slip fraction = 0.1\n set Proposal safety factor = 1\n end\nend\n')
        if label.startswith('fine'):
            prm.write('''
subsection Material model
  subsection Phase field fault
    set Target strip width = 0.015625
  end
end
subsection Mesh refinement
  set Initial adaptive refinement = 3
  subsection Growing fault
    set Maximum cell edge = 0.015625
  end
end
''')

def launch(label,executable=None):
    dst=WORK/label
    if not dst.exists(): prepare(label)
    cmd=['/opt/openmpi/5.0.6/bin/mpiexec','--mca','accelerator','null','--bind-to','none','-n','4','bash','-c',
         'cores=(0 1 3 6); exec taskset -c "${cores[OMPI_COMM_WORLD_LOCAL_RANK]}" "$@"','rank',str(executable or WORK/'aspect-release'),'run.prm']
    env=dict(os.environ,LD_LIBRARY_PATH='/opt/openmpi/5.0.6/lib',OMP_NUM_THREADS='1',DEAL_II_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    with (dst/'solver.log').open('x') as log:
        with subprocess.Popen(cmd,cwd=dst,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True) as proc:
            step=None
            for line in proc.stdout:
                log.write(line)
                log.flush()
                match=re.match(r'^\*\*\* Timestep (\d+):',line)
                if match: step=int(match[1])
                if step and re.search(r'Granite history\s+accepted strip rates',line):
                    append(dst/'margins.csv',extract(dst/'output',step))
            rc=proc.wait()
    (dst/'exit').write_text(str(rc)+'\n')
    if rc: raise RuntimeError(f'{label} exited {rc}')

if __name__=='__main__':
    WORK.mkdir(exist_ok=True)
    for action in sys.argv[1:]:
        if action=='build': build()
        elif action in ('fine','fine-late','coarse'): launch(action)
        else: raise ValueError(action)
