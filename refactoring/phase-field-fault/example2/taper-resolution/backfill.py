"""Replay hidden coarse residuals at published clocks and check every observation."""
import csv
import shutil
import subprocess
import sys

import numpy as np
from archive import directory, FRONT, strips
from margins import ROOT, WORK, table
from run import HERE, PROD, launch

# Re-enter the actual production parent at changes in effective timestepping.
CASES={'history-early':(0,2511,None), 'history-late':(2511,3318,FRONT/'stage2/output/restart/02')}

def prepare(name):
    start,end,parent=CASES[name]
    dest=WORK/name
    dest.mkdir()
    for filename in ('base.prm','to100.prm','run.prm'):
        shutil.copy2(PROD/filename,dest)
    if parent:
        meta=dict(line.split(maxsplit=1) for line in (parent/'metadata.txt').read_text().splitlines())
        assert int(meta['timestep_number'])==start+1
        restart=dest/'output/restart'
        shutil.copytree(parent,restart/parent.name)
        (restart/'last_good_checkpoint.txt').write_text(str(int(parent.name)))
        shutil.copy2(strips(directory(start),start),dest/'output')
    observer=ROOT/'build-granite-warm-release/observer/libgranite_history.release.so'
    clock=WORK/'clock-observer/libgranite_clocks.release.so'
    assert observer.is_file() and clock.is_file()
    with (dest/'run.prm').open('a') as prm:
        prm.write(f"""
set Additional shared libraries = {observer}, {clock}
set Resume computation = {'true' if parent else 'false'}
set End time = 0.10035
subsection Termination criteria
  set Termination criteria = end step
  set End step = {end}
end
subsection Time stepping
  set List of model names = fault RSF, growing fault refinement, archived granite clock
  subsection Fault RSF
    set Maximum slip fraction = {0.2 if parent else 0.1}
    set Proposal safety factor = {0.9 if parent else 1}
  end
end
""")

def phase(folder,step):
    data={}
    for f in sorted(folder.glob(f'granite-phase-{step:04}-r*.csv')):
        with f.open() as stream:
            reader=csv.reader(stream)
            next(reader)
            for row in reader:
                key=tuple(map(float,row[:4]))
                assert key not in data
                data[key]=np.array(row[4:],dtype=float)
    assert data,(folder,step)
    return data

def compare_steps(label,steps):
    folder=WORK/label/'output'
    for step in steps:
        original=directory(step)
        a=table(strips(original,step))
        b=table(strips(folder,step))
        assert len(a)==len(b)==48
        err={'step':step}
        for field in ('section','xi','formed','time_s','V','age_s','slip','beta'):
            x,y=(np.array([float(r[field]) for r in frame]) for frame in (a,b))
            if field in ('section','xi','formed'):
                np.testing.assert_array_equal(x,y)
            else:
                tol={'time_s':1e-14,'beta':1e-7}.get(field,1e-11)
                np.testing.assert_allclose(y,x,rtol=0 if field=='time_s' else 1e-7,atol=tol,
                                           err_msg=f'{label} step {step} field {field}')
                err[field]=float(np.max(np.abs(y-x)))
        ca,cb=phase(original,step),phase(folder,step)
        errors=np.array([np.max(np.abs(cb.get(cell,0.)-ca.get(cell,0.))) for cell in ca.keys()|cb.keys()])
        assert np.max(errors)<1e-7,(step,np.max(errors))
        for cell in ca.keys()|cb.keys():
            x,y=ca.get(cell,0.),cb.get(cell,0.)
            assert np.all(np.abs(y-x)<=1e-9+1e-7*np.abs(x)),(step,cell)
        err['phase']=np.max(errors)
        yield err

def verify(label):
    start,end,_=CASES[label]
    measures=table(WORK/label/'margins.csv')
    assert [int(r['step']) for r in measures]==list(range(start+1,end+1))
    result=list(compare_steps(label,range(start+1,end+1)))
    with (WORK/label/'verified.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=result[0])
        w.writeheader()
        w.writerows(result)

if __name__=='__main__':
    for arg in sys.argv[1:]:
        if arg=='build':
            from recover import FALLBACK, build
            if not (FALLBACK/'aspect-release').is_file(): build()
            src=HERE/'clock-observer'
            dst=WORK/'clock-observer'
            subprocess.run(['cmake','-S',str(src),'-B',str(dst),
                            '-DAspect_DIR='+str(ROOT/'build-granite-warm-release/install/lib/cmake/Aspect'),
                            '-DCMAKE_CXX_COMPILER=/opt/gcc/12.4.0/bin/g++','-DCMAKE_BUILD_TYPE=Release'],check=True)
            subprocess.run(['cmake','--build',str(dst),'-j1'],check=True)
        else:
            if not (WORK/arg).exists(): prepare(arg)
            if not (WORK/arg/'exit').is_file(): launch(arg,WORK/'fine-recorder/aspect-release')
            assert (WORK/arg/'exit').read_text().strip()=='0'
            verify(arg)
