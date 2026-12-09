"""Run the prescribed C1 checks in fresh directories. Stop at a failed stationary gate."""
import argparse
from pathlib import Path
import subprocess
import sys
import filecmp

HERE=Path(__file__).resolve().parent
PILOT=HERE.parents[3]/'benchmarks/growing_fault/nodal_friction'
sys.path.insert(0,str(PILOT))
from check_finite_slip import measure, compare_ranks
from signed_reference import verify


def run(exe,plugin,root,results,case,speed,ranks,sense=1,retry=False,rsf=True):
    cmd=[sys.executable,str(PILOT/'run.py'),str(exe),str(plugin),str(root/case),
         '--mode','signed-rsf' if rsf else 'finite-slip','--cells','64','--speed',str(speed),
         '--ranks',str(ranks),'--sense',str(sense)]
    if retry:
        cmd.append('--retry')
    subprocess.run(cmd,check=True)
    return measure(root/case,speed,results,rsf,sense)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['exe','plugin','root','results']:
        p.add_argument(name,type=lambda value:Path(value).resolve())
    a=p.parse_args()
    verify()
    subprocess.run([a.exe,'--test'],check=True)
    static=[('plus',1,1,False),('plus-2',2,1,False),('mirror',1,-1,False),('retry',1,1,True)]
    for case,ranks,sense,retry in static:
        failures=run(a.exe,a.plugin,a.root,a.results,case,0,ranks,sense,retry)
        print(case,failures,flush=True)
        if failures: raise SystemExit(1)
    assert not run(a.exe,a.plugin,a.root,a.results,'dashpot',0,1,rsf=False)
    for f in ['ages-1.csv','nodes-1.csv','balance-0001.csv']:
        assert filecmp.cmp(a.root/'plus/output'/f,a.root/'retry/output'/f,shallow=False),f
    for case,speed in [('plus',0),('moving',6)]:
        if speed:
            for name,ranks in [('moving',1),('moving-2',2)]:
                print(name,run(a.exe,a.plugin,a.root,a.results,name,speed,ranks),flush=True)
        dest=a.results/(case+'-mpi')
        dest.mkdir(exist_ok=True,parents=True)
        differences=compare_ranks(a.root/case,a.root/(case+'-2'),dest)
        if differences and not speed: raise ValueError(differences)
        print(case,'MPI comparison',differences,flush=True)


if __name__=='__main__':
    main()
