"""Replay a single accepted interval on the recorder and check it against the ordinary solve."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import numpy as np

p = argparse.ArgumentParser(description=__doc__)
for name in ("run","parent","binary","dest"):
    p.add_argument(name,type=Path)
p.add_argument("--through-step",type=int,help="Finish at this accepted step, keeping all intermediate samples.")
args=p.parse_args()
run,parent,binary,dest=(x.resolve() for x in (args.run,args.parent,args.binary,args.dest))
dest.mkdir(parents=True,exist_ok=False)
shutil.copytree(parent/"restart",dest/"output/restart")
generation=int((parent/"restart/last_good_checkpoint.txt").read_text())
meta=dict(line.split(maxsplit=1) for line in (parent/f"restart/{generation:02}/metadata.txt").read_text().splitlines())
first=int(meta["timestep_number"])
step=args.through_step or first
assert step>=first
if (run/"observer").exists():
    (dest/"observer").symlink_to((run/"observer").resolve(),target_is_directory=True)
shutil.copy2(run/"base.prm",dest)
shutil.copy2(run/"to100.prm",dest)
prm=dest/"sample.prm"
prm.write_text(f"""include to100.prm
subsection Termination criteria
  set Termination criteria = end step
  set End step = {step}
end
""")
env=os.environ|dict(OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",DEAL_II_NUM_THREADS="1")
with (dest/"log").open("w") as log:
    subprocess.run(["mpiexec","-n","2",binary,prm],cwd=dest,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
a=dest/"output"
for s in range(first,step+1):
    tag=f"{s:04}"
    for rank in (0,1):
        name=f"granite-phase-{tag}-r{rank}.csv"
        assert (a/name).read_bytes()==(run/"output"/name).read_bytes()
    name=f"granite-strips-{tag}.csv"
    observed,expected=(np.loadtxt(f/name,skiprows=1,delimiter=",") for f in (a,run/"output"))
    np.testing.assert_array_equal(observed[:,:4],expected[:,:4])
    np.testing.assert_allclose(observed[:,4:],expected[:,4:],rtol=1e-11,atol=1e-14)
    print(f"step {s} at {observed[0,0]:.17g} s; maximum replay rate difference {max(abs(observed[:,4]-expected[:,4])):.5g} m/s; both phase files identical")
