"""Replay the existing two-rank BP3 startup and checkpoint continuation with an installed executable."""
import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np

p = argparse.ArgumentParser(description=__doc__)
for name in ("executable","plugin","reference","destination"):
    p.add_argument(name,type=lambda s: Path(s).resolve())
args=p.parse_args()
args.destination.mkdir(parents=True,exist_ok=False)
(args.destination/"plugins").mkdir()
(args.destination/"plugins/libbp3_qd.release.so").symlink_to(args.plugin)
shutil.copy2(args.reference/"historical-vertices.txt",args.destination)
env=dict(os.environ,OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",DEAL_II_NUM_THREADS="1",MKL_NUM_THREADS="1")
for last in (1,3):
    tag=f"step-{last}"
    shutil.copyfile(args.reference/f"{tag}-input.txt",args.destination/f"{tag}.prm")
    log=args.destination/f"{tag}.log"
    with log.open("w") as f:
        subprocess.run(["/opt/openmpi/5.0.6/bin/mpiexec","-np","2",args.executable,f"{tag}.prm"],
                       cwd=args.destination,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
    for pattern in (r"^\*\*\* Timestep .*",r"Coupled fault Newton (\d+):"):
        expected=re.findall(pattern,(args.reference/f"{tag}.log").read_text(),re.M)
        found=re.findall(pattern,log.read_text(),re.M)
        if not expected or found!=expected:
            raise ValueError((pattern,expected,found))
    print(tag,found)
for i in range(4):
    a,b=(root/"historical-output"/f"fault-profile-{i:07}.txt" for root in (args.reference,args.destination))
    if a.read_text().splitlines()[:3]!=b.read_text().splitlines()[:3]:
        raise ValueError(f"Clock, selection or columns changed at {i}")
    x,y=(np.loadtxt(f,skiprows=3) for f in (a,b))
    if not np.isfinite(y).all(): raise ValueError(f"Nonfinite profile at {i}")
    np.testing.assert_array_equal(x[:,:4],y[:,:4])
    # Compare solver outputs with the existing cropped BP3 cross-layout absolute budgets.
    for col, atol in enumerate((1e-20,2e-6,2e-15,2e-6,2e-6,2e-6,2e-6), start=4):
        np.testing.assert_allclose(x[:,col],y[:,col],rtol=0,atol=atol)
    print(i,"max rate and age errors",np.max(abs(x[:,4:6]-y[:,4:6]),axis=0))
