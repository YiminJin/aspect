"""Inject one sampled pressure in the private recorder; exercise production admission and filtering."""
import csv
import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np

work, template, binary = (Path(p).resolve() for p in sys.argv[1:])
work.mkdir(exist_ok=False)
observed = template / "crop-output"
# Choose active samples relative to the upper physical edge on the non-root owner.
data = np.fromfile(observed/"band-0-r1.bin").reshape(-1,33)
cells = {int(row["index"]):row["cell"] for row in csv.DictReader((observed/"cells-0-r1.csv").open())}
x,y = data[:,3:5].T

def nearest(mask, xx, yy):
    admitted = np.flatnonzero(mask)
    return data[admitted[np.argmin((x[admitted]-xx)**2 + (y[admitted]-yy)**2)]]

inside = nearest(y < 46.875,62.5,46.875)
outside = nearest(y > 46.875,62.5,46.875)
wedge = nearest(data[:,7]>0,76.,1.)
assert inside[10] == outside[10] and inside[9]>0 and outside[9]>0 and wedge[11]==1
vertices=np.loadtxt(template/"crop-vertices.txt",skiprows=2)
j=int(inside[10])+1
cut=np.linalg.norm(vertices[j,1:3]-vertices[0,1:3])
for name,row,raw,extra,expected in (
        ("signed",inside,-5e6,"","accepted"), ("zero",inside,0,"","accepted"),
        ("wedge",wedge,-1,"","accepted"), ("outside",outside,-5e6,"","rejected-raw"),
        ("mixed",inside,-5e6,f"set Deep creep start arclength = {cut:.17g}","rejected-raw"),
        ("unfiltered",inside,-5e6,"set Normal traction filter length = 0","rejected-raw"),
        ("nonfinite",inside,"nan","","rejected-raw"),
        ("filtered",inside,-1e15,"","rejected-filtered")):
    case=work/name
    case.mkdir()
    for file in ("plugins","crop.prm","production.prm","crop-vertices.txt"):
        (case/file).symlink_to((template/file).resolve())
    (case/"probe.prm").write_text("include crop.prm\nset End time = 1600\n"
        "set Nonlinear solver failure strategy = abort program\nsubsection Material model\n"
        " subsection Phase field fault\n"+extra+"\n end\nend\n")
    cell=cells[int(row[0])]
    env=os.environ|dict(CONTACT_TEST_CELL=cell, CONTACT_TEST_Q=str(int(row[2])), CONTACT_TEST_RAW=str(raw),
                        OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", DEAL_II_NUM_THREADS="1", MKL_NUM_THREADS="1")
    with (case/"log").open("w") as out:
        rc=subprocess.run(["mpiexec","-n","2",binary,"probe.prm"],cwd=case,env=env,stdout=out,stderr=subprocess.STDOUT).returncode
    log=(case/"log").read_text(errors="replace")
    lines=[line for line in log.splitlines() if f"Fault contact closure {expected}" in line
           and f"cell={cell} q={int(row[2])} " in line and "raw_violations=1 rank=1 " in line]
    if not lines or (rc==0)!=(expected=="accepted"):
        raise ValueError(f"{name}: exit {rc}, missing {expected} single-owner diagnostic; see {case/'log'}")
    line=lines[0]
    assert ("inside=0" if name=="outside" else "inside=1") in line
    if expected!="rejected-raw":
        filtered=float(line.split("filtered_Pa=")[1])
        assert np.isfinite(filtered) and (filtered>0)==(expected=="accepted")
    if expected.startswith("rejected") and list((case/"crop-output").glob("fault-profile-*")):
        raise ValueError(f"{name}: published a rejected trial")
    print(name,line,flush=True)

# Independent column of the actual filter, with the original signed RHS. The
# accepted velocities do not depend on resolved friction when all rows are imposed.
frame = lambda case: np.loadtxt(work/case/"crop-output/fault-profile-0000000.txt",skiprows=3)
station=frame("zero")[:,1]
A=np.zeros((16,16)); rhs=np.zeros(16)
for p in sorted(observed.glob("band-0-r*.bin")):
    a=np.fromfile(p).reshape(-1,33)
    k=a[:,10].astype(int); f=a[:,11]; w=a[:,5]*a[:,9]
    interior=(a[:,7]<0)&(a[:,7]>-station[-1])
    stiffness=20**2*interior/np.diff(station)[k]**2
    for i,N in enumerate((1-f,f)):
        for j,M in enumerate((1-f,f)):
            np.add.at(A,(k+i,k+j),w*(N*M+((-1)**(i+j))*stiffness))
k=int(inside[10]); f=inside[11]
rhs[k:k+2]=-5e6*inside[5]*inside[9]*np.array([1-f,f])
expected=np.linalg.solve(A,rhs)
actual=(frame("signed")-frame("zero"))[:,9]
np.testing.assert_allclose(actual,expected,rtol=1e-7,atol=2e-6)
print("Signed minus zero filtered nodal response (Pa), amplitude and max error:",max(abs(expected)),max(abs(actual-expected)))
