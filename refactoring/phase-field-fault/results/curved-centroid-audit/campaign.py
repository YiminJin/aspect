"""One fresh or resumed 19B.2 case. Shared entry point for local and array jobs."""
from hashlib import sha256
import argparse
import json
import os
from pathlib import Path
import subprocess

from archive import base, previous, here, jobs, case, propagate, hashes, table
from wall import Domain

version = "19B.2-exact-lift-v1"


def digest(file):
    return sha256(file.read_bytes()).hexdigest()


def identity(index):
    spec = case(jobs[index])
    library = Path(os.environ["UMFPACK"]).resolve()
    inputs = [previous/"checksums.sha256",previous/"jobs.txt",here/"archive.py",
              here/"wall.py",here/"campaign.py",library]
    return dict(tag=version,base=base,index=index,name=jobs[index],case=str(spec.identity),
                inversion=True,exhaust=False,library=library.name,
                sha256={p.name:digest(p) for p in inputs})


def validate(root,index):
    name = jobs[index]
    manifest = json.loads((root/(name+".json")).read_text())
    assert manifest==identity(index)
    folder = root/"work"/name
    assert not (folder/"failed_parent.npz").exists()
    values = hashes(folder)
    rows = table(folder/"audit.csv")
    assert len(rows)==2*int(values["steps"])
    assert all(int(r["step"])==i//2+1 for i,r in enumerate(rows))
    assert max(float(r[k]) for k in ("wall_error","identity") for r in rows)<1.e-9
    return values


def run(root,index,until,resume):
    assert __debug__ and propagate.Domain is Domain
    assert all(os.environ[k]=="1" for k in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"))
    subprocess.run(["sha256sum","--quiet","-c","checksums.sha256"],cwd=previous,check=True)
    name = jobs[index]
    root.mkdir(parents=True,exist_ok=True)
    (root/"data").mkdir(exist_ok=True)
    file = root/(name+".json")
    manifest = identity(index)
    if resume:
        assert json.loads(file.read_text())==manifest
    else:
        with file.open("x") as stream:
            json.dump(manifest,stream,indent=2,sort_keys=True)
    print(version,index,name,until,resume,flush=True)
    propagate.advance(root,name,until,resume,os.environ["UMFPACK"],True,False)
    if until==44:
        print(validate(root,index),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("index",type=int,choices=jobs)
    parser.add_argument("--until",type=float,default=44.)
    parser.add_argument("--resume",action="store_true")
    run(**vars(parser.parse_args()))
