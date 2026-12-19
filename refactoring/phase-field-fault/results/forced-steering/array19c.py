"""Generate and check input manifests for pending cases. No submission code."""
import argparse
import json
from pathlib import Path
import shutil

from steering import here, base, version
from parents import parent, digest, source, generated
from evolve import advance, key, manifest
from chart import loading, save, table
from summary19 import chain


def record(root,index,tag):
    name,dose = tag.split("@")
    spec,path,(start,release,queue) = parent(root,name,int(dose))
    prior = path.with_name("step%04d.npz"%(int(path.stem[4:])-1))
    checked = json.loads((root/"parent"/(name+".json")).read_text())
    assert digest(prior)==checked["prior"] and digest(path)==checked["sha256"]
    assert abs(start.time-28.e-6)<1.e-16 and abs(queue[-1]-44.e-6)<1.e-16
    cfg = manifest(root,name,spec)
    return dict(index=index,tag=tag,base=base,rule=version,parent=path.name,sha256=digest(path),
                prior=prior.name,prior_sha256=digest(prior),certificate=cfg["sha256"][name+".json"],
                source=chain([here/(s+".py") for s in ("steering","evolve","parents","balance19c")]),
                library=cfg["sha256"][next(k for k in cfg["sha256"] if k.startswith("libdeal"))],
                rank=1,threads=1,memory_MiB=2048,minutes=40 if name[0]=="4" else 25,
                output=f"task-{index:02d}-{tag}")


def stage(root,out,idx,execute):
    rows = table(here/"data/pending.csv")
    for j,row in enumerate(rows):
        if idx is not None and j!=idx:
            continue
        identity = record(root,j,row["tag"])
        assert {k:str(v) for k,v in identity.items()}==row
        task = out/row["output"]
        assert not task.exists()
        print(j,row["tag"],row["parent"],row["output"],"verified")
        if execute:
            name,dose = row["tag"].split("@")
            (task/"parent").mkdir(parents=True)
            (task/"manifests").mkdir()
            shutil.copy2(root/"parent"/(name+".json"),task/"parent")
            if name in generated:
                dest = source(task,name)
                dest.mkdir(parents=True)
                for k in ("parent","prior"):
                    shutil.copy2(source(root,name)/row[k],dest)
            advance(task,name,int(dose))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--prepare",nargs="+")
    parser.add_argument("--index",type=int)
    parser.add_argument("--execute",action="store_true")
    args = parser.parse_args()
    if args.prepare:
        assert not args.execute and len(args.prepare)==len(set(args.prepare))
        save(here/"data/pending.csv",[record(args.root,i,tag) for i,tag in enumerate(args.prepare)])
    if args.index is not None:
        assert 0<=args.index<len(table(here/"data/pending.csv"))
    assert not args.execute or args.index is not None
    stage(args.root,args.out,args.index,args.execute)
