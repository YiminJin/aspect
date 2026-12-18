"""Verified 28 µs histories. Native archives remain read-only."""
from pathlib import Path
from hashlib import sha256
import json
import os
import sys
import numpy as np
from steering import archive, previous, Branch, Steering, base, version
from chart import save, table, loading, peak
from balance19c import audit, recover
from summary19 import chain
from propagate import advance

archived = archive.archived[:9]
generated = ("4_f_0_split","3h_f_0_split")
names = ("3_f_0_split","3_p_0","3_m_0","4_p_0","3h_p_0","3_p_0_q","3_f_0_split_q",
         "3_p_1","3_m_-1","3_p_-1","3_m_1","3_f_1","3_f_-1")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def source(root,name):
    if name in generated:
        return root/"parent"/"work"/name
    return (archive.archive if name in archived else previous)/"work"/name


def checkpoint(folder,us):
    record, = (r for r in table(folder/"audit.csv")[1::2] if abs(float(r["time"])*1.e6-us)<1.e-9)
    return folder/("step%04d.npz"%int(record["step"]))


def masks(path,old,mid,end):
    with np.load(path) as data:
        assert np.array_equal(data["bound_mid"],mid.d==old.d)
        assert np.array_equal(data["bound_end"],end.d==mid.d)


def validate(root,name):
    folder = source(root,name)
    values = archive.hashes(folder)
    manifest = ""
    if name not in generated:
        expected, = (r for r in table((archive.previous if name in archived else archive.here)
                                     /"data/native.csv") if r["name"]==name)
        assert all(expected[k]==v for k,v in values.items())
        if name not in archived:
            manifest = digest(previous/(name+".json"))
            assert manifest==expected["manifest"]
    path = checkpoint(folder,28)
    prior = path.with_name("step%04d.npz"%(int(path.stem[4:])-1))
    spec = archive.case(name)
    old,_,_ = loading.restore(spec,prior)
    mid,end = loading.read(path)
    state,pending,targets = loading.restore(spec,path)
    masks(path,old,mid,end)
    assert loading.same(end,state) and abs(end.time-28.e-6)<1.e-16
    assert any(abs(t-32.e-6)<1.e-16 for t in targets)
    solver = Steering(spec.plane(),Branch(**vars(spec)))
    assert peak(solver.o.base-loading.read(folder/"start.npz")[1].d)<1.e-12
    rows,work,_ = audit(solver.spec,solver,old,recover(solver,old),mid,end)
    record = dict(version=version,name=name,reference=manifest,**values,step=path.name,
                  sha256=digest(path),prior=digest(prior),pending=int(sum(pending)),queue=len(targets),
                  **{k:max(r[k] for r in rows) for k in ("ratio","momentum","divergence","gauge_Pa",
                     "law_Pa","age","projection","inventory","travel","local","weak","ratio_age")},
                  identity=work["identity"],wall_error=work["wall_error"])
    return record


def certify(root,name):
    record = validate(root,name)
    dest = root/"parent"/(name+".json")
    if dest.exists():
        assert json.loads(dest.read_text())==json.loads(json.dumps(record,default=float))
    else:
        dest.write_text(json.dumps(record,default=float,sort_keys=True,indent=2)+"\n")
    print(name,record["step"],record["ratio"],flush=True)


def parent(root,name,dose):
    record = json.loads((root/"parent"/(name+".json")).read_text())
    assert record["version"]==version and record["name"]==name
    path = source(root,name)/record["step"]
    assert digest(path)==record["sha256"]
    spec = archive.case(name)
    branch = Branch(**vars(spec),dose_MPa=dose,source_sha256=digest(path))
    return branch,path,loading.restore(spec,path)


if __name__=="__main__":
    root = Path(sys.argv[1])
    for name in sys.argv[2:] or names:
        if name in generated and not source(root,name).exists():
            advance(root/"parent",name,umfpack=os.environ["UMFPACK"],inversion=True)
        certify(root,name)
