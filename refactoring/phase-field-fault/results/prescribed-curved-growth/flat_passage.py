"""Straight finite markers from the independent, reflected quadrant histories."""
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np

from chart import State, table, loading, save
from propagate import case
from straight import source, quadrant, reflected
from sections19 import observe
from observe19 import reduce

expected = {"3": (21,35.25,40.375,371), "4": (20.75,34.875,39.875,369),
            "4s": (20.75,34.75,39.75,368), "3h": (21,35.25,40.3125,728)}


def check(rows,mesh):
    for side in (-1,1):
        times = {float(r["x"]):r for r in rows if int(r["side"])==side and r["test"]=="joint"}
        for x,t in zip((1.75,2.25,2.50),expected[mesh]):
            assert abs(float(times[x]["upper"])-t)<1.e-9,(x,t,times[x])
        assert int(times[2.50]["step"])==expected[mesh][-1]
        assert not times[2.75]["upper"]


def compare(root,control,mesh):
    name = mesh+"_f_0"
    folder = root/"reflected/work"/name
    folder.mkdir(parents=True,exist_ok=True)
    q = quadrant(mesh).plane()
    o = case(name).plane()
    paths = source(control,mesh)+sorted((root/"old"/mesh).glob("step*.npz"))
    def full(k):
        old = State.initial(q) if k==0 else loading.read(paths[k-1])[1]
        return reflected(o,q,old)
    def light(k):
        s = full(k)
        return SimpleNamespace(time=s.time,d=s.d,slip=s.slip,travel=s.travel,birth=s.birth)
    fields = [light(j) for j in range(len(paths)+1)]
    times,passes = observe(o,fields,name)
    save(folder/"front.csv",times)
    save(folder/"passages.csv",passes)
    check(passes,mesh)
    print(mesh,times[-2],flush=True)
    reduce(root/"reflected",name,full)


def comparison(root):
    folder = root/"work/3_f_0"
    old = root/"reflected/work/3_f_0"
    rows = table(folder/"passages.csv")
    check(rows,"3")
    diffs = {}
    for file,ids,compare in (("passages",("side","x","test"),("lower","upper","slip","travel")),
                             ("front",("step","side"),("s002","r002","s020","r020","core","us"))):
        def load(path):
            return {tuple(r[k] for k in ids):r for r in table(path/(file+".csv"))}
        a,b = load(old),load(folder)
        assert a.keys()==b.keys()
        for key in compare:
            assert all(bool(a[i][key])==bool(b[i][key]) for i in a)
            diffs[key] = max(abs(float(a[i][key])-float(b[i][key])) for i in a if a[i][key])
    print(diffs)
    save(root/"data/flat_passage.csv",[diffs])
    assert max(diffs.values()) < 1.e-8


if __name__=="__main__":
    root,control = map(Path,sys.argv[1:3])
    for name in sys.argv[3:]:
        if name=="check":
            comparison(root)
        else:
            compare(root,control,name)
