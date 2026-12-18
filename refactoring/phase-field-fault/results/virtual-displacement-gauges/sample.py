"""Sample the fixed-wall hold at accepted endpoints and register signed changes."""
from itertools import product
import sys
import time

import numpy as np

from archives import (root, data, keys, original, inputs, fingerprint, save, table, ell)
from gauges import Gauges, crossings, thresholds, increment, blend, sites, spacings, G

baseline = {0.5:(1.33281,1.83523), 1.:(1.87665,2.29835), 1.5:(1.68066,1.76955), 4.:(0.,0.)}


def hold(grid,model):
    start = time.process_time()
    spec, path, written = inputs(grid,model)
    files = sorted(path.glob("step*.npz"))
    meta = fingerprint(spec,path,written,files)
    assert meta["digest"] == original[grid,model]["digest"]
    gauges = Gauges(spec.plane())
    last = 0.
    series = []
    for step,file in enumerate(files,1):
        with np.load(file) as raw:
            assert raw["case"].item() == written.identity and file.name == f"step{step:04d}.npz"
            mid,t = raw["mtime"].item(), raw["etime"].item()
            assert last < mid < t and abs(mid-.5*(last+t)) < 1.e-17
            assert abs(raw["mshear"]-spec.shear(mid)) < 1.e-6
            assert abs(raw["eshear"]-spec.shear(t)) < 1.e-6
            if t >= spec.T:
                assert raw["eshear"] == 82.e6
            assert not last < spec.T < t
            last = t
            if t >= spec.T:
                j = gauges.signal(raw["eu"],spec.shear(t))
                assert np.max(abs(j[-1])) < 1.e-18
                series.append((step,t,raw["eslip"][0],j))
    steps,t,core,signal = map(np.array,zip(*series))
    assert t[0] == spec.T and abs(t[-1]-40.e-6) < 1.e-16
    assert (np.diff(core) > 0).all()
    np.savez(root/f"{grid}-{model}.npz",steps=steps,t=t,core=core,signal=signal)
    return dict(end=t[-1],samples=len(t),cpu=time.process_time()-start)


def registrations(core,signal):
    yield "internal",core,np.array([60.,70.])*1.e-6,0,0
    yield "wall",signal[-1,:,0],thresholds,0,0
    axis = signal[1,:,0]
    yield "axis",axis,thresholds,0,0
    for magnitude in (1,5,10):
        for left,right in product((-magnitude,magnitude),repeat=2):
            yield "shift",axis,thresholds+np.array([left,right])*1.e-9,left,right


def register(grid,model,rows):
    meta = dict(grid=grid,model=model)
    summary = hold(grid,model)
    with np.load(root/f"{grid}-{model}.npz") as raw:
        t,core,steps = raw["t"],raw["core"],raw["steps"]
        signal = raw["signal"].transpose(1,0,2)
    for h,v in zip(spacings,signal):
        for name,values in zip(sites,v.T):
            changes = np.diff(values)
            rows["history"].append(dict(**meta,h=h,site=name,**summary,
                affine_um=2*h*ell*82.e6/G*1.e6,low_um=values.min()*1.e6,high_um=values.max()*1.e6,
                negative=np.count_nonzero(changes < 0),min_step_nm=changes.min()*1.e9))
    for trigger,values,levels,left,right in registrations(core,signal):
        gates = crossings(t,values,levels)
        info = dict(**meta,trigger=trigger,lo_nm=left,hi_nm=right)
        for label,gate in zip(("lo","hi"),gates):
            if "index" in gate:
                i = gate["index"]
                gate.update(step=steps[i],core_um=blend(core,gate)*1.e6,
                            axis_um=blend(signal[1,:,0],gate)*1.e6)
            if trigger != "shift" or gate["status"] != "unique":
                rows["gates"].append(dict(**info,level=label,**gate))
            if trigger == "shift":
                rows["timing"].append(dict(**info,level=label,**gate))
        if any(r["status"] != "unique" for r in gates):
            continue
        lo,hi = gates
        duration = (hi["time"]-lo["time"])*1.e6
        for h,v in zip(spacings,signal):
            if trigger == "shift" and h == 4:
                continue
            change = increment(v,gates)*1.e9
            if (grid,model,trigger) == ("3","base","internal"):
                print(h,duration,change,flush=True)
                assert np.max(abs(change[1:3]*.001-baseline[h])) < 5.e-6
                assert max(abs(r["axis_um"]-target*1.e6) for r,target in zip(gates,thresholds)) < 5.e-9
            selected = v[lo["index"]:hi["index"]+2]
            rows["shifts" if trigger == "shift" else "signals"].append(dict(
                **info,h=h,duration_us=duration,**dict(zip(sites,change)),
                min_step_nm=np.min(np.diff(selected,axis=0))*1.e9))


if __name__ == "__main__":
    assert [r["source"] for r in table(data/"chosen.csv")] == ["P-","P+"]
    for grid in sys.argv[3:] or keys:
        rows = {k:[] for k in ("history","gates","signals","shifts","timing")}
        for g,model in original:
            if g == grid:
                register(grid,model,rows)
        for name,records in rows.items():
            save(root/f"{name}-{grid}.csv",records)
        print(grid,len(rows["signals"]),flush=True)
