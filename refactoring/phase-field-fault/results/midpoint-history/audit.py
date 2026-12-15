"""Condense full step records only after the measured paths are complete."""
from pathlib import Path
import sys
import csv
import numpy as np
from slip_control import check, save

folder = Path(sys.argv[1])


def records(name):
    with (folder/(name+".csv")).open() as stream:
        for record in csv.DictReader(stream):
            for key,value in record.items():
                try:
                    record[key] = float(value)
                except ValueError:
                    pass
            yield record


def collect(names,suffix):
    return [row for name in names for row in records(name+"-"+suffix)]


def first(items,**criteria):
    rows = [item for item in items if all(item[k]==v for k,v in criteria.items())]
    assert len(rows)==1,criteria
    return rows[0]


names = [name+"-"+space for name in ("base-128","base-512","base-1024","fine-2048","quad-2048")
         for space in ("uniform","Q2")]
holds = collect(names,"holds")
save(folder,"holds",holds)
ramps = collect(names+["base-4096-uniform","base-4096-Q2"],"ramps")
save(folder,"ramps",ramps)
edges = list(records("edge"))
comparison,uncertainty = [],[]


def held(name,space,mode,du):
    return first(holds,name=name,space=space,mode=mode,du=du,
                 holds=4,unloads=1,control="midpoint")


for line in (folder/"companion.txt").read_text().splitlines()[1:]:
    name,mode,du,kkt,work,center,*_,net,local = line.split()
    du = float(du)
    actual = held(name,"uniform",mode,du)
    record = first(ramps,name=name,space="uniform",du=du)
    comparison.append(dict(name=name,mode=mode,du=du,net=actual["change"],reference=float(net)*1.e-6,
                           local=actual["local"],ref_local=float(local)*1.e-6,
                           error=record["error"],ref_error=float(work),center=actual["center_pct"],
                           ref_center=float(center)))
    for measured,target in ((actual["change"],float(net)*1.e-6),(actual["local"],float(local)*1.e-6)):
        check(measured,target,1.e-13,.01)
        if abs(target)>1.e-13:
            assert measured*target>0.
    check(record["error"],float(work),1.e-12,.01)
    check(actual["center_pct"],float(center),1.e-9,.01)
save(folder,"comparison",comparison)

for space in ("uniform","Q2"):
    for du in (.1,.05,.025,.0125,.00625):
        for quantity in ("change","local"):
            def measured(name,step):
                return held(name,space,"wall",step)[quantity]
            value = measured("fine-2048",du)
            coarse = abs(value-measured("base-1024",du))
            fine = first(edges,name="base-4096",space=space,mode="wall",step=1,du=du)
            finer = abs(value-fine[quantity])
            # Use the largest relative order change at either end of the requested range.
            relative = max(abs(measured("quad-2048",v)/measured("fine-2048",v)-1) for v in (.1,.0125))
            estimate = coarse+finer+abs(value)*relative+1.e-13
            uncertainty.append(dict(space=space,du=du,quantity=quantity,value=value,
                                    coarser=coarse,finer=finer,quadrature_fraction=relative,
                                    estimate=estimate,relative=estimate/abs(value)))
save(folder,"uncertainty",uncertainty)

steps = []
for space in ("uniform","Q2"):
    for row in records("fine-2048-"+space):
        if row["label"] in ("ramp","wall-1-4-midpoint","slip-1-4-midpoint","wall-1-4-damped"):
            steps.append(dict(space=space,**row))
save(folder,"steps",steps)
for r in holds:
    if r["control"]=="quiet":
        assert max(r["travel"],r["total_local"])<1.e-12
    if r["mode"]=="wall" and r["control"]=="damped":
        check(r["loss"],8*r["available"]/9)
        check(r["hold_defect"],r["loss"])
    if r["control"]=="midpoint":
        check(r["travel"],r["holds"]*abs(r["change"]),1.e-13)
        check(r["total_local"],r["holds"]*r["local"],1.e-13)
