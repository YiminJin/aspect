"""Check completed dynamics before combining measurements across histories."""
from pathlib import Path
import sys
import time

from archive import History, jobs, save, table
from campaign import validate, digest, version
from summary19 import cost, physical
from sections19 import run
from observe19 import reduce
from support19 import check as support
from release19 import release
from mirror19 import mirror
from work import ramp
from decompose import calculate
from drive import audit
from slices import calculate as localization
from clipped import check as estimate


def check_physics(folder):
    data = physical(folder)
    for key,limit in dict(momentum=1.e-13,divergence=1.e-13,gauge_Pa=1.e-5,ratio=1.,
                          projection=5.e-10,inventory=1.e-15,age=1.e-13,travel=1.e-15,
                          local=1.e-15,law_Pa=1.e-4,weak=1.,identity=1.e-9,wall_error=1.e-9).items():
        assert data[key]<limit,(folder.name,key,data[key])
    assert data["ratio_age"]<=.43 and data["wall_margin"]>0 and data["components"]==1
    assert data["min_C"]>0 and abs(data["us"]-44)<1.e-9
    assert len(table(folder/"release.csv"))==len(table(folder/"events.csv"))
    line = table(folder/"line.csv")
    assert max(float(r[k]) for r in line for k in ("energy_error","return_error"))<1.e-9
    return data


def certificate(root,index):
    name = jobs[index]
    folder = root/"work"/name
    record = validate(root,index)
    check_physics(folder)
    costs = cost(folder)
    assert costs["steps"]==int(record["steps"])
    paths = [folder/(k+".csv") for k in ("audit","release","samples","front","passages",
                                         "centroid","profiles","line","support","cost")]
    labels = ["drive","balance","rows","feet","band","station","parts","ramp"]
    if "_f_" not in name:
        labels.append("clipped")
    paths.extend(root/"data"/(k+"-"+name+".csv") for k in labels)
    ramp_data = table(root/"data"/("ramp-"+name+".csv"))
    assert abs(float(ramp_data[-1]["us"])-8)<1.e-9
    assert len(table(root/"data"/("balance-"+name+".csv")))==12
    return dict(name=name,job=index,version=version,**record,manifest=digest(root/(name+".json")),
                **{p.stem.split("-")[0]+"_hash":digest(p) for p in paths})


def verify(root,index):
    name = jobs[index]
    start = time.process_time()
    validate(root,index)
    run(root,name)
    reduce(root,name)
    release(root,name)
    support(root,name)
    ramp(root,name)
    h = History(root,name)
    def write(label,records):
        save(root/"data"/(label+"-"+name+".csv"),records)
    write("parts",calculate(h))
    for key,records in zip(("drive","balance","rows"),audit(h)):
        write(key,records)
    for key,records in zip(("feet","band","station"),localization(h)):
        write(key,records)
    if "_f_" not in name:
        write("clipped",list(estimate(h)))
    record = certificate(root,index)
    record["check_cpu_s"] = time.process_time()-start
    save(root/"data"/("verified-"+name+".csv"),[record])
    print("Verified",name,record["steps"],record["check_cpu_s"],flush=True)


def opposite(name):
    grid,bend,beta,*suffix = name.split("_")
    return "_".join((grid,{"m":"p","p":"m","f":"f"}[bend],str(-int(beta)),*suffix))


def mirrors(root,index):
    name = jobs[index]
    other = opposite(name)
    for n in (name,other):
        path = root/"data"/("verified-"+n+".csv")
        assert table(path)[0]["name"]==n
    # Run the original complete native mirror checks. Only a passing
    # comparison earns a separate record for the decision reader.
    mirror(root,name,other)
    output = root/"data"/("mirror-"+name+".csv")
    save(root/"data"/("checked-"+name+".csv"),[dict(plus=name,minus=other,sha=digest(output))])


if __name__=="__main__":
    root = Path(sys.argv[1])
    for request in sys.argv[2:]:
        if request.startswith("m"):
            mirrors(root,int(request[1:]))
        else:
            verify(root,int(request))
