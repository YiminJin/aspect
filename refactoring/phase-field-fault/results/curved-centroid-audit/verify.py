"""Check completed dynamics before combining measurements across histories."""
from pathlib import Path
import sys
import time

from archive import History, jobs, save, table
from campaign import validate, digest
from records19b2 import certificate, opposite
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
