"""Independent full-path checks and compact reductions after native completion."""
from pathlib import Path
import json
import sys
import subprocess
from hashlib import sha256
from steering import archive, here
from parents import digest
from evolve import key
from verify19c import verify
from observe19c import observe
from reflect import verify as reflect

series = ("trace","horizontal","vertical","apex","secant","joint","aligned","growth",
          "band","stations","moments","feet","drive","weak","rows")
tests = ("native","gates","cpu","lines")
observers = ("contours","flanks","history19c","localize","driving","fronts","releases",
             "verify19c","observe19c","walls","calibrate","reflect")


def products(data,name,dose,stop):
    tag = key(name,dose)
    outputs = list(series)
    if dose or name=="3_f_0_split":
        outputs.extend(tests)
    if dose:
        outputs.append("release")
    if stop:
        outputs.append("stop")
    return [data/f"{k}-{tag}.csv" for k in outputs]


def check_report(report,files):
    expected = json.loads(report.read_text())
    actual = {p.name:digest(p) for p in files}
    # Earlier full-path reports predate the optional 40 µs observation
    # horizon. Check their two entry points against that exact commit.
    for module in ("verify19c.py","observe19c.py"):
        if actual[module]!=expected[module]:
            path = str((here/module).relative_to(archive.repo))
            blob = subprocess.check_output(["git","show","e84c65f9b:"+path],cwd=archive.repo)
            actual[module] = sha256(blob).hexdigest()
    assert actual==expected,report


def process(root,name,dose,until=44):
    data = root/"data"
    tag = key(name,dose)
    stop = (root/"work"/tag/"failed.npz").exists()
    report = data/f"checked-{tag}.json"
    records = products(data,name,dose,stop)
    scripts = [here/(s+".py") for s in observers]
    if report.exists():
        check_report(report,records+scripts)
        return
    if dose or name=="3_f_0_split":
        verify(root,tag,until)
    observe(root,name,dose,until)
    hashes = {p.name:digest(p) for p in records+scripts}
    report.write_text(json.dumps(hashes,sort_keys=True,indent=2)+"\n")


def group(root,name,dose):
    for d in (0,dose,-dose):
        process(root,name,d)
    if dose:
        reflect(root,name,dose,name)


if __name__=="__main__":
    root = Path(sys.argv[1])
    for request in sys.argv[2:]:
        name,dose = request.split("@")
        group(root,name,int(dose))
