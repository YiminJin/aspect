"""Independent full-path checks and compact reductions after native completion."""
from pathlib import Path
import json
import sys
from steering import here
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


def process(root,name,dose):
    data = root/"data"
    tag = key(name,dose)
    stop = (root/"work"/tag/"failed.npz").exists()
    report = data/f"checked-{tag}.json"
    records = products(data,name,dose,stop)
    scripts = [here/(s+".py") for s in observers]
    def hashes():
        return {p.name:digest(p) for p in records+scripts}
    if report.exists():
        assert hashes()==json.loads(report.read_text()),tag
        return
    if dose or name=="3_f_0_split":
        verify(root,tag)
    observe(root,name,dose)
    report.write_text(json.dumps(hashes(),sort_keys=True,indent=2)+"\n")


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
