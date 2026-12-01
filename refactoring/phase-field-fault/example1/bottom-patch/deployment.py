"""Validate the extracted pair, compare effective production parameters and restart the two-rank crop."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile
import numpy as np

package, baseline, work, observer = (Path(a).resolve() for a in sys.argv[1:])
sys.path.insert(0,str(package/"tools"))
import run as launcher
import startup
binary = (package/"plugins/aspect-release").resolve(strict=True)
work.mkdir(exist_ok=False)
os.environ.update(OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",DEAL_II_NUM_THREADS="1")
def run(args,cwd,log):
    with (cwd/log).open("w") as stream:
        subprocess.run(args,cwd=cwd,stdout=stream,stderr=subprocess.STDOUT,check=True)

for name in ("production","crop"):
    run([binary,"--validate",name+".prm"],package,name+".validate")
assert hashlib.sha256(baseline.read_bytes()).hexdigest()=="0bb15dae27748bbcfcedde70799116b5f6684c063a13ae4fd395eb24e979eb5d"
with ZipFile(baseline) as z:
    (work/"previous.prm").write_bytes(z.read("bp3/production.prm"))
    assert z.read("bp3/historical-vertices.txt")==(package/"historical-vertices.txt").read_bytes()
(work/"plugins").symlink_to(package/"plugins")
(work/"historical-vertices.txt").symlink_to(package/"historical-vertices.txt")
def settings(prm,cwd):
    data=subprocess.check_output([binary,"--output-json",prm],cwd=cwd,text=True)
    obj,_=json.JSONDecoder().raw_decode(data[data.index("\n{")+1:])
    def entries(section,path=""):
        for k,v in section.items():
            if "alias" in v: continue
            if "value" in v: yield path+k,v["value"]
            else: yield from entries(v,path+k+"/")
    return dict(entries(obj))
old=settings("previous.prm",work); new=settings("production.prm",package)
diff={k:(old.get(k),new.get(k)) for k in sorted(old.keys()|new.keys()) if old.get(k)!=new.get(k)}
assert diff=={"Material model/Phase field fault/Allow filtered prescribed contact closure":("false","true"),
              "Mesh refinement/BP3 historical footprint/Refine bottom contact":("false","true"),
              "Mesh refinement/Initial global refinement":("9","10")},diff
print(len(new),"resolved entries",json.dumps(diff,indent=2),flush=True)

# Assemble the launcher's own bounded step-1 and step-3 inputs. Keep its
# managed filenames in this isolated directory; stage the crop's 16 vertices.
restart=work/"restart"
restart.mkdir()
(restart/"plugins").symlink_to(package/"plugins")
(restart/"historical-vertices.txt").symlink_to(package/"crop-vertices.txt")
crop=(package/"crop.prm").read_text()
overrides="\n".join(l for l in crop.splitlines() if not l.startswith("include") and
                    not l.strip().startswith(("set Output directory","set Fault vertex file")))
original=(package/"production.prm").read_text()+"\n"+overrides+"\n"
os.chdir(restart)
for step in (1,3):
    prm=f"step-{step}.prm"
    Path(prm).write_text(launcher.input_text(original,step==3,step,1))
    run(["mpiexec","-n","2",binary,prm],restart,f"step-{step}.log")
    startup.verify(step,domain=(-62.5,187.5,0.,125.),expected_ids=16)
    for i in range(step+1):
        name=f"fault-profile-{i:07d}.txt"
        assert (Path("historical-output")/name).read_bytes()==(observer/name).read_bytes(),name

mesh=Path("historical-output/bp3-mesh.txt").read_text().splitlines()
names=mesh[0].split(); values=mesh[1].split()
for key,value in (("patch","0"),("band_m","1.953125"),("patch_xmin","-3.90625")):
    mutated=values.copy();mutated[names.index(key)]=value
    f=Path("wrong-"+key+".txt"); f.write_text(mesh[0]+"\n"+" ".join(mutated)+"\n")
    try: startup.check_mesh(f,{2750},(-62.5,187.5,0.,125.),True)
    except ValueError as error: print("Rejected",key,error)
    else: raise RuntimeError("Accepted corrupted mesh "+key)
print("Both restart checks and reference profiles passed.")
