"""Instrument the two owning translation units in a separate Release executable."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import shlex
import subprocess
import sys

here=Path(__file__).resolve().parent
root=Path.cwd()
w,b=(Path(p).resolve() for p in sys.argv[1:])
w.mkdir(exist_ok=True,parents=True)
def insert(text,needle,replacement):
    assert text.count(needle)==1,needle
    return text.replace(needle,replacement)
def snippet(name):
    return (here/(name+'.inc')).read_text()

coh=root/'source/material_model/phase_field_fault/cohesive_curve_history.cc'
s=coh.read_text()
source='        const History &source = outgoing ? *trial : accepted;'
s=insert(s,source,snippet('outgoing')+source.replace('*trial','diagnostic_source'))
needle='            parcel_parent = std::move(incoming);'
s=insert(s,needle,snippet('transport')+needle)
mech=root/'source/simulator/solver/phase_field_fault_assembly.cc'
m=mech.read_text()
m=insert(m,'    Evaluation evaluation;',snippet('recovery_setup')+'    Evaluation evaluation;')
needle='              evaluation.candidate.cells[id].push_back(endpoint_state);'
m=insert(m,needle,snippet('centered')+needle)
sources={mech:m,coh:s}
for p,s in sources.items(): (w/p.name).write_text('#include <fstream>\n'+s)
jobs=[]
for command in json.loads((b/'compile_commands.json').read_text()):
    u=Path(command['file'])
    if 'aspect.exe.release.dir' not in str(u) or not u.name.startswith('unity_'): continue
    original=u.read_text()
    modified=original
    for p in sources: modified=modified.replace(str(p),str(w/p.name))
    if modified==original: continue
    shadow=w/u.name
    shadow.write_text(modified)
    args=shlex.split(command['command'])
    i=args.index('-o')+1
    obj=args[i]
    args[i]=str(w/(u.name+'.o'))
    args[args.index(str(u))]=str(shadow)
    jobs.append((obj,args[i],args))
assert len(jobs)==2
def compile(job):
    subprocess.run(job[2],cwd=b,check=True)
with ThreadPoolExecutor(max_workers=2) as pool:
    list(pool.map(compile,jobs))
args=shlex.split((b/'CMakeFiles/aspect.exe.release.dir/link.txt').read_text())
for obj,new,_ in jobs: args[args.index(obj)]=new
args[args.index('-o')+1]=str(w/'aspect-diagnostic')
subprocess.run([a for a in args if '--dependency-file' not in a],cwd=b,check=True)
