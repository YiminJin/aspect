"""Link a separate private executable for the rejection and bound probes."""
import json
from pathlib import Path
import shlex
import shutil
import subprocess

from run import BASE, HERE, ROOT, WORK

dest = BASE/"solver"
src = dest/"src"
base = ROOT/"build-6b/release"
if not src.exists():
    shutil.copytree(WORK/"src",src)
    subprocess.run(["patch","-p1","-i",HERE/"probes.patch"],cwd=src,check=True)
db = json.loads((base/"compile_commands.json").read_text())
link = shlex.split((base/"CMakeFiles/aspect.exe.release.dir/link.txt").read_text())
for entry in db:
    key = entry.get("output")
    if key not in link:
        continue
    previous = WORK/Path(key).name
    if not previous.exists():
        continue
    unity = Path(entry["file"])
    includes = (WORK/unity.name).read_text()
    if any(name in includes for name in ("midpoint_krylov.cc","time_stepping/fault_rsf.cc")):
        source = dest/unity.name
        source.write_text(includes.replace(str(WORK/"src"),str(src)))
        obj = dest/previous.name
        cmd = shlex.split(entry["command"])
        cmd[cmd.index("-c")+1] = str(source)
        cmd[cmd.index("-o")+1] = str(obj)
        cmd.insert(1,"-I"+str(src/"include"))
        subprocess.run(cmd,cwd=base,check=True)
    else:
        obj = previous
    link[link.index(key)] = str(obj)
link[link.index("-o")+1] = str(dest/"aspect-release")
subprocess.run([s for s in link if not s.startswith("-Wl,--dependency-file=")],cwd=base,check=True)
