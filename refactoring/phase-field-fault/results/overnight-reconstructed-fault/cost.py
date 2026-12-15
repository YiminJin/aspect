"""Run one ordinary balanced startup per invocation for independent peak RSS."""
from pathlib import Path
import resource
import subprocess
import sys

root=Path(sys.argv[1])
case=sys.argv[2]
folder=root/case
binary=root/("bp/final" if case.startswith("baseline") else "combined")/"aspect-release"
pilot=Path(__file__).resolve().parents[1]/"overnight-4b-to-6/5/crop.py"
subprocess.run([sys.executable,pilot,binary,folder],check=True)
peak=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
for name in ["fault-profile-*.txt","bp3-compression.txt","bp3-mesh.txt"]:
    for f in (root/"baseline/free/output").glob(name):
        assert f.read_bytes()==(folder/"output"/f.name).read_bytes()
(folder/"peak-KiB").write_text(str(peak))
print(case,(folder/"fresh.cost").read_text().strip(),peak)
