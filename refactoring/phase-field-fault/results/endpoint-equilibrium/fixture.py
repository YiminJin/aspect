"""Extend the Stage 9C fixture in scratch. Select control files in each run directory."""
from pathlib import Path
import sys

import numpy as np

from endpoint import Slab, advance, branch, here, loading, ramp

previous = here.parent/"midpoint-history"


def setup(out):
    source = (previous/"frozen.cc").read_text()
    # The native-only control keeps the actual Q2 equilibrium stress at the native sites.
    # Keep the ordinary DG stress fields and the projected injection for the other controls.
    source = source.replace("std::map<CellId,std::vector<GrowingFault::Stress>> stress;", """
          std::vector<double> exact(a.size());
          std::ifstream native("native");
          const bool keep_native = native.good();
          if (keep_native)
            for (auto &value : exact)
              native >> value;
          std::map<CellId,std::vector<GrowingFault::Stress>> stress;""")
    source = source.replace("points[q].stress[0][1]=", "points[q].stress[0][1]=keep_native ? exact[j] : ")
    (out/"frozen.cc").write_text(source)
    script = (previous/"simulator.sh").read_text()
    script = script.replace('mkdir "$target"', '''mkdir "$target"
case "$2" in
  stationary) cp "$w/native.txt" "$target/native"; touch "$target/fixed";;
  projection) touch "$target/fixed";;
esac''')
    script = script.replace('if [[ $2 == signed ]]; then','if [[ -f "$w/age.txt" ]]; then')
    script = script.replace("set End time = .25","set End time = .5")
    (out/"simulator.sh").write_text(script)


def inputs(base, out, profile):
    slab = Slab(base,"base-128","Q2")
    s = slab.s
    history = []
    if profile == "original":
        def collect(i,parent,mid,end,row):
            if row["stage"]!="hold":
                history.append((parent,end))
            elif i==1:
                history.append((parent,end))
        loaded,_ = ramp(slab,.1,record=collect)
        branch(slab,loaded,"wall",1,4,record=collect)
    else:
        for parent,end,row in loading(slab,6):
            history.append((parent,end))
        target = end["wall"]/2
        for _ in range(2):
            before = end
            end,_ = advance(slab,before,target,"wall")
            history.append((before,end))
    parent,end = history.pop()
    absolute = sum(abs(z["a"]-p["a"]) for p,z in history)
    signed = parent["a"]-history[0][0]["a"]
    def extend(data, outer, order=8):
        return np.pad(data,64*order,constant_values=outer)
    np.savetxt(out/"native.txt", extend(parent["t"],parent["T"]))
    if profile == "original":
        # Reuse the exact prior export including the original side traces.
        import subprocess
        subprocess.run([sys.executable,previous/"simulator.py",base,out],check=True)
        return
    np.savetxt(out/"side.txt",np.zeros(513))
    P = np.polynomial.legendre.legvander(slab.xi,2)
    nodes = np.polynomial.legendre.legvander(np.array([-1.,0.,1.]),2)
    coefficients = (parent["t"].reshape(-1,8)@(P*slab.w[:,None]))*np.array([1,3,5])
    stress = (coefficients@nodes.T).ravel()
    with (out/"parent.txt").open("w") as stream:
        for field in (extend(parent["D"][s.ids],0.,3),extend(stress,parent["T"],3),
                      extend(parent["a"],0.),extend(signed,0.),extend(absolute,0.)):
            print(*field,file=stream)


if __name__ == "__main__":
    base,out = map(Path,sys.argv[1:3])
    setup(out)
    for profile in ("original","compatible"):
        folder = out/profile
        folder.mkdir()
        inputs(base,folder,profile)
