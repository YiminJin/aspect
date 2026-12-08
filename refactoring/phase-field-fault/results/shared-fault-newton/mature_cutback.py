"""Compare mature Newton recovery from a tensile pulse with a clean split."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(root / "benchmarks/fixed_fault"))
from compare_snapshots import compare_step


def run(exe, plugin, destination):
    env = os.environ | {"ASPECT_SOURCE_DIR": str(root)}
    env.update(dict.fromkeys(("OMP_NUM_THREADS", "DEAL_II_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"), "1"))
    for name, dt in (("cut", ".0125"), ("clean", "if(time==0,.0125,.00625)")):
        case = destination / name
        case.mkdir(parents=True)
        prm = case / "case.prm"
        prm.write_text(f"""include {root}/tests/stationary_fault.prm
set Additional shared libraries = {plugin}
set Output directory = {case}/output
set Nonlinear solver scheme = single Advection, iterated Newton Stokes
set Nonlinear solver failure strategy = cut timestep size
subsection Time stepping
  subsection Function
    set Function expression = {dt}
  end
end
subsection Boundary traction model
  set Prescribed traction boundary indicators = right y:function, top y:function, bottom y:function
  subsection Function
    set Function expression = 0; if(x==1,0.02+t+0.12*(y-0.5),(2*y-1)*(6*max(0,1-abs((t-.01875)/.003125))))
  end
end
""")
        with (case / "log").open("w") as log:
            subprocess.run([exe, prm], cwd=case, env=env, stdout=log, stderr=subprocess.STDOUT,
                           timeout=90, check=True)


def verify(destination, baseline):
    for name in ("cut", "clean"):
        case = destination / name
        log = (case / "log").read_text()
        repeats = log.count("Repeating the current time step")
        postprocessed = log.count("   Postprocessing:")
        if repeats != int(name == "cut") or postprocessed != 4:
            raise ValueError(f"{case} recorded {repeats} repeats and {postprocessed} outputs")
        times = [float(f.read_text().split()[0]) for f in sorted((case / "output").glob("fault-*-0.txt"))]
        if times != [0., .0125, .0125 + .00625, .025]:
            raise ValueError(f"Unexpected accepted clocks {times}")
        print(f"{name} accepted times {times}, repeats {repeats}")
        if baseline:
            for step in range(4):
                defect = compare_step(baseline / name / "output", case / "output", step, rel_tol=0., abs_tol=0.)
                print(f"{name} step {step}, pinned executable maximum difference {defect:.3e}")
    for step in range(4):
        defect = compare_step(destination / "clean/output", destination / "cut/output", step)
        print(f"Cut vs clean at step {step}, max absolute difference across exported fields {defect:.3e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("exe", "plugin", "destination"):
        parser.add_argument(arg, type=lambda value: Path(value).resolve())
    parser.add_argument("--baseline", type=lambda value: Path(value).resolve())
    parser.add_argument("--inspect", action="store_true")
    args = parser.parse_args()
    if not args.inspect:
        run(args.exe, args.plugin, args.destination)
    verify(args.destination, args.baseline)
