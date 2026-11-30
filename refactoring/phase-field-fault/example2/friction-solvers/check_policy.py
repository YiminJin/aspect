"""Exercise the growing root's active timestep policy and an external resistance through ASPECT."""
import argparse
import csv
import math
import os
from pathlib import Path
import subprocess

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("aspect", type=lambda p: Path(p).resolve())
parser.add_argument("dashpot_plugin", type=lambda p: Path(p).resolve())
parser.add_argument("destination", type=lambda p: Path(p).resolve())
args = parser.parse_args()
args.destination.mkdir(parents=True, exist_ok=False)
base = Path(__file__).resolve().parents[4]/"benchmarks/growing_fault/onecut.prm"
one_step = """
set Output directory = output
set End time = .005
subsection Postprocess
  set List of postprocessors = growing fault history
end
"""


def run(label, extra, expected=None):
    directory = args.destination / label
    directory.mkdir()
    (directory/"input.prm").write_text(f"include {base}\n"+one_step+extra)
    with (directory/"log").open("w") as log:
        result = subprocess.run([args.aspect, "input.prm"], cwd=directory, stdout=log, stderr=subprocess.STDOUT,
                                env=os.environ | dict(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                                                      DEAL_II_NUM_THREADS="1"))
    frame = directory/"output/sections-0001.csv"
    if expected is not None:
        message = " ".join((directory/"log").read_text().split())
        if result.returncode == 0 or expected not in message or frame.exists():
            raise ValueError(f"Expected rejection for {label}: {expected}; see {directory}/log")
        print(label, "rejected:", expected)
    else:
        result.check_returncode()
        with frame.open() as f:
            strips = list(csv.DictReader(f))
        if len(strips)!=9:
            raise ValueError(f"Expected nine accepted strips in {frame}")
        print(label, "accepted step 1, strip 8 rate (m/s)", strips[8]["V"])
        return strips


def material(settings):
    return f"\nsubsection Material model\n subsection Growing fault\n {settings}\n end\nend\n"


def policy(fraction, mode="uniform", active=True):
    name = "fault RSF" if active else "function"
    return f"""
subsection Time stepping
  set List of model names = {name}
  subsection Fault RSF
    set Maximum slip fraction = {fraction}
    set Slip resolution policy = {mode}
    set Maximum logarithmic state change = 0
    set Proposal safety factor = 0.77
  end
end
"""


# At 5 ms the damping condition alone requires eta >= 1 Pa s/m.
damped = material("set Radiation damping = .75")
refusal = "Strip 0 has no monotonicity certificate"
for label,pol,extra,fail in (
    ("uniform", policy(.1), "", None),
    ("weakening", policy(.1, "weakening dependent"), "", None),
    # The strict certificate is epsilon < 2a/b = 1.5. At input 1.7,
    # weakening gives 1.275, while uniform stays at 1.7. Multiplying the
    # uniform budget by the proposal factor 0.77 would admit it incorrectly.
    ("uncertified-uniform", policy(1.7), "", refusal),
    ("scaled-weakening", policy(1.7, "weakening dependent"), "", None),
    ("neutral", policy(.1, "weakening dependent"), material("set Direct effect = .02"), None),
    ("disabled", policy(0), "", refusal),
    ("inactive", policy(.1, active=False), "", refusal),
    ("strengthening", policy(.1, "weakening dependent"), material("set Direct effect = .025"), refusal),
    ("global-certificate", policy(0), material("set Radiation damping = 1.25"), None)):
    run(label, damped + pol + extra, fail)

# The external law receives the historical virtual call, and publishes its own
# force. Its algorithm has no RSF midpoint age to lag.
external = f"\nset Additional shared libraries = {args.dashpot_plugin}\n" + material("set Resistance law = weighted dashpot")
strips = run("external-default", external)
if "age" in strips[0] or any(not math.isclose(float(s["force"]), 1000*float(s["V"]), rel_tol=1e-12)
                              for s in strips):
    raise ValueError("The external stateless dashpot did not publish its signed resistance")
run("external-lagged", external+"\nsubsection Solver parameters\n set Growing fault friction solver = lagged state\nend\n",
    "lagged state requires the built-in rate and state resistance law")
