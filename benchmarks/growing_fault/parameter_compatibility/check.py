"""Run through installed ASPECT with a separately built resistance-law plugin."""
import argparse
from math import isclose
import os
from pathlib import Path
import re
import subprocess


def material(subsection, entries):
    return f"\nsubsection Material model\n  subsection {subsection}\n{entries}\n  end\nend\n"


def check_material_properties(growing, run):
    """Check the mature equation of state through the ordinary material interface."""
    curved = growing.parent/"fixed_fault/curved_mature/curved_mature.prm"
    thermal = material("Simple model", """set Reference density = 12
set Reference temperature = 300
set Reference specific heat = 127
set Thermal conductivity = 2.7
set Thermal expansion coefficient = .001""")
    name, deck, dt = 'public-trace', curved, .0125
    inputs = (f"include {deck}\nset End time = {dt}\n" + thermal +
              "\nsubsection Postprocess\n set List of postprocessors = fault material properties\nend\n")
    output = run("properties-"+name, inputs, plugin=True)
    log = (output.parent/"log").read_text()
    frames = re.findall(r"^\s*Fault material sample\s+(.*)$", log, flags=re.MULTILINE)
    if len(frames) != 2:
        raise ValueError(f"{name}: expected initialization and one accepted physical step")
    for step, frame in enumerate(frames):
        counter, *values = frame.split()
        if int(counter) != step:
            raise ValueError(f"{name}: unexpected step {counter}")
        # With G=10 Pa and eta=10 Pa s, the implicit midpoint shear
        # coefficient in Stokes is G*h/(1+h*G/eta), h=interval/2.
        h = (.1 if step == 0 else dt)/2
        expected = (12*(1-.001*(320-300)), 127., 2.7, .001, 10*h/(1+h), 2)
        if any(not isclose(float(x), y, rel_tol=1e-12, abs_tol=0.)
               for x, y in zip(values[:6], expected, strict=True)):
            raise ValueError(f"{name}, step {step}: got {values[:6]}, expected {expected}")
        named = {key: float(value) for key, value in (record.split("=") for record in values[6:])}
        stresses = {"fault_tau_xx": .1, "fault_tau_yy": .2, "fault_tau_xy": .3}
        if named.keys() != stresses.keys() or any(not isclose(named[k], v, rel_tol=1e-12)
                                                  for k, v in stresses.items()):
            raise ValueError(f"{name}, step {step}: wrong named material outputs {named}")
    print(name, "exact PhaseFieldFault type; density, Cp, k, alpha, viscosity, density dependence at step 1:",
          frames[-1].split()[1:7])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("aspect", "law_plugin", "curve_plugin", "destination"):
        parser.add_argument(name, type=lambda p: Path(p).resolve())
    args = parser.parse_args()
    args.destination.mkdir(parents=True, exist_ok=False)
    growing = Path(__file__).resolve().parents[1]
    def run(name, source, plugin=False, error=()):
        case = args.destination/name
        case.mkdir()
        extension = f"\nset Additional shared libraries = {args.law_plugin}\n" if plugin else ""
        (case/"input.prm").write_text(source + extension + "\nset Output directory = output\n")
        with (case/"log").open("w") as stream:
            p = subprocess.run([args.aspect, "input.prm"], cwd=case, stdout=stream,
                               stderr=subprocess.STDOUT, timeout=120,
                               env=os.environ | dict(ASPECT_SOURCE_DIR=str(growing.parents[1]),
                                                     OMP_NUM_THREADS="1", DEAL_II_NUM_THREADS="1",
                                                     OPENBLAS_NUM_THREADS="1"))
        if error:
            message = " ".join((case/"log").read_text().split())
            if not p.returncode or any(key not in message for key in error):
                raise ValueError(f"Expected {error}, see {case}/log")
            print(name, "rejected:", *error)
        else:
            p.check_returncode()
        return case/"output"


    check_material_properties(growing, run)
    trace = f"include {growing.parent/'fixed_fault/fixed_fault.prm'}\n"
    registration = "\nsubsection Material model\n set Model name = SDK trace viscosity\nend\n"
    control = run("trace-control", trace+material("Phase field fault","set Viscosity = 20"))
    extension = run("trace-extension", trace+registration, plugin=True)
    if (control/"statistics").read_bytes() != (extension/"statistics").read_bytes():
        raise ValueError("External trace viscosity changed accepted fields or clocks")

    base = (growing/"nodal_friction/base.prm").read_text().replace("loaded nodal cohesive fault","phase field fault").replace("linear dashpot","rate and state")
    for fixed in ("false", "true"):
        run("missing-curve-"+fixed, base+material("Phase field fault","set Fix cohesive phase = "+fixed),
            error=("requires a material that supplies a prescribed cohesive curve",))
    supplied = (growing/"nodal_friction/base.prm").read_text()
    run("unfrozen-curve", supplied+f"\nset Additional shared libraries = {args.curve_plugin}\n"+
        material("Phase field fault","set Fix cohesive phase = false"),
        error=("requires Fix cohesive phase = true",))
    run("retired-parameter",base+material("Phase field fault","set Target strip width = .5"),
        error=("Target strip width",))

    # The external registration has its own parameter reader and supplies the
    # same 30 kPa s/m impedance as the reference law through the curve API.
    import sys
    pilot = growing / "nodal_friction"
    ordinary = args.destination / "dashpot"
    subprocess.run([sys.executable, pilot/"run.py", args.aspect, args.curve_plugin, ordinary,
                    "--mode","finite-slip","--cells","16","--speed","0"],check=True)
    deck = (ordinary/"case.prm").read_text().replace("linear dashpot","weighted dashpot")
    deck = deck.replace(str(args.curve_plugin),f"{args.curve_plugin}, {args.law_plugin}")
    deck += material("Phase field fault","subsection Nested law\nset Weights = 20,40\nend")
    out = run("weighted",deck)
    for name in ("fields-0001-r0.csv","points-0001-r0.csv","balance-0001.csv","nodes-1.csv"):
        if (out/name).read_bytes() != (ordinary/"output"/name).read_bytes():
            raise ValueError(f"External law changed {name}")
    print("External weighted impedance matches all reference fields and work.")

if __name__ == "__main__":
    main()
