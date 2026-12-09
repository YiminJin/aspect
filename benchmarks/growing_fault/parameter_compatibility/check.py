"""Run through installed ASPECT with a separately built resistance-law plugin."""
import argparse
import csv
import json
from math import isclose
import os
from pathlib import Path
import re
import subprocess


def material(subsection, entries):
    return f"\nsubsection Material model\n  subsection {subsection}\n{entries}\n  end\nend\n"


def check_material_properties(growing, run):
    """Use different EOS properties from native strip mechanics, even at zero gravity."""
    curved = growing.parent/"fixed_fault/curved_mature/curved_mature.prm"
    thermal = material("Simple model", """set Reference density = 12
set Reference temperature = 300
set Reference specific heat = 127
set Thermal conductivity = 2.7
set Thermal expansion coefficient = .001""")
    for name, deck, trace in (("public-trace", curved, True),
                              ("public-seed", growing/"growing_seed.prm", False),
                              ("historical-strips", growing/"onecut.prm", False)):
        dt = .0125 if trace else .005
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
            expected = ((12*(1-.001*(320-300)), 127., 2.7, .001, 10*h/(1+h), 2)
                        if trace else (1., 1., 0., 0., 1e8, 1))
            if any(not isclose(float(x), y, rel_tol=1e-12, abs_tol=0.)
                   for x, y in zip(values[:6], expected, strict=True)):
                raise ValueError(f"{name}, step {step}: got {values[:6]}, expected {expected}")
            named = {key: float(value) for key, value in (record.split("=") for record in values[6:])}
            stresses = {"fault_tau_xx": .1, "fault_tau_yy": .2, "fault_tau_xy": .3} if trace else {}
            if named.keys() != stresses.keys() or any(not isclose(named[k], v, rel_tol=1e-12)
                                                      for k, v in stresses.items()):
                raise ValueError(f"{name}, step {step}: wrong named material outputs {named}")
        print(name, "exact PhaseFieldFault type; density, Cp, k, alpha, viscosity, density dependence at step 1:",
              frames[-1].split()[1:7])


def check_formulation_admission(growing, run):
    seed = f'include {growing/"growing_seed.prm"}\n'
    trace = f'include {growing.parent/"fixed_fault/fixed_fault.prm"}\n'
    midpoint = "midpoint fault phase"
    two_fields = """\nsubsection Compositional fields
set Number of fields = 5
set Names of fields = stress_xx, stress_yy, stress_xy, phase_field, companion
set Types of fields = stress, stress, stress, phase field, phase field
set Compositional field methods = explicit DG SSPRK3, explicit DG SSPRK3, explicit DG SSPRK3, {methods}
end\n"""
    phase_only = """
subsection Compositional fields
  set Number of fields = 1
  set Names of fields = phase_field
  set Types of fields = phase field
  set Compositional field methods = midpoint fault phase
end
subsection Initial composition model
  subsection Function
    set Function expression = 0.2
  end
end
"""
    run("native-only-seed", seed+phase_only,
        error=("stress_xx, stress_yy and stress_xy", "explicit DG SSPRK3"))
    registration = "\nsubsection Material model\n set Model name = SDK trace viscosity\nend\n"
    output = run("sdk-trace-with-midpoint", seed+registration, plugin=True,
                 error=("SDK trace viscosity selector requires mature trace mechanics",))
    if list(output.glob("sections-*.csv")):
        raise ValueError("The trace-only extension published a strip frame")

    # At fixed geometry and loading the trace override must still change the
    # accepted section response just as a 20 Pa s ordinary trace would.
    trace_control = run("trace-viscosity-control", trace+material("Phase field fault", "set Viscosity = 20"))
    trace_extension = run("sdk-trace-viscosity", trace+registration, plugin=True)
    labels = sorted(trace_control.glob("fault-labels-*.txt"))
    if len(labels) != 3 or any((trace_extension/f.name).read_bytes() != f.read_bytes() for f in labels):
        raise ValueError("The trace viscosity override changed the 20 Pa s control")
    print("20 Pa s SDK trace override matched the ordinary trace at all three clocks")

    run("wrong-material", seed+"subsection Material model\nset Model name = simple\nend\n",
        error=("Midpoint fault phase requires a material providing the cohesive Maxwell midpoint response",))
    run("wrong-phase", seed+two_fields.format(methods=f"static, {midpoint}"),
        error=("Growing fault requires a top-level midpoint material and a midpoint fault phase",))
    run("second-midpoint", seed+two_fields.format(methods=f"{midpoint}, {midpoint}"),
        error=("Growing fault requires a single midpoint fault phase",))
    run("wrong-scheme", seed+"set Nonlinear solver scheme = single Advection, iterated Stokes\n",
        error=("Growing fault requires a single midpoint fault phase",))
    run("three-dimensional", seed+"set Dimension = 3\n",
        error=("Midpoint fault phase requires a 2-D DGQ2 phase field",))
    run("historical-without-midpoint", seed+"subsection Material model\nset Model name = growing fault\nend\n"
        "subsection Compositional fields\nset Compositional field methods = static\nend\n",
        error=("Growing fault requires a top-level midpoint material and a midpoint fault phase",))
    run("trace-wrapper", trace+"""subsection Material model
set Model name = depth dependent
subsection Depth dependent model
  set Base model = phase field fault
  set Reference viscosity = 10
  set Depth dependence method = Function
  subsection Viscosity depth function
    set Function expression = 20
  end
end
end
""", error=("Phase field fault must be the top-level material model",))


def check_canonical_settings(growing, run):
    """Both input locations describe the same physics. The active phase method admits a setting."""
    public, legacy = "Phase field fault", "Growing fault"
    seed = f'include {growing/"growing_seed.prm"}\n'
    trace = f'include {growing.parent/"fixed_fault/fixed_fault.prm"}\n'
    for key, value in (("Forward seed tip", "0,0"), ("Seed tangent angle", "0"),
                       ("Section quadrature order", "6"), ("Target strip width", "0"),
                       ("Cohesion", "1000"),
                       ("Prescribed fault compression", "200")):
        run("trace-with-"+key.lower().replace(" ", "-"), trace+material(public, f"set {key} = {value}"),
            error=(f"Material model / {public} / {key} requires growing strip mechanics",))
    for key, value in (("Normal integral subdivisions", "0"), ("Normal traction filter length", "0"),
                       ("Report section convergence", "false"), ("Record section tractions", "false"),
                       ("Complete prescribed contact profiles", "false"), ("Background compression", "1")):
        run("seed-with-"+key.lower().replace(" ", "-"), seed+material(public, f"set {key} = {value}"),
            error=(f"Material model / {public} / {key} requires mature trace mechanics",))

    for spelling in (public, legacy):
        run("retired-prestress-"+spelling.replace(" ", "-"),
            seed+material(spelling, "set Initial deviatoric stress = 7,-2,3"),
            error=("Initial deviatoric stress", "Initial composition model"))
    for route, deck in (("mature", trace), ("growing", seed)):
        run("retired-exterior-"+route,
            deck+material(public, "subsection Exterior parent stress\n set Function expression = 0;0;42*t\nend"),
            error=("Exterior parent stress has moved", "Boundary composition model", "configured time units"))
    # Keep the prescribed seed when setting the three signed stress components.
    baseline = run("unloaded-seed", seed)
    parameters = json.loads((baseline/"parameters.json").read_text())
    names = [v.strip() for v in parameters["Compositional fields"]["Names of fields"]["value"].split(",")]
    initial = parameters["Initial composition model"]["Function"]["Function expression"]["value"].split(";")
    components = dict(zip(names, initial, strict=True))
    components.update(stress_xx="7", stress_yy="-2", stress_xy="3")
    expression = ";".join(components[name] for name in names)
    stress = f"subsection Initial composition model\n subsection Function\n set Function expression = {expression}\n end\nend\n"
    ordinary = run("prestressed-seed", seed+stress)
    with (ordinary/"points-0000-r0.csv").open() as stream:
        points = list(csv.DictReader(stream))
    columns = ("tauxx", "tauyy", "tauzz", "tauxy", "Axx", "Ayy", "Azz", "Axy",
               "signed_shear", "absolute_shear")
    if not points or any(tuple(float(row[col]) for col in columns) != (7, -2, -5, 3, 0, 0, 0, 0, 0, 0)
                         for row in points):
        raise ValueError("The initial native tensor or zero cohesive/slip history changed")
    # The coordinates and angle duplicate the public input in a different numeric spelling.
    duplicate = material(legacy, """set Seed tangent angle = 30.0
set Forward seed tip = 1.4330127018922194,7.5e-1
set Cohesion = 1e3""")
    same = run("equivalent-seed", seed+stress+duplicate)
    for filename in ("points-0000-r0.csv", "points-0001-r0.csv", "sections-0001.csv", "balance-0001.csv"):
        if (ordinary/filename).read_bytes() != (same/filename).read_bytes():
            raise ValueError(f"Equivalent strip settings changed {filename}")
    for key, other in (("Forward seed tip", "1,0.75"), ("Cohesion", "1001")):
        run("alias-conflict-"+key.lower().replace(" ", "-"),
            seed+stress+material(legacy, f"set {key} = {other}"),
            error=(f"Material model / {public} / {key}", f"Material model / {legacy} / {key}"))
    selector = "Friction normal stress"
    run("normal-stress-source-conflict", seed+f"subsection Material model\n set {selector} = model default\nend\n",
        error=(f"Material model / {public} / {selector}", f"Material model / {selector}"))
    for name, deck, source, filename in (
        ("seed", seed, "prescribed constant", "sections-0001.csv"),
        ("trace", trace, "resolved normal traction", "fault-labels-00002.txt"),
    ):
        single = deck+material(public, f"set {selector} = {source}")
        a = run(name+"-single-source", single)
        b = run(name+"-same-source", single+f"subsection Material model\n set {selector} = model default\nend\n")
        if (a/filename).read_bytes() != (b/filename).read_bytes():
            raise ValueError(f"{name}: spelling the default friction pressure changed accepted history")
    print("Equivalent typed strip inputs reproduced the accepted prestressed trajectory.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("aspect", "law_plugin", "destination"):
        parser.add_argument(name, type=lambda p: Path(p).resolve())
    args = parser.parse_args()
    args.destination.mkdir(parents=True, exist_ok=False)
    growing = Path(__file__).resolve().parents[1]
    public, old = "Phase field fault", "Growing fault"
    base, count = re.subn(r"(?m)^\s*set Viscosity\s*=.*$", "", (growing/"onecut.prm").read_text())
    if count != 1:
        raise ValueError("Expected one historical growing viscosity")
    pressure = (growing/"adiabatic_pressure.prm").read_text()
    base = base + "\n" + pressure.replace("include onecut.prm", "")
    public_name = "\nsubsection Material model\n set Model name = phase field fault\nend\n"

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

    check_canonical_settings(growing, run)
    check_material_properties(growing, run)
    check_formulation_admission(growing, run)

    def check_stress(name, settings, eta, reference, modulus=1e6, plugin=False):
        output = run(name, base+settings, plugin=plugin)
        with (output/"points-0001-r0.csv").open() as stream:
            stress, = [float(r["tauxy"]) for r in csv.DictReader(stream) if (r["cell"], r["q"]) == ("0_0:", "0")]
        with (output/"balance-0001.csv").open() as stream:
            clock = float(next(csv.DictReader(stream))["time"])
        reported = re.findall(r"Fault Maxwell material \(growing strips\): shear modulus = (\S+) Pa, viscosity = (\S+) Pa s",
                              (output.parent/"log").read_text())
        if len(reported) != 1 or tuple(map(float, reported[0])) != (modulus, eta):
            raise ValueError(f"{name}: incorrect startup report {reported}")
        if abs(clock-.005) > 1e-15 or not isclose(stress, reference, abs_tol=1e-6, rel_tol=1e-7):
            raise ValueError(f"{name}: shear stress {stress} Pa at {clock} s")
        print(f"{name}: G={modulus:g} Pa, eta={eta:g} Pa s, 5 ms tau_xy={stress:.15g} Pa")
        return (output/"points-0001-r0.csv").read_bytes()

    # Before the common material name, the growing parser ignored Simple viscosity.
    irrelevant = material("Simple model", "set Viscosity = 1e6")
    for eta, reference, explicit in ((1e8, 75.978862635792, ""),
                                     (1e6, 75.791283897615, material(old, "set Viscosity = 1e6"))):
        unchanged = check_stress(f"growth-{eta:g}", explicit, eta, reference)
        other = irrelevant if not explicit else material("Simple model", "set Viscosity = 5e24")
        if check_stress(f"growth-{eta:g}-simple", explicit+other, eta, reference) != unchanged:
            raise ValueError("Simple viscosity changed the historical growth solution")
    # Drop the remaining shared entries so the reported pair tests actual
    # route defaults. The legacy geometry and boundary loading stay the same.
    for key in ("Shear modulus", "Initial age", "Reference friction coefficient", "Direct effect",
                "Evolution effect", "Reference speed", "Slip distance", "Radiation damping"):
        base, count = re.subn(r"(?m)^[ \t]*set[ \t]+" + re.escape(key) + r"[ \t]*=.*$", "", base)
        if count != 1:
            raise ValueError(f"Expected one historical {key}")
    check_stress("public-omitted", public_name, 1e8, 75.978862635792)
    simple_reference = check_stress("public-simple", public_name+irrelevant, 1e6, 75.791283897615)
    sdk_name = "\nsubsection Material model\n set Model name = SDK strip material\nend\n"
    if check_stress("sdk-strip-simple", sdk_name+irrelevant, 1e6, 75.791283897615,
                    plugin=True) != simple_reference:
        raise ValueError("Explicitly admitted strip extension lost the Simple viscosity alias")

    check_stress("public-modulus", public_name+material(public, "set Shear modulus = 2e6"),
                 1e8, 151.954052677598, modulus=2e6)

    # Loading the law alone exercises a declaration that sizes its list from Dimension.
    affine = (growing.parent/"phase_field_surface_energy/affine.prm").read_text()
    output = run("fault-free-affine", affine, plugin=True)
    statistics = (output/"statistics").read_text().splitlines()
    row = next(line for line in statistics if line.strip() and not line.startswith("#")).split()
    col = next(int(m[1])-1 for line in statistics
               if (m := re.match(r"# (\d+): Crack surface energy total \(J/m\)", line)))
    if not isclose(float(row[col]), 3. + 15./128., rel_tol=1e-12):
        raise ValueError(f"Fault-free affine AT1 energy is {row[col]} J/m")
    print("Fault-free affine AT1 with dimension-dependent law declaration:", row[col], "J/m")

    base += public_name + material(public, "set Resistance law = weighted dashpot")
    key = "Dashpot impedance (Pa.s/m)"
    def weights(values):
        return f"subsection Nested law\n set Weights = {values}\nend"

    def law_case(name, settings, impedance):
        output = run(name, base+settings, plugin=True)
        with (output/"sections-0001.csv").open() as stream:
            table = list(csv.DictReader(stream))
        if len(table) != 9 or "age" in table[0]:
            raise ValueError("Expected nine stateless strips")
        for r in table:
            v = float(r["V"])
            if v == 0. or not isclose(float(r["force"])/v, impedance, rel_tol=1e-12):
                raise ValueError(f"Expected {impedance} Pa s/m, strip {r}")
        sample = next(r for r in table if int(r["section"]) == 8)
        print(f"{name}: strip 8 V={sample['V']} m/s, f={sample['force']} Pa, f/V={impedance:g} Pa s/m")
        return (output/"sections-0001.csv").read_bytes()

    a = law_case("literal-public", material(public, f"set {key} = 750"), 750)
    if law_case("literal-legacy", material(old, f"set {key} = 750"), 750) != a:
        raise ValueError("The spelling changed the accepted strip response")
    weighted = material(public, weights("1, 2"))
    a = law_case("typed-single", weighted, 1500)
    if law_case("typed-equal", weighted+material(old, weights("1.0, 2.0")), 1500) != a:
        raise ValueError("Equal numeric weights changed the accepted strip response")
    run("typed-conflict", base+weighted+material(old, weights("2, 2")), plugin=True,
        error=("Phase field fault / Nested law / Weights", "Growing fault / Nested law / Weights"))
    # The SDK declares this nested coefficient only for strips. Its impedance
    # default is also different on the two routes. Measure the product in Pa s/m.
    factor = "subsection Nested law\n set Strip factor = 2.5\nend"
    a = law_case("strip-only-public", material(public, factor), 2500)
    if law_case("strip-only-legacy", material(old, factor), 2500) != a:
        raise ValueError("The strip-only SDK coefficient changed across spellings")
    trace = growing.parent/"fixed_fault/fixed_fault.prm"
    run("strip-only-sdk-on-trace", f"include {trace}\n"+material(public, factor), plugin=True,
        error=("Material model / Phase field fault / Nested law / Strip factor", "requires growing strip mechanics"))
    run("trace-only-sdk-on-strips", base+material(public, "subsection Nested law\nset Trace factor = 1\nend"),
        plugin=True, error=("Material model / Phase field fault / Nested law / Trace factor requires mature trace mechanics",))
    run("trace-range-on-strips", base+material(public, f"set {key} = 2000"), plugin=True,
        error=(f"Material model / {public} / {key} does not match the growing strip pattern",))
    run("strip-range-on-trace", f"include {trace}\n"+material(public, f"set {key} = 750"), plugin=True,
        error=(f"Material model / {public} / {key} does not match the mature trace pattern",))


if __name__ == "__main__":
    main()
