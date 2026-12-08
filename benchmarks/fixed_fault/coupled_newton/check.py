"""Check a coupled Newton action and accepted endpoints on one five-station dipping fault."""
import argparse
import csv
import json
import math
from pathlib import Path
import re
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "curved_mature"))
from check_restart import SAVE, accepted_frame, check_clocks, compare, fault, run


PICARD = "single Advection, iterated Stokes"
NEWTON = "single Advection, iterated Newton Stokes"
OLD = "no Advection, iterated Stokes"
FIELD_NAMES = ["temperature", "stress_xx", "stress_yy",
               "stress_xy", "phase_field"]


def scheme(name):
    return f"set Nonlinear solver scheme = {name}\n"


REJECT_FIRST = """subsection Time stepping
  set List of model names = function, reject long first fault step
  subsection Function
    set Function expression = if(time==0,0.025,0.0125)
  end
end
"""


def solver_trace(out, scheme_name, method, expected_steps, field_names=FIELD_NAMES):
    """Check the order and count of actual field and mechanics notifications on each attempt."""
    text = (out.parent / "log").read_text()
    for message in (f"Nonlinear solver scheme: {scheme_name}.",
                    f"Nonlinear method: {method}.", "Physical stress transport: on.",
                    "Mature probe assemblers: bulk, plane strain, projected load; ordinary preconditioner."):
        if message not in text:
            raise ValueError(f"{out}: missing startup message {message}")
    attempts = re.split(r"^\*\*\* Timestep (\d+):[^\n]*\n", text, flags=re.MULTILINE)
    steps = [int(step) for step in attempts[1::2]]
    if steps != expected_steps:
        raise ValueError(f"{out}: solver attempts {steps}, expected {expected_steps}")
    for step, body in zip(steps, attempts[2::2]):
        batches = [int(n) for n in re.findall(r"DG physical stress transport: (\d+) SSPRK3 substeps", body)]
        if (step == 0 and batches) or (step and (len(batches) != 1 or batches[0] < 1)):
            raise ValueError(f"{out}: physical tensor transports in attempt {step}: {batches}")
        # ASPECT emits its FEM solve prompt without a newline before signaling.
        fields = re.findall(r"Mature probe field completion: (.*)$", body, re.MULTILINE)
        if fields != field_names:
            raise ValueError(f"{out}: field completions in attempt {step}: {fields}")
        if step:
            first_stress = next(i for i, field in enumerate(fields)
                                if field in ("stress_xx", "stress_yy", "stress_xy"))
            transport = body.index("DG physical stress transport:")
            if not (body.index("Mature probe field completion: " + fields[first_stress-1]) <
                    transport < body.index("Mature probe field completion: " + fields[first_stress])):
                raise ValueError(f"{out}: tensor transport missed its first component in attempt {step}")
        mechanics = re.findall(r"^Mature probe mechanics completion: (\d+)$", body, re.MULTILINE)
        if len(mechanics) != 1:
            raise ValueError(f"{out}: expected one mechanics completion in attempt {step}, found {mechanics}")
        corrections = re.findall(r"Coupled fault Newton (\d+):", body)
        first_picard = "Relative nonlinear residual (Stokes system) after nonlinear iteration"
        if method == "coupled Newton":
            if not corrections or first_picard in body or corrections != [str(i) for i in range(len(corrections))]:
                raise ValueError(f"{out}: expected one coupled solve in attempt {step}, got {corrections}")
            if int(mechanics[0]) != int(corrections[-1]):
                raise ValueError(f"{out}: completion {mechanics[0]} disagrees with final correction {corrections[-1]}")
            first_mechanics = body.index("Coupled fault Newton 0:")
        else:
            if corrections or first_picard not in body:
                raise ValueError(f"{out}: expected Picard iterations in attempt {step}")
            first_mechanics = body.index(first_picard)
        if fields and body.rindex("Mature probe field completion:") > first_mechanics:
            raise ValueError(f"{out}: a field advanced within the mechanics solve in attempt {step}")
        print(f"{out.parent.name}, attempt {step}: {len(fields)} completed fields, "
              f"{mechanics[0]} {method} iterations")


def heated_temperatures(out):
    """Uniform 1250 W/kg heating and 1250 J/(kg K) specific heat imply T = 293 K + t K/s."""
    path = out / "statistics"
    text = path.read_text()
    columns = []
    for quantity in ("Minimal", "Average", "Maximal"):
        found = re.findall(rf"^# (\d+): {quantity} temperature \(K\)$", text, re.MULTILINE)
        if len(found) != 1:
            raise ValueError(f"Missing {quantity} temperature statistic in {path}")
        columns.append(int(found[0]) - 1)
    table = np.loadtxt(path)
    values = table[:, columns]
    # The statistics output rounds temperatures to 8 digits after the decimal in scientific notation.
    expected = np.tile((293. + table[:, 1])[:, None], (1, 3))
    np.testing.assert_allclose(values, expected, atol=2e-6, rtol=0)
    print(out.parent.name, "accepted min/mean/max T (K):", values.tolist())
    return values


def actions(output, prescribed):
    with (output/"coupled-actions.csv").open() as stream:
        rows = {(r["direction"], float(r["h"])): r for r in csv.DictReader(stream)}
    directions = ("velocity", "pressure", "slip", "mixed", "recovered", "floor")
    if set(rows) != {(direction,h) for direction in directions for h in (1e-3,1e-4)}:
        raise ValueError("Incomplete Jacobian observations")
    for key, row in rows.items():
        direction, h = key
        for block in ("bulk", "continuity", "section"):
            error, scale = map(float, (row[block+"_error"],row[block+"_action"]))
            # Absolute roundoff floor on this O(1 Pa, 1 m) specimen; O(h^2)
            # truncation for both centered and one-sided second differences.
            if not np.isfinite([error,scale]).all() or error > 3e-10 + 12*h*h*scale:
                raise ValueError(f"{output}, {key}, {block}: FD error {error} on action {scale}")
        if float(row["bulk_action"]) < 1.e-6:
            raise ValueError(f"Unresolved momentum action for {direction}")
        if direction=="pressure" and prescribed:
            if float(row["section_action"]) != 0. or float(row["section_error"]) != 0.:
                raise ValueError("Prescribed friction pressure depends on the Stokes pressure")
        elif float(row["section_action"]) < 1.e-6:
            raise ValueError(f"Unresolved section action for {direction}")
        if direction=="velocity" and float(row["continuity_action"]) < 1.e-6:
            raise ValueError("Velocity probe did not exercise the continuity row")
        if h==1e-4:
            print(direction, "momentum, continuity and section errors",
                  *(row[col+"_error"] for col in ("bulk","continuity","section")),
                  "scales", *(row[col+"_action"] for col in ("bulk","continuity","section")))
    return rows


def tractions(folder, step):
    with (folder/f"tractions-{step}.csv").open() as stream:
        rows = sorted(csv.DictReader(stream),key=lambda row:int(row["id"]))
    np.testing.assert_array_equal([int(r["id"]) for r in rows],np.arange(5))
    result = np.array([[float(r[col]) for col in ("raw_Pa","filtered_Pa","shear_Pa")] for r in rows])
    if not np.isfinite(result).all() or (step > 0 and max(abs(result[:,1]-result[:,0])) < 1e-6):
        raise ValueError(f"Invalid or inactive accepted traction filter in {folder}")
    return result


def compare_step(left, right, step, ranks=1, ref_ranks=1, exact=False):
    compare(left, right, step, ranks, ref_ranks, exact)
    a, b = tractions(left,step), tractions(right,step)
    atol,rtol = (0.,0.) if exact else (1e-10,1e-8)
    np.testing.assert_allclose(b,a,atol=atol,rtol=rtol)
    print("Max |Δtraction| (Pa):",np.max(abs(b-a)))


def check_bound_release(folder):
    """Follow the same ID from its locked parent to a resolved positive excess."""
    check_clocks(folder, [0, 1, 2])
    for step, free in enumerate((set(), {3, 4}, {2, 3, 4})):
        labels, _ = accepted_frame(folder, step, 1)
        rates = {i: float(row["V_m_s"]) for i, row in labels.items()}
        if set(rates) != set(range(5)) or not np.isfinite(list(rates.values())).all():
            raise ValueError("Incomplete active-set trajectory")
        for i, speed in rates.items():
            if i in free:
                if speed <= .12 + 1e-5:
                    raise ValueError(f"Step {step}: vertex {i} failed to release from the 0.12 m/s floor")
            elif speed != .12:
                raise ValueError(f"Step {step}: locked vertex {i} has speed {speed} m/s")
        print(f"Bound release at {step*.0125:g} s, speeds in material order (m/s):",
              *[rates[i] for i in sorted(rates)])


def uniform_rate(parent_xy, interval):
    """Integrate shear across the unit-width band and solve the homogeneous RSF row."""
    beta = 1. / (1. + .5*interval)
    # Accepted age is 10 s both initially and at the first physical trial.
    scale = .002 * math.exp(-(.6 + .015 * math.log(10. * .001 / .008)) / .025)
    lo, hi = 0., 1.
    for _ in range(70):
        speed = .5 * (lo + hi)
        resistance = 5. * .025 * math.asinh(speed / scale) + speed
        shear = 3.85 - beta * parent_xy - 10. * (1. - beta) * speed
        if shear > resistance:
            lo = speed
        else:
            hi = speed
    return .5 * (lo + hi)


def check_translated_shear(out, ranks=1, steps=(0, 1)):
    """Check both vertices and every accepted Q3 stress against the transported affine tensor."""
    initial_speed = uniform_rate(.25, .1)  # Positive Maxwell interval, zero physical duration.
    dt = .0125
    twice_spin = dt * initial_speed  # Rigid translation leaves just the negative slip-spin contribution.
    def first_speed(drift):
        xy_mean = .25 - .4 * drift
        return uniform_rate(.3 * math.sin(twice_spin) + xy_mean * math.cos(twice_spin), dt)
    final_speed, stale_speed = first_speed(8. * dt), first_speed(0.)
    if abs(final_speed - stale_speed) < .01:
        raise ValueError("Insufficient rate difference between translation and a stationary tensor")
    for step in steps:
        speed = (initial_speed, final_speed)[step]
        labels, bulk = accepted_frame(out, step, ranks)
        if set(labels) != {0, 1} or len(bulk) != 18:
            raise ValueError(f"{out}: incomplete affine-stress geometry")
        elapsed = step * dt
        beta = (1. - .5*elapsed) / (1. + .5*elapsed)
        sine, cosine = math.sin(step * twice_spin), math.cos(step * twice_spin)
        error = 0.
        for row in bulk.values():
            # Translation maps the receiving position to the accepted foot.
            foot = float(row["x"]) - 8. * elapsed
            mean, xy = .1 + .3 * foot, .05 + .4 * foot
            half_difference = .3 * cosine - xy * sine
            exact = [beta * (mean + half_difference), beta * (mean - half_difference),
                     beta * (.3 * sine + xy * cosine) + 10. * (1. - beta) * speed]
            stress = [float(row[k]) for k in ("tauxx", "tauyy", "tauxy")]
            np.testing.assert_allclose(stress, exact, rtol=0, atol=2e-10)
            np.testing.assert_allclose([float(row["vx"]), float(row["vy"])], [8., 0.], rtol=0, atol=2e-10)
            error = max(error, np.max(np.abs(np.array(stress) - exact)))
        age = 10. * math.exp(-speed * elapsed / .008) - .008 / speed * math.expm1(-speed * elapsed / .008)
        for row in labels.values():
            np.testing.assert_allclose([float(row[c]) for c in ("V_m_s", "slip", "Theta_s")],
                                       [speed, speed * elapsed, age], rtol=0, atol=2e-10)
        with (out / f"tractions-{step}.csv").open() as table:
            tractions = {int(r["id"]): r for r in csv.DictReader(table)}
        if tractions.keys() != labels.keys():
            raise ValueError("Missing accepted traction at a material vertex")
        # Both vertices see the same cross-sectional shear. Use the RSF side
        # of the physical row, independently of the returned stress samples.
        scale = .002 * math.exp(-(.6 + .015 * math.log(10. * .001 / .008)) / .025)
        strength = 5. * .025 * math.asinh(speed / scale) + speed
        for row in tractions.values():
            np.testing.assert_allclose([float(row[c]) for c in ("raw_Pa", "filtered_Pa", "shear_Pa")],
                                       [5., 5., strength], rtol=0, atol=2e-10)
        print(f"{out.parent.name}, step {step}: speed {speed:.15g} m/s, max stress error {error:.3g} Pa")
    print(f"Transported rate {final_speed:.15g}; stale rate {stale_speed:.15g} m/s")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("prefix","probe","layered_plugin","retry_plugin","destination"):
        p.add_argument(name,type=lambda v: Path(v).resolve())
    p.add_argument("--mpiexec",default="mpiexec")
    p.add_argument("--previous-checkpoint", type=lambda v: Path(v).resolve(),
                   help="Previous transport-on Picard output of this dipping case, using fault_stress_* names")
    args = p.parse_args()
    args.destination.mkdir(parents=True,exist_ok=False)
    example = args.prefix / "benchmarks/fixed_fault/curved_mature/curved_mature.prm"
    plugins = [args.probe, args.layered_plugin]
    common = dict(prefix=args.prefix,root=args.destination,mpiexec=args.mpiexec)
    settings = """subsection Mesh refinement
  set Initial global refinement = 2
end
subsection Postprocess
  set List of postprocessors = moving fault samples, mature fault statistics, accepted section tractions
end
""" + fault("""set Normal traction filter length = .2
set Record section tractions = true
set Initial slip rate = .02
set Minimum speed = .005""")
    newton = scheme(NEWTON)
    base = run("picard",example,plugins,settings=settings+scheme(PICARD)+SAVE,**common)
    check_clocks(base,[0,1,2])
    # Check both formulations on the *same* saved 12.5 ms parent, including
    # velocity, pressure, native stress and accepted material/RSF history.
    same_parent = run("newton-from-picard",example,plugins,settings=settings+newton,checkpoint=base,**common)
    check_clocks(same_parent,[2])
    compare_step(base,same_parent,2)
    if args.previous_checkpoint:
        # A same-build checkpoint cannot exercise the archived field names.
        previous = args.previous_checkpoint
        fields = json.loads((previous / "parameters.json").read_text())["Compositional fields"]
        expected_names = ["fault_stress_xx", "fault_stress_yy", "fault_stress_xy", "phase_field"]
        if [s.strip() for s in fields["Names of fields"]["value"].split(",")] != expected_names:
            raise ValueError("The previous checkpoint writer must use the archived tensor names")
        methods = [s.strip() for s in fields["Compositional field methods"]["value"].split(",")]
        if methods != ["mature fault stress"] * 3 + ["static"]:
            raise ValueError("The previous checkpoint writer must use field-stage tensor transport")
        continued = run("previous-picard-checkpoint", example, plugins, settings=settings+scheme(PICARD),
                        checkpoint=previous, **common)
        check_clocks(continued, [2])
        compare_step(previous, continued, 2)
        compare_step(base, continued, 2)
        # The alias permits only a rename in-place. Swapping xx and yy would
        # reinterpret stored coefficients that have the same polynomial basis.
        swapped = "subsection Compositional fields\n  set Names of fields = stress_yy, stress_xx, stress_xy, phase_field\nend\n"
        run("previous-checkpoint-swapped", example, plugins, settings=settings+scheme(PICARD)+swapped,
            checkpoint=previous, diagnostic="The names of compositional fields that were stored", **common)

    clean = run("newton",example,plugins,settings=settings+newton,**common)
    two = run("newton-two",example,plugins,settings=settings+newton,ranks=2,**common)
    retry = run("newton-retry",example,[*plugins,args.retry_plugin],settings=settings+newton+REJECT_FIRST,**common)
    if (retry.parent/"log").read_text().count("Repeating the current time step")!=1:
        raise ValueError("Expected exactly one completed 25 ms attempt to be rejected.")
    for out in (clean,two,retry):
        check_clocks(out,[0,1,2])
    for step in range(3):
        compare_step(base,clean,step)
        compare_step(clean,two,step,ranks=2)
        compare_step(clean,retry,step,exact=True)

    shear = args.prefix / "benchmarks/fixed_fault/coupled_newton/translated_shear.prm"
    permuted = """subsection Compositional fields
  set Names of fields = phase_field, stress_xy, stress_xx, stress_yy
  set Types of fields = generic, stress, stress, stress
  set Compositional field methods = static, explicit DG SSPRK3, explicit DG SSPRK3, explicit DG SSPRK3
end
subsection Initial composition model
  subsection Function
    set Function expression = .35; .05+.4*x; .4+.3*x; -.2+.3*x
  end
end
subsection Boundary composition model
  subsection Function
    set Function expression = .35; .05+.4*(x-8*t); .4+.3*(x-8*t); -.2+.3*(x-8*t)
  end
end
"""
    for name, selection, ranks in (("shear-picard", scheme(PICARD)+SAVE, 1),
                                   ("shear-newton", newton, 1),
                                   ("shear-permuted", newton+permuted, 2)):
        out = run(name, shear, plugins, settings=selection, ranks=ranks, **common)
        check_clocks(out, [0, 1])
        check_translated_shear(out, ranks)
        field_order = (["temperature", "phase_field", "stress_xy", "stress_xx", "stress_yy"]
                       if name == "shear-permuted" else FIELD_NAMES)
        solver_trace(out, PICARD if name == "shear-picard" else NEWTON,
                     "Picard" if name == "shear-picard" else "coupled Newton", [0, 1], field_order)
    # Use the exact same nonuniform accepted tensor, velocity, rate and age
    # for the 0.1 m transport, including the initial contact solve.
    shear_parent = args.destination / "shear-picard/output"
    resumed = run("shear-from-picard", shear, plugins, settings=newton,
                  checkpoint=shear_parent, checkpoint_generation=1, **common)
    check_clocks(resumed, [1])
    check_translated_shear(resumed, steps=(1,))
    compare(shear_parent, resumed, 1, exact=False)

    solver_trace(base, PICARD, "Picard", [0, 1, 2])
    for out, trace in ((clean, [0, 1, 2]), (two, [0, 1, 2]),
                       (same_parent, [2]), (retry, [0, 1, 1, 2])):
        solver_trace(out, NEWTON, "coupled Newton", trace)

    for method in ("Picard", "coupled Newton"):
        legacy = "" if method == "Picard" else fault("set Mature fault solver = coupled Newton")
        run("legacy-"+method.replace(" ", "-"), example, plugins,
            settings=settings+scheme(OLD)+legacy, diagnostic="Mature stress transport requires a field stage", **common)

    # These fields have the same mechanical parameters and static compositions.
    # Numerical temperature evolution gives an independent check on the field schedule.
    heat = """subsection Temperature field
  set Temperature method = field
end
subsection Material model
  subsection Simple model
    set Reference specific heat = 1250
  end
end
subsection Heating model
  set List of model names = constant heating
  subsection Constant heating
    set Radiogenic heating rate = 1250
  end
end
subsection Postprocess
  set List of postprocessors = moving fault samples, mature fault statistics, accepted section tractions, temperature statistics
end
"""
    heated = run("heated", example, plugins, settings=settings+newton+heat, **common)
    heated_retry = run("heated-retry", example, [*plugins, args.retry_plugin],
                       settings=settings+newton+heat+REJECT_FIRST, **common)
    for out, trace in ((heated, [0, 1, 2]), (heated_retry, [0, 1, 1, 2])):
        check_clocks(out, [0, 1, 2])
        solver_trace(out, NEWTON, "coupled Newton", trace)
    np.testing.assert_array_equal(heated_temperatures(heated), heated_temperatures(heated_retry))
    for step in range(3):
        compare_step(heated, heated_retry, step, exact=True)

    released = run("bound-release", example, plugins, settings=settings+newton+
                   fault("set Minimum speed = .12\nset Initial slip rate = .12"), **common)
    check_bound_release(released)

    check = """set End time = .025
subsection Material model
  set Model name = mature Newton probe
end
"""
    for ranks in (1,2):
        out = run("jacobian-"+str(ranks),example,plugins,settings=settings+newton+check,ranks=ranks,**common)
        _, incoming = accepted_frame(out, 1, ranks)
        shear = np.array([float(point["tauxy"]) for point in incoming.values()])
        if not np.isfinite(shear).all() or np.ptp(shear) <= 1e-5:
            raise ValueError("Expected nonuniform accepted stress before the step-two tangent check")
        print("Tangent check incoming accepted shear range (Pa):", np.min(shear), np.max(shear))
        probed = actions(out,prescribed=False)
        if ranks==1:
            serial=probed
        else:
            for key in serial:
                for col in ("bulk_action","continuity_action","section_action"):
                    np.testing.assert_allclose(float(probed[key][col]),float(serial[key][col]),rtol=1e-9,atol=1e-11)
    prescribed = fault("""set Normal traction filter length = 0
set Background compression =
set Friction normal stress = adiabatic pressure""") + """
subsection Adiabatic conditions model
  set Model name = function
  subsection Function
    set Function expression = 293;5;1000
  end
end
"""
    out = run("prescribed-pressure",example,plugins,settings=settings+newton+check+prescribed,**common)
    actions(out,prescribed=True)
    for name, setting, reason in (
            ("interior", "set Fault geometry = fixed interior",
             "Coupled Newton requires a boundary-spanning mature fault"),
            ("transport", "set Advect physical stress = false",
             "Advect physical stress = false")):
        run("unsupported-"+name,example,plugins,settings=settings+newton+fault(setting),**common,
            diagnostic=reason)
    for global_scheme, old_choice in ((NEWTON, "Picard"), (PICARD, "coupled Newton")):
        run("conflict-"+old_choice.replace(" ", "-"), example, plugins,
            settings=settings+scheme(global_scheme)+fault("set Mature fault solver = "+old_choice),
            diagnostic=f"Conflicting Nonlinear solver scheme = {global_scheme} and "
                       f"Material model / Phase field fault / Mature fault solver = {old_choice}.", **common)

    for name, entries, selection, reason in (
            ("static-yy", "set Compositional field methods = explicit DG SSPRK3, static, explicit DG SSPRK3, static", NEWTON,
             "All three fault stress components must select explicit DG SSPRK3"),
            ("scalar-newton", "set Compositional field methods = explicit DG SSPRK3", NEWTON,
             "SSPRK3 scalar fields require single Advection with prescribed, single or iterated Stokes"),
            ("missing-yy", "set Names of fields = stress_xx, fault_stress_yy, stress_xy, phase_field", PICARD,
             "Missing component: stress_yy"),
            ("duplicate-xx", "set Names of fields = stress_xx, stress_xx, stress_xy, phase_field", PICARD,
             "Names of compositional fields have to be unique"),
            ("wrong-xy-role", "set Types of fields = stress, stress, generic, generic\n"
             "set Compositional field methods = explicit DG SSPRK3, explicit DG SSPRK3, static, static", PICARD,
             "stress_xy must have compositional type stress")):
        run(name, example, plugins, settings=settings+scheme(selection)+"subsection Compositional fields\n"
            +entries+"\nend\n", diagnostic=reason, **common)
    run("unowned-tensor", example, plugins, settings=settings+scheme(PICARD)+
        "subsection Material model\n  set Model name = simple\nend\n",
        diagnostic="requires a component owned by the phase field fault material", **common)


if __name__=="__main__":
    main()
