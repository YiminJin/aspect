"""Check a coupled Newton action and accepted endpoints on one five-station dipping fault."""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "curved_mature"))
from check_restart import SAVE, accepted_frame, check_clocks, compare, fault, run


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


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("prefix","probe","layered_plugin","retry_plugin","destination"):
        p.add_argument(name,type=lambda v: Path(v).resolve())
    p.add_argument("--mpiexec",default="mpiexec")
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
    newton = fault("set Mature fault solver = coupled Newton")
    base = run("picard",example,plugins,settings=settings+SAVE,**common)
    check_clocks(base,[0,1,2])
    # Check both formulations on the *same* saved 12.5 ms parent, including
    # velocity, pressure, native stress and accepted material/RSF history.
    same_parent = run("newton-from-picard",example,plugins,settings=settings+newton,checkpoint=base,**common)
    check_clocks(same_parent,[2])
    compare_step(base,same_parent,2)

    clean = run("newton",example,plugins,settings=settings+newton,**common)
    two = run("newton-two",example,plugins,settings=settings+newton,ranks=2,**common)
    retry = run("newton-retry",example,[*plugins,args.retry_plugin],settings=settings+newton+"""
subsection Time stepping
  set List of model names = function, reject long first fault step
  subsection Function
    set Function expression = if(time==0,0.025,0.0125)
  end
end
""",**common)
    if (retry.parent/"log").read_text().count("Repeating the current time step")!=1:
        raise ValueError("Expected exactly one completed 25 ms attempt to be rejected.")
    for out in (clean,two,retry):
        check_clocks(out,[0,1,2])
    for step in range(3):
        compare_step(base,clean,step)
        compare_step(clean,two,step,ranks=2)
        compare_step(clean,retry,step,exact=True)

    released = run("bound-release", example, plugins, settings=settings+newton+
                   fault("set Minimum speed = .12\nset Initial slip rate = .12"), **common)
    check_bound_release(released)

    check = """set End time = .0125
subsection Material model
  set Model name = mature Newton probe
end
"""
    for ranks in (1,2):
        out = run("jacobian-"+str(ranks),example,plugins,settings=settings+newton+check,ranks=ranks,**common)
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
    for name, setting in (("interior","set Fault geometry = fixed interior"),
                          ("transport","set Advect physical stress = true")):
        run("unsupported-"+name,example,plugins,settings=settings+newton+fault(setting),**common,
            diagnostic="Coupled Newton requires a boundary-spanning mature fault")
    for folder, method in ((base,"Picard"),(clean,"coupled Newton")):
        if f"Nonlinear method: {method}." not in (folder.parent/"log").read_text():
            raise ValueError(f"{folder}: missing selected solver at startup")


if __name__=="__main__":
    main()
