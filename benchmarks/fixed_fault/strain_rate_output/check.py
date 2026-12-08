"""Verify physical strain-rate arrays, surface residual statistics, and passive output."""
import argparse
from pathlib import Path
import os
import re
import subprocess

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DIAGNOSTICS = ("strain rate, strain rate tensor, surface strain rate tensor, "
               "boundary strain rate residual, volumetric strain rate")


def execute(exe, work, text):
    (work/"case.prm").write_text(text)
    env = os.environ | {"ASPECT_SOURCE_DIR": str(ROOT)}
    env.update(dict.fromkeys(("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","DEAL_II_NUM_THREADS","MKL_NUM_THREADS"),"1"))
    with (work/"log").open("w") as log:
        result = subprocess.run([exe, "case.prm"], cwd=work, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=120)
    if result.returncode:
        raise RuntimeError(f"{work.name} returned {result.returncode}, see {work}/log")


def run(exe, plugin, parent, case, diagnostics):
    work = parent / (case if diagnostics else case + "-mechanics")
    work.mkdir()
    if case in ("ordinary","analytic"):
        text = (ROOT / "tests/visualization_strain_rate_tensor_pointwise.prm").read_text()
        text += f"""
subsection Mesh refinement
  set Initial global refinement = 1
end
subsection Postprocess
  subsection Boundary strain rate residual statistics
    set Data directory = {HERE}/
    set Data file name = zero_strain.txt
  end
end
"""
        if case == "analytic":
            text += f"\nset Additional shared libraries = {plugin}\n"
            text += """
subsection Boundary velocity model
  set Prescribed velocity boundary indicators = left:analytic strain rate loading, right:analytic strain rate loading, top:analytic strain rate loading, bottom:analytic strain rate loading
  subsection Strain rate loading
    set Oblique = true
  end
end
"""
    else:
        text = (HERE / "shear.prm").read_text()
        text += f"\nset Additional shared libraries = {plugin}\n"
        if case == "opposing":
            text += """
subsection Boundary velocity model
  subsection Strain rate loading
    set Fixed walls = true
  end
end
"""
        elif case == "oblique":
            text += """
subsection Boundary velocity model
  subsection Strain rate loading
    set Oblique = true
  end
end
subsection Material model
  subsection Phase field fault
    set Fault vertices = 0,.875; 1,.125
  end
end
"""
    text += f"""
set Output directory = {work}/output
subsection Postprocess
  set List of postprocessors = {"visualization, check loading derivative" if case == "analytic" and diagnostics else "visualization"}
  subsection Visualization
    set Output format = gnuplot
    set Point-wise stress and strain = true
    set List of output variables = {DIAGNOSTICS if diagnostics else ""}
  end
end
"""
    execute(exe,work,text)
    return work


def read_fields(file):
    names = re.findall(r"<([^>]+)>", next(line for line in file.read_text().splitlines() if line.startswith("# <x>")))
    data = np.loadtxt(file)
    return {key: data[:,[i for i,value in enumerate(names) if value == key]] for key in dict.fromkeys(names)}


def reference(case, positions):
    x, y = positions.T
    if case in ("oblique","analytic"):
        t = np.array([.8,-.6])
        r = .6*x + .8*y
        velocity = (r + .5*r*r)[:,None]*t
        # Differentiate each Cartesian component of this velocity.
        # D = sym(t ⊗ n)*(1+r), with zero in-plane and out-of-plane trace.
        tensor = (1.+r)[:,None] * np.array([.48, .14, .14, -.48])
        invariant = .5*(1.+r)
    else:
        speed = 0. if case=="opposing" else 1.
        velocity = np.column_stack([speed*y,np.zeros_like(y)])
        tensor = np.tile([0.,.5*speed,.5*speed,0.],(len(x),1))
        invariant = np.full_like(y,.5*speed)
    return velocity,tensor,invariant


def verify(case, work, control):
    solution = work/"output/solution"
    files = sorted(solution.glob("solution-*.gnuplot"))
    assert len(files) == (1 if case in ("ordinary","analytic") else 2)
    worst = dict.fromkeys(("bulk tensor", "surface tensor", "invariant", "volumetric", "residual", "statistics"),0.)
    def check(name, actual, expected, tolerance):
        np.testing.assert_allclose(actual,expected,rtol=0.,atol=tolerance,err_msg=f"{case}, {name}")
        worst[name] = max(worst[name],np.max(abs(actual-expected)))
    for file in files:
        fields = read_fields(file)
        disabled = read_fields(control/"output/solution"/file.name)
        for name in disabled:
            np.testing.assert_array_equal(fields[name],disabled[name],err_msg=f"{case} {file.name} {name}: output changed mechanics")
        pos = np.column_stack([fields["x"],fields["y"]])
        velocity,tensor,invariant = reference(case,pos)
        # The writer uses six significant figures for gnuplot data.
        np.testing.assert_allclose(fields["velocity"],velocity,atol=5.1e-6,rtol=0.)
        # The regular Q2 sample grid makes these tensor/invariant values exactly
        # representable in the text writer's six significant decimal places.
        tol = 8e-6 if case=="ordinary" else 2e-10
        check("bulk tensor",fields["strain_rate_tensor"],tensor,tol)
        check("invariant",fields["strain_rate"][:,0],invariant,tol)
        check("volumetric",fields["volumetric_strain_rate"][:,0],np.zeros_like(invariant),tol)
        surface = read_fields(file.with_name(file.name.replace("solution-","solution_surface-")))
        face_pos = np.column_stack([surface["x"],surface["y"]])
        _,tensor,invariant = reference(case,face_pos)
        check("surface tensor",surface["surface_strain_rate_tensor"],tensor,tol)
        top = face_pos[:,1] == 1.
        check("residual",surface["boundary_strain_rate_residual"][top,0],-invariant[top],tol)

    table = (work/"output/statistics").read_text()
    gauss,_ = np.polynomial.legendre.leggauss(3)
    x = np.concatenate([.25*(1.+gauss), .5+.25*(1.+gauss)])
    _,_,sample = reference(case,np.column_stack([x,np.ones_like(x)]))
    # On the top wall the oblique invariant is 0.9+0.3*x, x in [0,1] m.
    rms = np.sqrt(.9**2+.9*.3+.3**2/3.) if case in ("oblique","analytic") else sample[0]
    for mode,target in zip(("Maximum","Minimum","RMS"),(max(sample),min(sample),rms)):
        col, = re.findall(r"^# (\d+): "+mode+r" strain rate invariant residual.*",table,re.M)
        stats = np.loadtxt(work/"output/statistics",usecols=int(col)-1,ndmin=1)
        check("statistics",stats,target,8e-6 if case=="ordinary" else 6e-9)
    if case not in ("ordinary","analytic"):
        def iterations(folder):
            return re.findall(r"^\s*(Coupled fault Newton .*?)\.$",(folder/"log").read_text(),re.M)
        assert iterations(work) and iterations(work)==iterations(control)
    print(case, f"{len(files)} frames, {len(pos)} bulk / {len(face_pos)} surface samples per frame",
          ", ".join(f"{key} {value:.3g}" for key,value in worst.items()), flush=True)


def bp3_derivative(exe, plugin, bp3_plugin, destination):
    # Use the actual dipping wall and support radius on a small stationary box.
    # All speeds equal v_plate so mechanics keeps its reference-slip cancellation.
    work = destination / "bp3"
    work.mkdir()
    text = (HERE/"shear.prm").read_text().replace("strain rate loading","BP3 balanced loading")
    text += f"""
set Output directory = {work}/output
set Additional shared libraries = {plugin}, {bp3_plugin}
set End time = 0
subsection Geometry model
  subsection Box
    set X extent = 15.625
    set Y extent = 15.625
    set X repetitions = 4
    set Y repetitions = 4
  end
end
subsection Material model
  subsection Phase field fault
    set Profile half width = 2000
    set Fault vertices = 0,15.625; {7.8125/np.sqrt(.75):.17g},0
    set Mature slip sense = opposite tangent
    set Slip speed prescription = BP3 deep creep
    set Deep creep start arclength = 0
  end
end
subsection Postprocess
  set List of postprocessors = check loading derivative
end
"""
    execute(exe,work,text)


def derivative_error(work):
    matches = re.findall(r"Loading derivative maximum absolute error ([^ ]+) 1/s, peak centered derivative ([^ ]+) 1/s", (work/"log").read_text())
    assert matches, f"{work}: derivative probe did not execute"
    for error,peak in matches:
        assert 0 <= float(error) < 2.e-7 * float(peak)
        print(work.name, f"velocity derivative defect {error} s^-1 at scale {peak} s^-1",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for noun in ("executable","plugin","destination"):
        parser.add_argument(noun,type=lambda value: Path(value).resolve())
    parser.add_argument("--bp3-plugin",type=lambda value: Path(value).resolve(),help="Exercise the production BP3 analytic gradient")
    parser.add_argument("--legacy-plugin",type=lambda value: Path(value).resolve(),
                        help="Use this earlier-build loading provider for the three mature cases")
    parser.add_argument("--inspect", action="store_true")
    parser.add_argument("--record-failures", action="store_true", help="Print failed checks on a behavioral baseline")
    args = parser.parse_args()
    if not args.inspect:
        args.destination.mkdir(parents=True,exist_ok=False)
    for label in ("horizontal","opposing","oblique","ordinary","analytic"):
        if args.inspect:
            checked,control = args.destination/label,args.destination/(label+"-mechanics")
        else:
            plugin = args.legacy_plugin if args.legacy_plugin and label in ("horizontal","opposing","oblique") else args.plugin
            checked,control = (run(args.executable,plugin,args.destination,label,diagnostics) for diagnostics in (True,False))
        try:
            verify(label,checked,control)
        except AssertionError as error:
            if not args.record_failures:
                raise
            print(label, str(error), flush=True)
    derivative_error(args.destination/"analytic")
    if args.bp3_plugin:
        if not args.inspect:
            bp3_derivative(args.executable,args.plugin,args.bp3_plugin,args.destination)
        derivative_error(args.destination/"bp3")
