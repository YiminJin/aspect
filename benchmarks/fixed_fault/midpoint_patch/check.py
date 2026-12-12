"""Compare the assembled mature row, coupled tangent and accepted DG moments on the patch."""
import argparse
import csv
from pathlib import Path
import os
import subprocess

import numpy as np

from transport_reference import predictions


def shards(directory, name, ranks):
    result = []
    for rank in range(ranks):
        with (directory / f"{name}-{rank}.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        if not rows:
            raise ValueError(f"Empty rank {rank} for {name}")
        result.extend(rows)
    return result


def compare(rows, actual, expected, tolerance, key, units):
    for row in rows:
        a, b = float(row[actual]), float(row[expected])
        if not np.isfinite([a, b]).all() or abs(a-b) > tolerance:
            where = ", ".join(f"{k}={row[k]}" for k in key)
            raise ValueError(f"{actual} at {where}: native {a:.16g}, reference {b:.16g}, "
                             f"defect {a-b:+.8g} {units} > {tolerance:g}")
    return max(abs(float(r[actual])-float(r[expected])) for r in rows)


def verify(out, ranks, surface_gauge):
    rows = sorted(shards(out, "rows", ranks), key=lambda r: (int(r["component"]), float(r["x"]), float(r["y"])))
    published = sorted(shards(out, "published", ranks), key=lambda r: (r["cell"], int(r["component"]), int(r["basis"])))
    constraints = shards(out, "constraints", ranks)
    section = shards(out, "section", ranks)
    if (len({r["row"] for r in rows}) != len(rows) or
            len({(r["cell"],r["component"],r["basis"]) for r in published}) != len(published)):
        raise ValueError("Duplicated owned row or DG coefficient")
    for name, subset in (("Q2", [r for r in constraints if int(r["component"])<2]),
                         ("Q1", [r for r in constraints if int(r["component"])==2])):
        if not any(int(r["entries"])>=2 for r in subset):
            raise ValueError(f"Missing {name} hanging row")
    pins = [r for r in constraints if int(r["component"])==2 and int(r["entries"])==0]
    if not surface_gauge and (len(pins)!=1 or abs(float(pins[0]["lift"])-.5)>2e-12):
        raise ValueError(f"Missing the .5 Pa physical midpoint pressure datum: {pins}")
    interior = [r for r in constraints if int(r["component"])==0 and r["x"]=="0.75" and r["y"]=="0.5"]
    if len(interior)!=1 or abs(float(interior[0]["lift"])-.1375)>2e-12:
        raise ValueError(f"Missing the independent midpoint interior velocity row: {interior}")
    for r in constraints:
        if not np.isfinite(float(r["polynomial_error"])) or abs(float(r["polynomial_error"]))>2e-12:
            raise ValueError(f"Constraint fails manufactured polynomial: {r}")
    # Pressure normalization is a final gauge shift; the matrix unknown uses
    # scaled pressure. Momentum is in Pa m and the scaled continuity row also
    # carries the simulator's pressure scaling.
    err = compare(rows, "residual","reference",2e-11,["row","component","x","y"],"Pa m")
    der = compare(rows, "tangent","tangent_reference",2e-11,["row","component","x","y"],"Pa m")
    native_fd = compare(rows, "centered_tangent","tangent",2e-10,["row","component","x","y"],"Pa m")
    balanced = max(abs(float(r["equilibrium"])) for r in rows)
    if not np.isfinite(balanced) or balanced>2e-10:
        raise ValueError(f"Native returned fields fail the observed assembled RHS: {balanced} Pa m")
    fder = compare(section, "tangent","reference",2e-11,["station"],"Pa m")
    for column in ("centered_1e3","centered_1e4"):
        compare(section,column,"reference",2e-10,["station"],"Pa m")
    predictions(published, shards(out, "recovery", ranks))
    dg_key = ["cell", "component", "basis"]
    compare(published, "reference_Pa", "expected_endpoint", 2e-10, dg_key, "Pa")
    endpoint = compare(published, "maxwell_Pa", "expected_endpoint", 2e-10, dg_key, "Pa")
    rotation = compare(published, "rotated_Pa", "expected_rotation", 2e-10, dg_key, "Pa")
    coeff = compare(published, "published_Pa", "expected_final", 2e-10, dg_key, "Pa")
    moment = compare(published, "moment_Pa_m2", "expected_moment", 2e-12, dg_key, "Pa m^2")
    print(f"{out.parent.name}: {len(rows)} independent rows, {len(published)} DG coefficients, "
          f"max residual {err:.3g}, mixed tangent {der:.3g}, centered difference {native_fd:.3g}, "
          f"returned equilibrium {balanced:.3g}, section {fder:.3g}, "
          f"Maxwell {endpoint:.3g}, rotation {rotation:.3g}, published coefficient {coeff:.3g}, moment {moment:.3g}",flush=True)
    # Print an identifiable momentum row with all relevant terms present, as
    # well as the most sensitive hanging-master and slip-direction rows.
    mech = [r for r in rows if int(r["component"])<2]
    parent = [r for r in mech if abs(float(r["parent"]))>1e-6 and abs(float(r["pressure"]))>1e-6]
    exemplar = max(parent,key=lambda r: min(abs(float(r["Au"])), abs(float(r["rhs"])-float(r["raw_rhs"]))))
    if (abs(float(exemplar["Au"]))<1e-5 or abs(float(exemplar["rhs"])-float(exemplar["raw_rhs"]))<1e-5 or
            max(abs(float(r["transpose"])) for r in mech)<1e-5 or max(abs(float(r["slip_rhs"])) for r in mech)<1e-5):
        raise ValueError("The patch failed to excite the matrix, lift, hanging transpose, or slip column")
    print(f"  row {exemplar['row']} component {exemplar['component']} at ({exemplar['x']},{exemplar['y']}), "
          f"Au {exemplar['Au']}, raw RHS {exemplar['raw_rhs']}, lifted RHS {exemplar['rhs']}, "
          f"pressure {exemplar['pressure']}, T {exemplar['parent']}, residual {exemplar['residual']}",flush=True)
    for subset, actual, expected, tol, keys, unit in (
        (mech,"endpoint_variant","reference",2e-11,["row","component","x","y"],"Pa m"),
        (published,"no_spin","published_Pa",2e-10,dg_key,"Pa"),
        (published,"no_inlet","published_Pa",2e-10,dg_key,"Pa"),
        (published,"stage_variant_Pa","reference_Pa",2e-10,["cell","component","basis"],"Pa")):
        try:
            compare(subset,actual,expected,tol,keys,unit)
        except ValueError as failure:
            print("  private substitution:",failure,flush=True)
        else:
            raise ValueError(f"Undetected private substitution {actual}")
    return ({(r["component"],r["x"],r["y"]): [float(r[k]) for k in ("residual","tangent","slip_rhs")]
             for r in rows},
            {(r["cell"],r["component"],r["basis"]): [float(r["published_Pa"])] for r in published})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("aspect","plugin","destination"):
        parser.add_argument(arg,type=lambda p: Path(p).resolve())
    parser.add_argument("--mpiexec",default="mpiexec")
    parser.add_argument("--ranks",nargs="+",type=int,default=[1,2])
    parser.add_argument("--methods",nargs="+",choices=["Newton","Picard"],default=["Newton","Picard"])
    parser.add_argument("--surface-gauge",action="store_true",help="Use the historical closed-box pressure normalization")
    parser.add_argument("--stage-datum", choices=("hook-clamped", "missing", "duplicate"),
                        help="Leave the top normal velocity free in the input and exercise the stage hook")
    parser.add_argument("--inspect",action="store_true",help="Read existing output in destination without rerunning ASPECT")
    parser.add_argument("--export-only",action="store_true",help="Keep native rows for a deliberately unqualified baseline")
    args = parser.parse_args()
    if not args.inspect:
        args.destination.mkdir(parents=True,exist_ok=False)
    base = Path(__file__).with_name("patch.prm").read_text()
    if args.surface_gauge:
        base += "\nset Pressure normalization = surface\n"
    diagnostic = None
    if args.stage_datum:
        if args.surface_gauge:
            parser.error("--stage-datum requires Pressure normalization = no")
        modes = {"hook-clamped": "top normal and pressure", "missing": "top normal", "duplicate": "pressure"}
        base += f"""
subsection Boundary velocity model
  set Prescribed velocity boundary indicators = left:function, right:function, bottom:function, top x:function
end
subsection Material model
  subsection Mature midpoint patch
    set Stage constraints = {modes[args.stage_datum]}
  end
end
"""
        if args.stage_datum == "missing":
            base += """
subsection Material model
  subsection Phase field fault
    set Friction normal stress = resolved normal traction
    set Background compression = 5
  end
end
"""
            diagnostic = "Fault friction requires a pressure datum from normal traction or a prescribed stage pressure"
        elif args.stage_datum == "duplicate":
            diagnostic = "Mature Stokes requires a single pressure datum from normal traction or one pressure coefficient"
    reference = None
    for method in args.methods:
        for ranks in args.ranks:
            work = args.destination/f"{method.lower()}-{ranks}"
            out = work/"output"
            if not args.inspect:
                work.mkdir()
                scheme = "single Advection, iterated "+("Newton Stokes" if method=="Newton" else "Stokes")
                prm = work/"run.prm"
                prm.write_text(base+f"\nset Nonlinear solver scheme = {scheme}\nset Output directory = {out}\n"
                               f"set Additional shared libraries = {args.plugin}\n")
                cmd = ([args.mpiexec,"-np",str(ranks)] if ranks>1 else [])+[args.aspect,prm]
                env = os.environ | dict.fromkeys(("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","DEAL_II_NUM_THREADS"),"1")
                with (work/"log").open("w") as log:
                    proc = subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=180)
                if diagnostic and proc.returncode == 0:
                    raise ValueError(f"Accepted a stage with a {args.stage_datum} datum")
                if proc.returncode and not diagnostic:
                    raise RuntimeError(f"{method} on {ranks} rank(s) failed, see {work/'log'}")
            if diagnostic:
                if diagnostic not in " ".join((work/"log").read_text().split()):
                    raise ValueError(f"Missing expected diagnostic in {work/'log'}")
                print(f"{method}, {ranks} rank(s), {args.stage_datum}: {diagnostic}",flush=True)
                continue
            if not args.export_only:
                results = verify(out,ranks,args.surface_gauge)
                if reference is None:
                    reference = results
                else:
                    for i,(old,new) in enumerate(zip(reference,results)):
                        if old.keys()!=new.keys():
                            raise ValueError("Different physical degrees of freedom or cells")
                        for key in old:
                            np.testing.assert_allclose(old[key],new[key],rtol=0,atol=2e-10 if i else 2e-11,
                                                       err_msg=str(key))


if __name__=="__main__":
    main()
