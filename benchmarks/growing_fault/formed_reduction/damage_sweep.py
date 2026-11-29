#!/usr/bin/env python3
"""Run matched mature Newton and growing midpoint trajectories on horizontal AT1 bands."""
import argparse
import csv
from pathlib import Path

from run import run_pair


def section(path, settings):
    return ("".join(f"subsection {name}\n" for name in path)
            + "".join(f"set {name} = {value}\n" for name, value in settings.items())
            + "end\n" * len(path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("aspect", "plugin", "output"):
        parser.add_argument(name, type=lambda p: Path(p).resolve())
    parser.add_argument("--peak", type=float, default=.95)
    parser.add_argument("--ny", type=int, default=16)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--length", type=int, default=1, help="Along-strike box length in metres")
    parser.add_argument("--uniform", action="store_true")
    parser.add_argument("--granite-profile", type=Path,
                        help="Replay the accepted granite transect with the granite loading and material")
    parser.add_argument("--granite-bulk-tolerance", type=float, default=.001,
                        help="Relative Newton momentum tolerance for the prestressed SI specimen")
    parser.add_argument("--granite-midpoint-tolerance", type=float, default=1e-10)
    args = parser.parse_args()
    g = args.granite_profile is not None
    height, support, shear, end = (.75, .125, 52500004.2031734, 15e-6) if g else (1., .25, 8., .0125)
    center = height/2
    phase = (str(args.peak) if args.uniform else
             f"{args.peak}*max(0,1-abs(y-{center})/{support})^2")
    if g:
        # Each row is a normal slice of the actual accepted tensor-product FE
        # polynomial. Round only the mapped face coordinates to the Cartesian grid.
        phase = "0"
        with args.granite_profile.open() as stream:
            normal_patches = list(csv.DictReader(stream))
        for row in reversed(normal_patches):
            lo, hi, a, b, c = [float(row[key]) for key in ("lo_m","hi_m","b0","b1","b2")]
            u = f"((y-{lo})/{hi-lo})"
            poly = f"({a}*(1-{u})^2+2*{b}*{u}*(1-{u})+{c}*{u}^2)"
            if a or b or c:
                phase = f"if(y<{lo},0,if(y<={hi},{poly},{phase}))"
    wall = f"{.001/height if g else .01}*(y-{center});0"
    mat = ("Material model","Phase field fault")
    common = section(("Phase field",), {"Length scale":support/2, "Fracture energy":1e4 if g else 100})
    common += section(("Postprocess","Formed reduction"), {"Record band traction":"true"})
    mature = {"Record section tractions":"true"}
    growing = {"Cohesion":8.5e7 if g else 122.47448713915891}
    nx = (8 if g else 4)*args.length
    common += section(("Geometry model","Box"), {"X extent":args.length})
    mature["Fault vertices"] = "; ".join(f"{i*args.length/nx},{center}" for i in range(nx+1))
    growing["Forward seed tip"] = f"{args.length},{center}"
    if g:
        modulus, eta = 2.6666666667e10, 3.17e16
        common += section(("Geometry model","Box"), {"Y extent":height})
        common += section(mat, {"Shear modulus":modulus, "Viscosity":eta, "Initial age":1,
                               "Reference friction coefficient":.75, "Direct effect":.0137,
                               "Evolution effect":.0156, "Reference speed":1e-6, "Slip distance":1e-6,
                               "Radiation damping":4.2031734e6})
        common += section(("Adiabatic conditions model","Function"), {"Function expression":"293;7e7;2650"})
        mature.update({"Degradation magnitude":2*modulus*1e4/((8/3)*(support/2)*8.5e7**2),
                       "Initialization interval":7.5e-6})
        growing.update({"Target strip width":.125, "Section quadrature order":6})
    run_pair(args.aspect, args.plugin, args.output, None, nx, args.ny, end/args.steps, end, "direct",
             specimen=(phase, wall, shear), normal_stress=0 if g else 4, common_settings=common,
             route_settings={"mature":section(mat,mature) + (f"set Nonlinear solver tolerance = {args.granite_bulk_tolerance}\n" if g else ""),
                             "growing":section(mat,growing) + (f"set Nonlinear solver tolerance = {args.granite_midpoint_tolerance}\n" if g else "")})


if __name__ == "__main__":
    main()
