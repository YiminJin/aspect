"""Check homogeneous intact lower-obstacle reactions against the calibrated shear threshold."""
import argparse
import csv
import math
import os
from pathlib import Path
import subprocess


def check(output, law, ranks):
    paths = sorted(output.glob("intact-onset-r*.csv"))
    assert {path.name for path in paths} == {f"intact-onset-r{rank}.csv" for rank in range(ranks)}
    # For the nine tensor-product Q2 Bernstein tests in a rectangular cell,
    # integral N_i = area/9. The intact uniform reaction density in Pa is
    # Kf*alpha'(0)*(1-(f/c)^2), with c specified independently in this input.
    slope, c0 = (1., 8./3.) if law == "AT1" else (2., math.pi)
    Kf = 24./(c0*.25)
    values = {f: {} for f in (-1010., 990., 1000., 1010.)}
    for path in paths:
        with path.open() as handle:
            for row in csv.DictReader(handle):
                f = float(row["force_Pa"])
                key = (row["cell"], int(row["basis"]))
                assert key not in values[f] and 0 <= key[1] < 9
                area = float(row["area_m2"])
                assert area == 1/16
                reaction = Kf*float(row["row_m2"])/(area/9)
                assert math.isfinite(reaction), (path, key, reaction)
                values[f][key] = reaction
    # Four interior cells with all face neighbors intact, nine phase rows each.
    for force, rows in values.items():
        assert len(rows) == 36 and rows.keys() == values[990.].keys()
        reference = Kf*slope*(1.-(force/1000.)**2)
        tolerance = 2e-11  # Pa; includes FE interpolation and independent native quadrature.
        error = max(abs(v-reference) for v in rows.values())
        assert math.isfinite(error) and error < tolerance, (law, ranks, force, reference, error)
        assert all(abs(v) < tolerance if abs(force) == 1000 else (v > 0) == (abs(force) < 1000)
                   for v in rows.values())
        print(f'{law}, {ranks} rank(s), f={force:.0f} Pa: expected {reference:.12g} Pa, '
              f'measured [{min(rows.values()):.12g}, {max(rows.values()):.12g}] Pa, '
              f'max error {error:.3g} Pa')
    if law == "CZM":
        # Retaining AT1's m while using the CZM density shifts the zero to sqrt(2)*c.
        omitted = Kf*(2.-(1000./1000.)**2)
        defect = min(abs(v-omitted) for v in values[1000.].values())
        assert defect > 30.
        print(f'CZM omitted calibration factor: onset {math.sqrt(2)*1000:.12g} Pa, '
              f'reaction defect at c >= {defect:.12g} Pa')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("aspect", "plugin", "destination"):
        parser.add_argument(name, type=lambda path: Path(path).resolve())
    parser.add_argument("--mpiexec", default="mpiexec")
    parser.add_argument("--ranks", nargs="+", type=int, default=[1, 2])
    parser.add_argument("--laws", nargs="+", choices=["AT1", "CZM"], default=["AT1", "CZM"])
    args = parser.parse_args()
    args.destination.mkdir(parents=True)
    base = Path(__file__).with_name("growing_seed.prm").resolve()
    env = dict(os.environ, OMP_NUM_THREADS="1", DEAL_II_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    for law in args.laws:
        for ranks in args.ranks:
            work = args.destination / f"{law}-{ranks}"
            work.mkdir()
            prm = work / "onset.prm"
            prm.write_text(f"""include {base}
set Additional shared libraries = {args.plugin}
set Output directory = output
subsection Phase field
  set Crack geometry = {law}
  set Fracture energy = 24
  set Length scale = .25
end
subsection Material model
  subsection Phase field fault
    set Seed tangent angle = 0
    set Forward seed tip = .75,.5
    set Resistance law = linear dashpot
    set Dashpot impedance = 0
    set Cohesion = 1000
  end
end
subsection Initial composition model
  subsection Function
    set Function expression = 0; 0; 0; .2*max(0,1-(x/.75)^2)*max(0,1-((y-.5)/.25)^2)
  end
end
subsection Boundary velocity model
  subsection Function
    set Function expression = 0; 0
  end
end
subsection Postprocess
  set List of postprocessors = intact onset rows
end
""")
            command = ([args.mpiexec, "-np", str(ranks)] if ranks > 1 else []) + [args.aspect, prm]
            with (work / "log").open("w") as log:
                subprocess.run(command, cwd=work, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
            check(work / "output", law, ranks)


if __name__ == "__main__":
    main()
