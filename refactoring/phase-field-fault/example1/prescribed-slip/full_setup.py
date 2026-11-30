"""Check the actual material station targets on the full historical table before grid refinement."""
import argparse
import csv
import math
from pathlib import Path
import subprocess


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("package", type=Path, help="Freshly extracted deployment with a built extension")
    p.add_argument("probe", type=Path)
    p.add_argument("destination", type=Path)
    args = p.parse_args()
    destination = args.destination.resolve()
    destination.mkdir()
    package = args.package.resolve()
    vertices = package/"historical-vertices.txt"
    (destination/vertices.name).symlink_to(vertices)
    (destination/"plugins").symlink_to(package/"plugins")
    # This mode finishes Simulator construction, including material parameter
    # parsing and postprocessor initialization, before the initial fine grid.
    for name, selection in (("mixed", "BP3 deep creep"), ("free", "none")):
        prm = destination/f"{name}.prm"
        prm.write_text((package/"production.prm").read_text() + f"""
set Output directory = {name}
set Additional shared libraries = ./plugins/libbp3_qd.so, {args.probe.resolve()}
subsection Material model
  subsection Phase field fault
    set Slip speed prescription = {selection}
  end
end
subsection Postprocess
  set List of postprocessors = junction balance
end
""")
        with (destination/f"{name}.log").open("x") as log:
            subprocess.run([package/"plugins/aspect-release", "--output-plugin-graph", prm.name],
                           cwd=destination, stdout=log, stderr=subprocess.STDOUT, check=True)
        with (destination/name/"station-targets.csv").open() as stream:
            targets = list(csv.DictReader(stream))
        if len(targets) != 5776:
            raise ValueError(f"{name}: expected 5776 targets")
        expected_first = 4001 if name == "mixed" else len(targets)
        for i, row in enumerate(targets):
            valid_speed = (float(row["target_m_s"]) == 1e-9) if i >= expected_first else row["target_m_s"] == ""
            if int(row["id"]) != i or not math.isfinite(float(row["s_m"])) or not valid_speed:
                raise ValueError(f"{name}: wrong row at ID {i}: {row}")
        for i, s in ((4000,39990.0045),(4001,40000.),(4002,40009.9972)):
            if abs(float(targets[i]["s_m"])-s) >= .0001:
                raise ValueError(f"{name}: arclength differs at ID {i}")
            print(name, targets[i])
        print(f"{name}: {expected_first} free, {len(targets)-expected_first} prescribed")


if __name__ == "__main__":
    main()
