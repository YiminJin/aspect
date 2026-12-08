"""Reconstruct the first differing granite DG normal stress from the returned Q2 velocity."""
import argparse
import csv
import json
import math
from pathlib import Path


def cell_records(output, kind, step):
    for path in sorted(output.glob(f"{kind}-{step:04d}-r*.csv")):
        with path.open() as stream:
            for row in csv.DictReader(stream):
                if row["cell"] == "0_1:0":
                    yield row


def first_coefficient(output):
    params = json.loads((output / "parameters.json").read_text())
    material = params["Material model"]["Phase field fault"]
    modulus = float(material["Shear modulus"]["value"])
    viscosity = float(material["Viscosity"]["value"])
    with (output / "balance-0001.csv").open() as stream:
        half_duration = float(next(csv.DictReader(stream))["time"]) / 2

    parent = list(cell_records(output, "points", 0))
    native = list(cell_records(output, "points", 1))
    assert len(parent) == len(native) == 72
    assert all(float(p["phi"]) == float(p["tauxx"]) == float(p["tauyy"]) == 0 for p in parent)
    assert all(float(p["phi"]) == 0 for p in native)
    # This square child has its lower-left corner at the origin.
    width = math.sqrt(math.fsum(float(p["weight"]) for p in native))
    field = {(int(r["component"]), int(r["local"])): float(r["value"])
             for r in cell_records(output, "fields", 1)}
    # DGQ2 local 1 is the midpoint of the bottom edge. At xi=1/2 the
    # horizontal Q2 derivative uses the two corner velocities. At eta=0
    # the vertical derivative uses the bottom, middle and top midpoints.
    du_dx = (field[0, 1] - field[0, 0]) / width
    dv_dy = (-3 * field[1, 6] + 4 * field[1, 8] - field[1, 7]) / width
    B = 1 / (1 + half_duration * modulus / viscosity)
    sigma_xx = 4 * half_duration * modulus * B * (du_dx - (du_dx + dv_dy) / 3)
    sigma_yy = 4 * half_duration * modulus * B * (dv_dy - (du_dx + dv_dy) / 3)
    for component, predicted in [(4, sigma_xx), (5, sigma_yy)]:
        observed = field[component, 1]
        print(f"{output}: component {component}, stored {observed:.17g}, "
              f"from Q2 velocity {predicted:.17g}, defect {observed-predicted:.6g} Pa")
        if not math.isclose(observed, predicted, abs_tol=1.e-12, rel_tol=1.e-7):
            raise ValueError("Intact Maxwell endpoint disagrees with its stage velocity")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("outputs", type=Path, nargs="+")
    for output in parser.parse_args().outputs:
        first_coefficient(output)
