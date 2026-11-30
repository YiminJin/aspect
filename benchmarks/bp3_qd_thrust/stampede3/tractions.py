"""Report accepted mechanical tractions, the rate control, and shear less radiation damping."""
import argparse
import csv
import json
import math
from pathlib import Path
import sys


def frictional_shear(mechanical_pa, signed_rate, radiation):
    value = mechanical_pa - radiation * signed_rate
    if not math.isfinite(value):
        raise ValueError("Nonfinite mechanical shear minus radiation damping")
    return value


def prescribed_ids(comment, selection):
    """Read the inclusive ranges exported from the solver's actual station constraints."""
    marker = "; prescribed_id_ranges"
    if marker not in comment:
        if selection != "none":
            raise ValueError("Missing prescribed ID ranges in a mixed fault profile")
        return set()  # Historical fully frictional files predate this metadata.
    result = set()
    for interval in comment.split(marker)[1].split():
        first, last = map(int, interval.split("-"))
        if first < 0 or last < first or (result and first <= previous_last):
            raise ValueError(f"Invalid prescribed ID range {interval}")
        result.update(range(first, last + 1))
        previous_last = last
    if selection == "none" and result:
        raise ValueError("Profile contains prescribed IDs for the fully frictional control")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", type=Path)
    path = parser.parse_args().profile
    settings = json.loads((path.parent / "parameters.json").read_text())
    material = settings["Material model"]["Phase field fault"]
    radiation = float(material["Radiation damping"]["value"])
    selection = material.get("Slip speed prescription", {}).get("value", "none")
    writer = csv.writer(sys.stdout)
    writer.writerow(["accepted_clock_s", "id", "s_m", "rate_m_s", "shear_Pa", "frictional_shear_Pa",
                     "raw_compression_Pa", "friction_compression_Pa", "rate_control", "mechanical_minus_radiation_Pa"])
    with path.open() as stream:
        clock = float(next(stream).split()[-1])
        prescribed = prescribed_ids(next(stream), selection)
        for row in csv.DictReader(stream, delimiter=" ", skipinitialspace=True):
            shear, rate = float(row["shear_Pa"]), float(row["rate_m_s"])
            free = int(row["id"]) not in prescribed
            net = frictional_shear(shear, rate, radiation)
            writer.writerow([clock, row["id"], row["s_m"], rate, shear, net if free else "",
                             row["raw_compression_Pa"], row["friction_compression_Pa"],
                             "free" if free else "prescribed", net])
