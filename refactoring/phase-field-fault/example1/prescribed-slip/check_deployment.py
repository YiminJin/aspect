"""Compare fully expanded inputs with the same installed core and extension."""
import argparse
import csv
import io
from hashlib import sha256
import json
import math
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile


OLD_INPUT = "6ff23c016880b74b3b683c619498186f9eb5c6474f1b03f883a1985e57347128"
VERTEX_TABLE = "710623919be54bd508ae87a8cd58d064742f252ca83fb35c110a04918f1c346a"


def settings(executable, directory, prm):
    output = subprocess.check_output([executable, "--output-json", prm], cwd=directory, text=True)
    obj, _ = json.JSONDecoder().raw_decode(output[output.index("\n{") + 1:])
    return obj


def values(section, prefix=""):
    for name, entry in section.items():
        key = prefix + name
        if "alias" in entry:
            continue
        if "value" in entry:
            yield key, entry["value"]
        else:
            yield from values(entry, key + "/")


def check_mixed_tractions(package, profile):
    """Compare every converted column with the raw accepted frame on the mixed launcher crop."""
    settings = json.loads((profile.parent / "parameters.json").read_text())
    material = settings["Material model"]["Phase field fault"]
    cutoff = float(material["Deep creep start arclength"]["value"])
    damping = float(material["Radiation damping"]["value"])
    with profile.open() as stream:
        clock = float(next(stream).split()[-1])
        next(stream)
        raw = list(csv.DictReader(stream, delimiter=" ", skipinitialspace=True))
    text = subprocess.check_output([sys.executable, package/"tools/tractions.py", profile], text=True)
    converted = list(csv.DictReader(io.StringIO(text)))
    controls = set()
    for row, result in zip(raw, converted, strict=True):
        for field in ("id", "s_m", "rate_m_s", "shear_Pa", "raw_compression_Pa", "friction_compression_Pa"):
            if not math.isfinite(float(row[field])) or float(row[field]) != float(result[field]):
                raise ValueError(f"{profile}: traction converter changed {field} at ID {row['id']}")
        prescribed = float(row["s_m"]) >= cutoff - 8*math.ulp(cutoff)
        role = "prescribed" if prescribed else "free"
        controls.add(role)
        net = float(row["shear_Pa"]) - damping*float(row["rate_m_s"])
        if (result["rate_control"] != role or float(result["accepted_clock_s"]) != clock
                or float(result["mechanical_minus_radiation_Pa"]) != net):
            raise ValueError(f"Misclassified or incorrect mechanical traction at ID {row['id']}")
        strength = result["frictional_shear_Pa"]
        correct_strength = strength == "" if prescribed else float(strength) == net
        if not correct_strength:
            raise ValueError(f"Incorrect frictional shear at {role} ID {row['id']}")
    if controls != {"free", "prescribed"}:
        raise ValueError("Traction conversion check requires both free and prescribed stations")
    print(f"Mechanical shear, both compressions and reaction-aware output agree for {len(raw)} IDs at {clock:g} s.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline_zip", type=Path)
    parser.add_argument("package", type=Path, help="Extracted bp3 directory with built plugin")
    parser.add_argument("--profile", type=Path, help="Also compare the converter to an accepted mixed crop frame")
    args = parser.parse_args()
    package = args.package.resolve()
    executable = package / "plugins/aspect-release"
    sys.path.insert(0, str(package / "tools"))
    from startup import check_stress_input, expected_prescription

    with ZipFile(args.baseline_zip) as archive:
        old_prm = archive.read("bp3/production.prm")
    if sha256(old_prm).hexdigest() != OLD_INPUT:
        raise ValueError("Baseline is not the copied server's production input")
    vertices = package / "historical-vertices.txt"
    if sha256(vertices.read_bytes()).hexdigest() != VERTEX_TABLE:
        raise ValueError("Historical vertex coordinates, order or ages changed")
    with TemporaryDirectory() as scratch:
        directory = Path(scratch)
        (directory / "production.prm").write_bytes(old_prm)
        (directory / "plugins").symlink_to(package / "plugins", target_is_directory=True)
        (directory / vertices.name).symlink_to(vertices)
        old = dict(values(settings(executable, directory, "production.prm")))
    new = settings(executable, package, "production.prm")
    check_stress_input(new)
    current = dict(values(new))
    changes = {k: (old.get(k), current.get(k)) for k in old.keys() | current.keys()
               if old.get(k) != current.get(k)}
    key = "Material model/Phase field fault/Slip speed prescription"
    if changes != {key: ("none", "BP3 deep creep")}:
        raise ValueError(f"Unexpected effective parameter changes: {changes}")
    print(f"{len(current)} effective parameters. Single difference: {key} = {changes[key]}")

    reference = [tuple(map(float, line.split())) for line in vertices.read_text().splitlines()[2:]]
    _, selected = expected_prescription(new["Material model"]["Phase field fault"], reference)
    if len(reference) != 5776 or selected != set(range(4001,5776)):
        raise ValueError("Expected boundary-spanning 4001-free, 1775-prescribed station table")
    for i in (4000, 4001, 4002):
        s = math.dist(reference[0][1:3], reference[i][1:3])
        print(f"ID {i}: {s:.10f} m, {'prescribed' if i in selected else 'free'}")
    print(f"{len(reference) - len(selected)} free; {len(selected)} prescribed at 1e-9 m/s.")
    if args.profile:
        check_mixed_tractions(package, args.profile.resolve())


if __name__ == "__main__":
    main()
