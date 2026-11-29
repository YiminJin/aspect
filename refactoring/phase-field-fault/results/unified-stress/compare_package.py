"""Compare two transport-on BP3 packages and their locally restarted solutions."""
import argparse
import csv
import hashlib
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

RESULTS = Path(__file__).resolve().parent.parent
BENCHMARK = RESULTS.parents[2] / "benchmarks/bp3_qd_thrust"
sys.path.insert(0, str(BENCHMARK))
sys.path.insert(0, str(RESULTS / "mature-newton"))
sys.path.insert(0, str(RESULTS / "mature-stress-transport"))
sys.path.insert(0, str(RESULTS / "bp3-first-event"))
from check_historical import profile
from check_launch import check_logs
from check_package import compare_accepted_steps, effective_values
from compare import compare
from native_frames import frames, read


COMPONENTS = ("xx", "yy", "xy")
OLD_ZIP_SHA = "f4ee1224d182ac7834d38949d48a40f031495d3bf8946680ef36837b5b85822c"


def check_inputs(reference_zip, candidate_zip, reference, candidate):
    if hashlib.sha256(reference_zip.read_bytes()).hexdigest() != OLD_ZIP_SHA:
        raise ValueError("Reference must be the transport-on archive pinned at 1571296ec")
    with ZipFile(reference_zip) as old, ZipFile(candidate_zip) as new:
        if set(old.namelist()) != set(new.namelist()):
            raise ValueError("Shipped package layout changed")
        for name in old.namelist():
            if name not in ("bp3/README.md", "bp3/production.prm", "bp3/tools/startup.py", "bp3/tools/native_frames.py"):
                if old.read(name) != new.read(name):
                    raise ValueError(f"Shipped BP3 plugin, launcher or data changed in {name}")
    old, new = (effective_values(directory / "production.json") for directory in (reference, candidate))
    for key, old_values, new_values in (
            ("Names of fields", [f"fault_stress_{c}" for c in COMPONENTS] + ["phase_field"],
             [f"stress_{c}" for c in COMPONENTS] + ["phase_field"]),
            ("Compositional field methods", ["mature fault stress"]*3 + ["static"],
             ["explicit DG SSPRK3"]*3 + ["static"])):
        path = ("Compositional fields", key)
        for tree, expected in ((old, old_values), (new, new_values)):
            actual = [part.strip() for part in tree.pop(path).split(",")]
            if actual != expected:
                raise ValueError(f"Unexpected {key}: {actual}")
    changed = sorted(key for key in old.keys() | new.keys() if old.get(key) != new.get(key))
    if changed:
        raise ValueError(f"Other effective parameters differ: {changed}")


def write_table(path, names, rows):
    with path.open("x") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(names)
        writer.writerows(rows)


def compare_stored_fields(reference, candidate, destination):
    """Keep physical component identity across the VTU rename, including both DG traces."""
    old_frames, new_frames = frames(reference), frames(candidate)
    if len(old_frames) != len(new_frames) or len(old_frames) != 5:
        raise ValueError("Expected five dense accepted frames")
    largest = dict.fromkeys(("T", *COMPONENTS), 0.)
    final_slice = []
    for step, (ot, nt) in enumerate(zip(old_frames, new_frames)):
        if abs(ot-nt) >= 1.e-6:
            raise ValueError(f"Frame clocks differ: {ot} and {nt}")
        old_keys, old, _ = read(old_frames[ot], ("T", *(f"fault_stress_{c}" for c in COMPONENTS)))
        new_keys, new, _ = read(new_frames[nt], ("T", *(f"stress_{c}" for c in COMPONENTS)))
        np.testing.assert_array_equal(old_keys, new_keys)
        for component in largest:
            ref = old["T" if component == "T" else f"fault_stress_{component}"]
            current = new["T" if component == "T" else f"stress_{component}"]
            # Match the Float32 native tests in the original BP3 comparator.
            np.testing.assert_allclose(current, ref, rtol=2.e-6, atol=1.e-5,
                                       err_msg=f"Accepted {component} at step {step}")
            largest[component] = max(largest[component], np.max(np.abs(current-ref)))
            if component != "T":
                for stored, data in ((ref, old), (current, new)):
                    np.testing.assert_allclose(stored, data[f"fault_tau_{component}"],
                                               rtol=2.e-6, atol=1.e-5,
                                               err_msg=f"Stored and diagnostic {component} at step {step}")
        if step == 4:
            # Take the upper-side DG trace at mid-height. Retain each patch's
            # two bottom corner samples so jumps and x ordering are unambiguous.
            for i in np.flatnonzero(new_keys[:, 1] == 62.5):
                for q, x in enumerate(new_keys[i, [0, 2]]):
                    final_slice.append((new_keys[i, 0], x, old["fault_stress_xy"][i,q], new["stress_xy"][i,q]))
    if not final_slice:
        raise ValueError("No upper-side native shear samples on the 62.5 m transect")
    print("Maximum absolute differences in temperature (K) and stored stress (Pa):", largest)
    profiles = [profile(d/"fault-profile-0000004.txt") for d in (reference, candidate)]
    write_table(destination/"shear.csv", ("patch_xmin_m", "x_m", "reference_xy_Pa", "canonical_xy_Pa"),
                sorted(final_slice))
    write_table(destination/"speed.csv", ("time_s", "id", "station_m", "reference_m_s", "canonical_m_s"),
                zip([profiles[1][0]]*len(profiles[1][1]), profiles[1][1]["id"].astype(int),
                    profiles[1][1]["s_m"], profiles[0][1]["rate_m_s"], profiles[1][1]["rate_m_s"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference_zip", "candidate_zip", "reference", "candidate", "destination"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    check_inputs(args.reference_zip, args.candidate_zip, args.reference, args.candidate)
    compare_accepted_steps(args.reference/"two-rank", args.candidate/"two-rank")
    args.destination.mkdir()
    check_logs(args.candidate/"two-rank", args.destination/"timings.csv")
    with (args.destination/"timings.csv").open() as stream:
        substeps = [int(row["transport_substeps"]) for row in csv.DictReader(stream)]
    if substeps != [0, 1, 1, 1, 1]:
        raise ValueError(f"Unexpected SSPRK3 subcycling: {substeps}")
    old, new = (d/"dense/historical-output" for d in (args.reference, args.candidate))
    # Existing checks bind every physical label, the full native velocity and
    # pressure, phase and all three physical stress diagnostics at each clock.
    compare(old, new, through_step=4)
    compare_stored_fields(old, new, args.destination)


if __name__ == "__main__":
    main()
