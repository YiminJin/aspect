"""Compare the shipped scientific inputs and their effective values in one Release installation."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "benchmarks/bp3_qd_thrust"))
from history import read_statistics


def effective_values(filename):
    # ASPECT may print "Loading shared library" before --output-json.
    text = filename.read_text()
    start = next(i for i, line in enumerate(text.splitlines()) if line == "{")
    tree, _ = json.JSONDecoder().raw_decode("\n".join(text.splitlines()[start:]))

    def values(section, path):
        for key, entry in section.items():
            if "alias" in entry:
                continue
            if "value" in entry:
                yield (*path, key), entry["value"]
            else:
                yield from values(entry, (*path, key))
    return dict(values(tree, ()))


# Both previously qualified archives remain replayable with their original installations.
PICARD_ARCHIVE = "cbfb491b99593165441aa98a87d8ba89901050fe09aca5252786b2ff034af28c"
LEGACY_NEWTON_ARCHIVE = "c0a55e57c11b18fce8b717d35ee51aef3eae4f9356311d79b19fdecfb788f2d3"
GLOBAL = ("Nonlinear solver scheme",)
LEGACY = ("Material model", "Phase field fault", "Mature fault solver")
NEWTON_SCHEME = "single Advection, iterated Newton Stokes"


def check_files(reference, candidate, new_scheme):
    with ZipFile(reference) as old, ZipFile(candidate) as new:
        if set(old.namelist()) != set(new.namelist()):
            raise ValueError("Package contents changed")
        for path in old.namelist():
            if path not in ("bp3/README.md", "bp3/production.prm") and old.read(path) != new.read(path):
                raise ValueError(f"Shipped file changed: {path}")
        old_prm, new_prm = (z.read("bp3/production.prm").decode().splitlines() for z in (old, new))
        selectors = ("set Nonlinear solver scheme =", "set Mature fault solver =")
        def scientific_lines(lines):
            return [line for line in lines if not line.strip().startswith(selectors)]

        if scientific_lines(old_prm) != scientific_lines(new_prm):
            raise ValueError("Scientific inputs differ outside the solver selection")
        if new_scheme:
            declared = [line for line in new_prm if line.strip().startswith(selectors)]
            if declared != [f"set Nonlinear solver scheme = {NEWTON_SCHEME}"]:
                raise ValueError(f"Expected a single top-level solver selection, got {declared}")


def compare_accepted_steps(reference, candidate):
    """Check the correction sequence actually logged and its reported accepted timestep."""
    expected = [1, 2, 4, 4, 4]
    def accepted_steps(crop):
        iterations = {}
        for segment in ("step-1", "step-3", "production"):
            log = (crop / f"{segment}.log").read_text()
            parts = re.split(r"^\*\*\* Timestep (\d+):", log, flags=re.MULTILINE)
            for step, output in zip(parts[1::2], parts[2::2]):
                number = int(step)
                if number in iterations:
                    raise ValueError(f"{crop}: repeated step {number}")
                iterations[number] = list(map(int, re.findall(r"Coupled fault Newton (\d+):", output)))
        records = list(read_statistics(crop / "historical-output/statistics"))
        if list(iterations) != list(range(5)) or len(records) != 5:
            raise ValueError(f"{crop}: incomplete sequence of accepted steps")
        clocks = []
        for step, (corrections, record) in enumerate(zip(expected, records)):
            if (iterations[step] != list(range(corrections + 1))
                    or int(record["Time step number"]) != step
                    or int(record["Number of nonlinear iterations"]) != corrections):
                raise ValueError(f"{crop}: inconsistent Newton correction count at accepted step {step}")
            clocks.append(float(record["BP3 clock (s)"]))
        return clocks

    old, new = (accepted_steps(path) for path in (reference, candidate))
    if not all(abs(a-b) < 1e-6 for a, b in zip(old, new)):
        raise ValueError(f"Accepted clocks differ (s): {old} versus {new}")
    print(f"Accepted clocks (s): {new}; Newton corrections: {expected}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("reference_archive", "candidate_archive", "reference_json", "candidate_json", "cropped_run"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--previous-crop", type=Path, help="Required for the global-scheme comparison")
    args = parser.parse_args()
    digest = hashlib.sha256(args.reference_archive.read_bytes()).hexdigest()
    if digest not in (PICARD_ARCHIVE, LEGACY_NEWTON_ARCHIVE):
        raise ValueError("Expected a qualified BP3 reference archive")
    new_scheme = digest == LEGACY_NEWTON_ARCHIVE
    check_files(args.reference_archive, args.candidate_archive, new_scheme)

    old, new = effective_values(args.reference_json), effective_values(args.candidate_json)
    if new_scheme:
        if args.previous_crop is None:
            parser.error("The global-scheme comparison requires --previous-crop")
        expected = {LEGACY: ("coupled Newton", ""), GLOBAL: ("no Advection, iterated Stokes", NEWTON_SCHEME)}
        compare_accepted_steps(args.previous_crop, args.cropped_run)
    else:
        expected = {LEGACY: ("Picard", "coupled Newton")}
    different = {key: (old.get(key), new.get(key)) for key in old.keys() | new.keys() if old.get(key) != new.get(key)}
    if different != expected:
        raise ValueError(f"Effective input differences: {different}. Expected {expected}")
    for segment in ("step-1", "step-3", "production"):
        log = (args.cropped_run / f"{segment}.log").read_text()
        labels = ["Nonlinear method: coupled Newton.", "Coupled fault Newton 1:"]
        if new_scheme:
            labels += [f"Nonlinear solver scheme: {NEWTON_SCHEME}.", "Physical stress transport: off."]
        if missing := [label for label in labels if label not in log]:
            raise ValueError(f"{segment}: missing solver diagnostics: {missing}")
        effective = effective_values(args.cropped_run / f"{segment}-effective.json")
        if any(effective[key] != new[key] for key in (GLOBAL, LEGACY)) or effective[
                ("Material model", "Phase field fault", "Advect physical stress")] != "false":
            raise ValueError(f"{segment}: unexpected solver or stress transport setting")
    print("Only the solver selection differs in the two full-domain inputs.")
    print("The 5,776 material vertices, loads, mesh, friction, timesteps and launch code match.")
    print("All three crop segments used coupled mature Newton with spatial stress transport disabled.")


if __name__ == "__main__":
    main()
