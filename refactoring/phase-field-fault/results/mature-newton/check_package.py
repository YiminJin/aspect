"""Compare the shipped scientific inputs and their effective values in one Release installation."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile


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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("archive_picard", "archive_newton", "effective_picard", "effective_newton", "cropped_run"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    if hashlib.sha256(args.archive_picard.read_bytes()).hexdigest() != "cbfb491b99593165441aa98a87d8ba89901050fe09aca5252786b2ff034af28c":
        raise ValueError("Expected the qualified fresh-start Picard archive")
    with ZipFile(args.archive_picard) as old, ZipFile(args.archive_newton) as new:
        if set(old.namelist()) != set(new.namelist()):
            raise ValueError("Package contents changed")
        for path in old.namelist():
            if path not in ("bp3/README.md", "bp3/production.prm") and old.read(path) != new.read(path):
                raise ValueError(f"Shipped file changed: {path}")
        setting = b"    set Mature fault solver = coupled Newton\n"
        prm = new.read("bp3/production.prm")
        if prm.count(setting) != 1 or prm.replace(setting, b"") != old.read("bp3/production.prm"):
            raise ValueError("Expected exactly one scientific input change")
    old, new = effective_values(args.effective_picard), effective_values(args.effective_newton)
    different = {key: (old.get(key), new.get(key)) for key in old.keys() | new.keys() if old.get(key) != new.get(key)}
    expected = {("Material model", "Phase field fault", "Mature fault solver"): ("Picard", "coupled Newton")}
    if different != expected:
        raise ValueError(f"Effective input difference: {different}")
    for segment in ("step-1", "step-3", "production"):
        log = (args.cropped_run / f"{segment}.log").read_text()
        if ("Nonlinear method: coupled Newton" not in log or
            "Coupled fault Newton 1:" not in log):
            raise ValueError(f"{segment}: missing a coupled Newton correction in the solver log")
        par = effective_values(args.cropped_run / f"{segment}-effective.json")
        if par[next(iter(expected))] != "coupled Newton":
            raise ValueError(f"{segment}: unexpected effective solver")
    print("Only the selected mature solver differs in the two effective full-domain inputs.")
    print("The historical 5,776-row vertex table, load, mesh, friction, timestep policy and deployment code match.")
    print("Fresh and resumed cropped stages each accepted a step with the selected Newton method.")
