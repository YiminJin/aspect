"""Repeat the cropped launcher's fourth step with full output in a private directory."""

import argparse
import os
from pathlib import Path
import shutil
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("package", "crop", "destination"):
        parser.add_argument(name, type=lambda s: Path(s).resolve())
    parser.add_argument("--picard", action="store_true",
                        help="Compare Picard from a global-Newton run's own accepted step-3 checkpoint")
    parser.add_argument("--tight-solves", action="store_true",
                        help="Use 1e-12 linear and 1e-11 nonlinear tolerances for the refinement control")
    args = parser.parse_args()
    crop_output = args.crop / "historical-output"
    slots = []
    for slot in (crop_output / "restart").glob("[0-9][0-9]"):
        metadata = dict(line.split() for line in (slot / "metadata.txt").read_text().splitlines()
                        if line.startswith(("time ", "timestep_number ")))
        if int(metadata["timestep_number"]) == 4:
            slots.append(slot)
    if len(slots) != 1:
        raise ValueError(f"Expected a unique checkpoint after step 3, found {slots}")

    sys.path.insert(0, str(args.package / "tools"))
    from run import launch
    from startup import read_statistics, verify

    args.destination.mkdir()
    os.chdir(args.destination)
    os.environ["PATH"] = str(args.crop / "bin") + os.pathsep + os.environ["PATH"]
    for name in ("plugins", "historical-vertices.txt"):
        Path(name).symlink_to(args.crop / name)
    # Keep every frame written by the bounded startup. ASPECT restores its
    # statistics from the saved step-3 table before writing the dense endpoint.
    output = Path("historical-output")
    shutil.copytree(crop_output, output, ignore=shutil.ignore_patterns("restart"))
    restart = output / "restart"
    restart.mkdir()
    shutil.copytree(slots[0], restart / slots[0].name)
    (restart / "last_good_checkpoint.txt").write_text(slots[0].name + "\n")
    original = (args.crop / "local-production.prm").read_text()
    if args.picard:
        newton = "set Nonlinear solver scheme = single Advection, iterated Newton Stokes\n"
        if original.count(newton) != 1:
            raise ValueError("Expected the BP3 production crop with a single global Newton selection")
        original = original.replace(newton, "set Nonlinear solver scheme = single Advection, iterated Stokes\n")
    if args.tight_solves:
        original += """
set Nonlinear solver tolerance = 1e-11
subsection Solver parameters
  subsection Stokes solver parameters
    set Linear solver tolerance = 1e-12
  end
end
"""
    reasons = launch(args.destination, original, True, 4, time.time() + 7200)
    if reasons != {"end step"}:
        raise ValueError(f"Unexpected termination: {reasons}")
    verify(4, domain=(-62.5, 187.5, 0., 125.), expected_ids=16)
    # The extra frame must describe the accepted sparse-production endpoint.
    def accepted_bp3_statistics(directory):
        final = list(read_statistics(directory / "statistics"))[-1]
        return {key: value for key, value in final.items() if key.startswith("BP3 ")}

    production = accepted_bp3_statistics(crop_output)
    replayed = accepted_bp3_statistics(output)
    if args.picard or args.tight_solves:
        if any(production[k] != replayed[k] for k in ("BP3 clock (s)", "BP3 interval (s)")):
            raise ValueError("Solver comparison did not use the production clock and interval")
    elif production != replayed:
        raise ValueError("Writing dense step 4 changed the accepted BP3 statistics")


if __name__ == "__main__":
    main()
