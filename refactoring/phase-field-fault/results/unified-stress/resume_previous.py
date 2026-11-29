"""Advance the preceding BP3 package's step-3 checkpoint with the canonical input."""
import argparse
import filecmp
from pathlib import Path
import subprocess
import sys

import numpy as np

RESULTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RESULTS/"bp3-first-event"))
sys.path.insert(0, str(RESULTS.parents[2]/"benchmarks/bp3_qd_thrust"))
from compare import compare
from native_frames import frames, read


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("previous_crop", type=Path)
    parser.add_argument("current_crop", type=Path)
    parser.add_argument("current_dense", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    # The bridge supplies the new deck and executable and the preceding run's
    # untouched accepted history. The existing dense replay copies that
    # history and checkpoint into a fresh private run before launching ASPECT.
    if not filecmp.cmp(args.previous_crop/"historical-vertices.txt",
                       args.current_crop/"historical-vertices.txt", shallow=False):
        raise ValueError("Different initial vertex tables")
    args.destination.mkdir()
    bridge = args.destination/"inputs"
    bridge.mkdir()
    for name in ("bin", "historical-vertices.txt", "plugins", "local-production.prm"):
        (bridge/name).symlink_to((args.current_crop/name).resolve())
    (bridge/"historical-output").symlink_to((args.previous_crop/"historical-output").resolve())
    resumed = args.destination/"continued"
    subprocess.run([sys.executable, str(RESULTS/"mature-newton-scheme/replay_final.py"),
                    str(args.package), str(bridge), str(resumed)], check=True)
    old_series = args.previous_crop/"historical-output"
    out = resumed/"historical-output"
    clean = args.current_dense/"historical-output"
    # Inspect the saved and returned composition arrays. Diagnostic names
    # fault_tau_* are stable across the entire series and compared by compare().
    for old, kept in zip(frames(old_series).values(), list(frames(out).values())[:-1], strict=True):
        for name in [old.name, *(p.name for p in old.parent.glob(old.stem+".*.vtu"))]:
            if not filecmp.cmp(old.parent/name, kept.parent/name, shallow=False):
                raise ValueError(f"Earlier visualization changed: {name}")
    compare(clean, out, through_step=4)
    extras = ("stress_xx", "stress_yy", "stress_xy", "T")
    samples = []
    for directory in (clean, out):
        mesh, fields, _ = read(list(frames(directory).values())[-1], extras)
        samples.append((mesh, fields))
    np.testing.assert_array_equal(samples[1][0], samples[0][0])
    for name in extras:
        current, continued = (entry[1][name] for entry in samples)
        np.testing.assert_allclose(continued, current, rtol=2.e-6, atol=1.e-5, err_msg=name)
        print("Last step max |difference|", name, np.max(abs(continued-current)))


if __name__ == "__main__":
    main()
