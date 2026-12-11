"""Run the existing prescribed-rate and mature restart oracles and a signed-curve continuation."""

import argparse
import filecmp
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parents[4]
bench = root / "benchmarks"
sys.path.insert(0, str(bench / "fixed_fault/curved_mature"))
from check_restart import SAVE, run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("sdk", "ctest_build", "stationary_prm", "output"):
        parser.add_argument(name, type=lambda p: Path(p).resolve())
    args = parser.parse_args()
    out = args.output
    out.mkdir()
    exe = args.sdk / "aspect-release"
    subprocess.run([sys.executable, "-B", bench / "fixed_fault/picard_section/check.py", exe,
                    args.sdk / "picard/libpicard_section.release.so", out / "rates"], check=True)

    # The mature oracle reads an installed executable and the corresponding benchmark tree.
    prefix = out / "prefix"
    (prefix / "bin").mkdir(parents=True)
    (prefix / "bin/aspect-release").symlink_to(exe)
    (prefix / "benchmarks").symlink_to(bench, target_is_directory=True)
    run("translated-shear-picard", bench / "fixed_fault/coupled_newton/translated_shear.prm",
        [args.sdk / "section/libmature_newton_probe.release.so", args.ctest_build / "liblayered_moving_fault.release.so"],
        root=out, prefix=prefix, settings="""set Nonlinear solver scheme = single Advection, iterated Stokes
subsection Postprocess
  set List of postprocessors = accepted section tractions
end
""", diagnostic="Fault section Newton correction reached the minimum admissible speed.")
    subprocess.run([sys.executable, "-B", bench / "fixed_fault/curved_mature/check_restart.py", prefix,
                    args.ctest_build / "liblayered_moving_fault.release.so",
                    args.ctest_build / "libfixed_fault.release.so", out / "mature", "--mpiexec", "mpiexec"],
                   check=True)

    settings = """set End time = .02
subsection Geometry model
  subsection Box
    set X repetitions = 16
    set Y repetitions = 8
  end
end
"""
    case = dict(base=args.stationary_prm, plugins=[args.sdk / "pilot/libnodal_pilot.release.so"],
                root=out, prefix=prefix)
    clean = run("signed-continuous", settings=settings + SAVE, **case)
    resumed = run("signed-resumed", settings=settings, checkpoint=clean, checkpoint_generation=2, **case)
    files = ["nodes-2.csv", "ages-2.csv", "balance-0002.csv", "points-0002-r0.csv", "fields-0002-r0.csv",
             "returned-2-0.csv"]
    for name in files:
        if not filecmp.cmp(clean / name, resumed / name, shallow=False):
            raise ValueError(f"Signed curve continuation differs in {name}")
    print("Signed curve, 10 to 20 ms: continuous and resumed node, age, work, native and FE records agree byte for byte.")


if __name__ == "__main__":
    main()
