"""Check the native crack-law identity by resuming a 5 ms growing checkpoint."""
import argparse
import math
import os
from pathlib import Path
import shutil
import subprocess

from compare import continuation
from parameter_file import subsection


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("aspect", "legacy_aspect", "destination"):
        parser.add_argument(name, type=lambda p: Path(p).resolve())
    args = parser.parse_args()
    args.destination.mkdir(parents=True)
    seed = Path(__file__).with_name("growing_seed.prm").resolve()
    env = dict(os.environ, OMP_NUM_THREADS="1", DEAL_II_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")

    def run(name, executable, law, strength, checkpoint=None, saved_law=None):
        case = args.destination / name
        case.mkdir()
        output = case / "output"
        settings = (f"include {seed}\nset End time = .010\nset Output directory = {output}\n"
                    + subsection("Phase field", f"set Crack geometry = {law}")
                    + subsection("Material model", subsection("Phase field fault", f"set Cohesion = {strength:.17g}")))
        restart = ""
        if checkpoint:
            shutil.copytree(checkpoint / "restart/02", output / "restart/02")
            settings += "\nset Resume computation = true\n"
            restart = "\nset Resume checkpoint = 2"
        settings += subsection("Checkpointing", "set Steps between checkpoint = 1\nset Number of checkpoints to keep = 4" + restart)
        prm = case / "input.prm"
        prm.write_text(settings)
        with (case / "log").open("w") as log:
            result = subprocess.run([executable, prm], cwd=case, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=120)
        if saved_law:
            diagnostic = f"Growing fault crack geometry changed from {saved_law} in the checkpoint to {law} in the input."
            if not result.returncode or diagnostic not in " ".join((case / "log").read_text().split()):
                raise ValueError(f"{name}: missing diagnostic {diagnostic!r}")
            if list(output.glob("balance-*.csv")):
                raise ValueError(f"{name}: published a step with an incompatible checkpoint")
            print(f"{name}: {diagnostic}")
        else:
            result.check_returncode()
        return output

    # Hold Gc, ell, G, eta and all other numerical signature entries fixed.
    # These two input strengths give exactly equal m on this IEEE double fixture.
    k_at1 = 26.6666666667 / ((8 / 3) * .25)
    k_czm = 26.6666666667 / (math.pi * .25)
    m_at1 = k_at1 * 2 * 1.e6 / 1000**2
    c_czm = math.sqrt(k_czm * 2 * 1.e6 * 2 / m_at1)
    m_czm = k_czm * 2 * 1.e6 * 2 / (c_czm * c_czm)
    if m_czm != m_at1:
        raise ValueError(f"Matched-signature fixture produced m={m_czm} and {m_at1}")
    print(f"AT1 c=1000 Pa, CZM c={c_czm:.17g} Pa, common m={m_at1:.17g}")
    legacy = run("legacy-AT1", args.legacy_aspect, "AT1", 1000.)
    modern = run("named-AT1", args.aspect, "AT1", 1000.)
    czm = run("named-CZM", args.aspect, "CZM", c_czm)
    for name, parent, law, strength in (("legacy", legacy, "AT1", 1000.), ("AT1", modern, "AT1", 1000.),
                                        ("CZM", czm, "CZM", c_czm)):
        resumed = run(f"resume-{name}", args.aspect, law, strength, parent)
        continuation(parent, resumed, [2])
    run("legacy-to-CZM", args.aspect, "CZM", c_czm, legacy, "AT1")
    run("AT1-to-CZM", args.aspect, "CZM", c_czm, modern, "AT1")
    run("CZM-to-AT1", args.aspect, "AT1", 1000., czm, "CZM")


if __name__ == "__main__":
    main()
