"""Exercise signed resistance and publication on the stationary nodal pilot."""

import argparse
import filecmp
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np

from check import records
from check_finite_slip import frame
from run import H, KNOT, M, shape
from signed_reference import DC, SEED, age, law, stations


def run(executable, signed_prm, case, settings, checkpoint=None):
    case.mkdir()
    output = case.resolve() / "output"
    if checkpoint:
        shutil.copytree(checkpoint, output / "restart/02")
        settings += """set Resume computation = true
subsection Checkpointing
  set Resume checkpoint = 2
end
"""
    deck = f"""include {signed_prm}
set Output directory = {output}
subsection Geometry model
  subsection Box
    set X repetitions = 16
    set Y repetitions = 8
  end
end
"""
    (case / "case.prm").write_text(deck + settings)
    with (case / "log").open("w") as log:
        subprocess.run([executable, "case.prm"], cwd=case, stdout=log, stderr=subprocess.STDOUT, check=True)
    return output


def compare(clean, other, files):
    for name in files:
        if not filecmp.cmp(clean / name, other / name, shallow=False):
            raise ValueError(f"{name} differs between {clean} and {other}")


def check_cubic(output):
    nodes = records(output / "nodes-1.csv")
    velocity, traction = nodes["V"], nodes["f"]
    # Integrate the signed polynomial with a higher-order rule in physical arclength.
    moments = np.zeros_like(velocity)
    for positions, weights in stations(velocity, 5, panels=1):
        basis = shape(positions)
        rate = basis @ velocity
        moments += basis.T @ (weights * (30000*rate + 1e6*rate**3))
    np.testing.assert_allclose(M @ traction, moments, rtol=1e-12, atol=1e-10)
    assert np.max(abs(moments - 30000*M @ velocity)) > 1.

    trial = records(output / "trial-0.csv")
    returned = records(output / "returned-1-0.csv")
    for key in ("cell", "q"):
        np.testing.assert_array_equal(trial[key], returned[key])
    _, _, basis = frame(trial["x"], trial["y"], 0.)
    increments = trial["area"] * returned["signed_shear"]
    np.testing.assert_allclose(basis.T @ increments / (2*H), M @ velocity, rtol=1e-12, atol=2e-13)
    work = 2*H * traction @ M @ velocity
    np.testing.assert_allclose(increments @ (basis @ traction), work, rtol=0, atol=1e-10)
    np.testing.assert_allclose(records(output / "balance-0001.csv")["Df"], work, rtol=0, atol=1e-10)
    errors = records(output / "curve-tangent.csv")["relative_error"]
    assert np.any((errors[:-1] <= 1e-6) & (errors[1:] <= 1e-6))
    print("Cubic resistance, maximum moment defect (Pa m), work (J/m), best centered error",
          max(abs(M @ traction - moments)), work, min(errors))


def check_predictions(output):
    # Rebuild the station coordinates from the reference rule, independently
    # of the exported station positions and of the controller's limiting ID.
    basis = np.vstack([shape(s) for s, _ in stations(SEED, 8, panels=4)])
    parent_age = basis @ SEED
    parent_rate = np.zeros(len(basis))
    slip = np.zeros(len(KNOT))
    trials = np.loadtxt(output / "rate-predictions.txt").reshape(3, len(basis), 5)
    log = (output.parent / "log").read_text()
    assert log.count("Repeating the current time step") == 1
    reports = [dict(re.findall(r"(\w+)=(\S+)", line)) for line in log.splitlines()
               if "Fault timestep at" in line]
    reports = [row for row in reports if float(row["dt"]) > 0.]
    wrong_age_error = 0.
    for step, published, observed, report in zip((1, 1, 2), (False, True, True), trials, reports, strict=True):
        nodes = records(output / f"nodes-{step}.csv")
        ages = records(output / f"ages-{step}.csv")
        rate = basis @ nodes["V"]
        midpoint = age(rate, parent_age, H)
        endpoint = age(rate, parent_age, 2*H)
        np.testing.assert_array_equal(observed[:, 0], step)
        np.testing.assert_array_equal(observed[:, 1], np.arange(len(basis)))
        np.testing.assert_allclose(observed[:, 2], parent_rate, rtol=1e-13, atol=5e-16)
        np.testing.assert_allclose(observed[:, 3], rate, rtol=1e-13, atol=5e-16)
        np.testing.assert_array_equal(observed[:, 4], ages["parent"])
        for key, expected in (("parent", parent_age), ("midpoint", midpoint), ("endpoint", endpoint)):
            np.testing.assert_allclose(ages[key], expected, rtol=1e-10, atol=1e-11)
        np.testing.assert_allclose(ages["traction"], law(rate, midpoint), rtol=1e-12, atol=1e-10)

        limiting = np.argmax(abs(rate))
        assert report["criterion"] == "slip" and int(report["id"]) == limiting
        assert "retry_id" not in report and float(report["dt"]) == 2*H
        np.testing.assert_allclose(float(report["raw_limit"]), .6*DC / abs(rate[limiting]), rtol=1e-13)
        np.testing.assert_allclose(float(report["slip_fraction"]), 2*H*abs(rate[limiting])/DC, rtol=1e-13)
        age_changes = abs(np.log(endpoint / parent_age))
        assert int(report["age_id"]) == np.argmax(age_changes)
        np.testing.assert_allclose(float(report["abs_log_age"]), max(age_changes), rtol=1e-13)
        print("Completed step, published, limiting station, limit (s)", step, published, limiting, report["raw_limit"])

        # Across a reversal, averaging magnitudes first suppresses cancellation.
        wrong = age(basis @ abs(nodes["V"]), parent_age, 2*H)
        wrong_age_error = max(wrong_age_error, max(abs(wrong - ages["endpoint"])))
        if published:
            slip += 2*H * nodes["V"]
            np.testing.assert_allclose(nodes["slip"], slip, rtol=1e-13, atol=1e-16)
            parent_age, parent_rate = endpoint, rate

    np.testing.assert_array_equal(trials[0], trials[1])
    assert wrong_age_error > 1e-3
    print("Maximum endpoint age error taking magnitudes first (s)", wrong_age_error)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("signed_prm", type=Path, help="Stationary signed 45 degree pilot deck at 10 ms")
    parser.add_argument("output", type=Path)
    parser.add_argument("--checkpoint", type=Path, help="Pre-change 16 by 8 checkpoint generation at 10 ms")
    args = parser.parse_args()
    args.output.mkdir(parents=True)

    def pilot(name, settings, checkpoint=None):
        return run(args.executable.resolve(), args.signed_prm.resolve(), args.output / name, settings, checkpoint)

    cubic = pilot("cubic", """subsection Material model
  subsection Phase field fault
    set Resistance law = cubic pilot resistance
    set Initial curve vertex ages =
  end
end
""")
    check_cubic(cubic)
    controller = """set End time = .02
subsection Time stepping
  set List of model names = fault RSF
  subsection Fault RSF
    set Maximum slip fraction = .6
    set Maximum logarithmic state change = 1
    set Report timestep limits = true
  end
end
"""
    clean = pilot("clean", controller)
    repeated = pilot("repeat", controller.replace("= fault RSF", "= fault RSF, repeat nodal step"))
    check_predictions(repeated)
    files = {path.name for path in clean.glob("*.csv")}
    assert files == {path.name for path in repeated.glob("*.csv")}
    compare(clean, repeated, files)
    if args.checkpoint:
        resumed = pilot("resumed", controller, args.checkpoint)
        compare(clean, resumed, ["nodes-2.csv", "ages-2.csv", "balance-0002.csv", "fields-0002-r0.csv",
                                 "points-0002-r0.csv", "returned-2-0.csv"])
        print("Pre-change checkpoint agrees with the clean endpoint at 20 ms.")


if __name__ == "__main__":
    main()
