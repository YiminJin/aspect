"""Run and compare the ordinary packaged solver on the archived shared-node crops."""
import argparse
import math
import os
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np


VP = 1e-9
DT = 20000
FIELDS = "id s x y rate age slip shear raw filtered integral".split()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def run(args):
    source = args.reference
    dest = args.output.resolve()
    dest.mkdir(parents=True, exist_ok=False)
    for name in ("junction.prm", "stations.txt"):
        shutil.copyfile(source/name, dest/name)
    package = args.package.resolve()
    shutil.copyfile(package/"production.prm", dest/"production.prm")
    table = np.loadtxt(dest/"stations.txt", skiprows=1)
    middle = len(table)//2
    # The geometric center of the archived age perturbation is the shared node.
    cutoff = math.dist(table[0, 1:3], table[middle, 1:3])
    selection = "BP3 deep creep" if source.name.startswith("B-") else "none"
    run_prm = f"""include junction.prm
set Additional shared libraries = {package}/plugins/libbp3_qd.so, {args.probe.resolve()}
set End time = 160000
subsection Material model
  subsection Phase field fault
    set Slip speed prescription = {selection}
    set Deep creep start arclength = {cutoff:.17g}
  end
end
subsection Postprocess
  set List of postprocessors = BP3 stations, BP3 first event profiles, velocity statistics, visualization, fault slip output, junction balance
end
"""
    if source.name.endswith("fine"):
        run_prm += "subsection Mesh refinement\n set Initial global refinement = 5\nend\n"
    (dest/"run.prm").write_text(run_prm)
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1", DEAL_II_NUM_THREADS="1")
    with (dest/"run.log").open("x") as log:
        subprocess.run([args.mpi, "-n", "2", package/"plugins/aspect-release", "run.prm"],
                       cwd=dest, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)


def profile(path, step):
    with (path/f"fault-profile-{step:07d}.txt").open() as stream:
        require(float(stream.readline().split()[-1]) == step*DT, f"Unexpected clock at step {step} in {path}")
        stream.readline()
        header = ("id s_m x_m y_m rate_m_s age_s slip_m shear_Pa "
                  "raw_compression_Pa friction_compression_Pa normal_integral_m").split()
        require(stream.readline().split() == header, f"Wrong profile header in {path}")
        data = np.loadtxt(stream)
    require(np.isfinite(data).all() and data.shape[1] == len(FIELDS), f"Invalid data at step {step} in {path}")
    np.testing.assert_array_equal(data[:, 0], np.arange(len(data)))
    return data


def check(args):
    src, dest = args.reference/"output", args.output/"output"
    constrained = args.reference.name.startswith("B-")
    max_diff = np.zeros(len(FIELDS))
    max_free = max_row_error = max_deep_error = 0.
    previous = None
    log = (args.output/"run.log").read_text()
    logged_norms = []
    for segment in re.split(r"^\*\*\* Timestep \d+:", log, flags=re.M)[1:]:
        section = re.findall(r"section ([^ ]+) \(target 1e-12\)", segment)
        require(section, "Missing Newton residual")
        logged_norms.append(float(section[-1]))
    require(len(logged_norms) == 9 and all(x < 1e-12 for x in logged_norms), f"Newton residuals {logged_norms}")
    for step in range(9):
        ref, data = (profile(path, step) for path in (src, dest))
        n = len(ref)
        j = n//2
        require(n == (233 if args.reference.name.endswith("fine") else 117), "Unexpected material station count")
        free = slice(0, j if constrained else n)
        diff = np.abs(data-ref).max(axis=0)
        max_diff = np.maximum(max_diff, diff)
        tolerances = [0, 1e-11, 1e-11, 1e-11, 1e-20, 2e-6, 2e-15, 2e-6, 2e-6, 2e-6, 2e-6]
        require(np.all(diff <= tolerances), f"Frame {step} differences {dict(zip(FIELDS, diff))}")
        if constrained:
            np.testing.assert_array_equal(data[j:, 4], VP)
        if previous is None:
            np.testing.assert_array_equal(data[:, 6], 0.)
        else:
            v, age, slip = data[:, 4:7].T
            z = -DT*v/.008
            np.testing.assert_allclose(age, previous[:, 5]*np.exp(z) - (.008/v)*np.expm1(z), rtol=0, atol=1e-7)
            np.testing.assert_allclose(slip, previous[:, 6]+DT*v, rtol=0, atol=2e-17)
        previous = data
        old = np.genfromtxt(src/f"junction-{step}.csv", delimiter=",", names=True)
        rows = np.genfromtxt(dest/f"balance-{step}.csv", delimiter=",", names=True)
        require(all(np.isfinite(rows[name]).all() for name in rows.dtype.names), f"Nonfinite Q8 data at step {step}")
        np.testing.assert_array_equal(rows["id"], ref[:, 0])
        np.testing.assert_array_equal(rows["deep_Q8_count"], old["deep_Q8_count"])
        require(np.min(rows["scale_Pa_m"]) > 0 and np.min(rows["deep_Q8_count"]) > 0, "Unresolved rows")
        norm = abs(rows["row_Pa_m"]/rows["scale_Pa_m"])
        max_free = max(max_free, max(norm[free]))
        err = abs((rows["row_Pa_m"]-old["row_Pa_m"])/old["scale_Pa_m"])
        max_row_error = max(max_row_error, max(err))
        max_deep_error = max(max_deep_error, max(rows["deep_rate_error_m_s"]))
    require(max_free < 1e-12 and max_row_error < 1e-12, f"Free residual {max_free}, row difference {max_row_error}")
    if constrained:
        require(max_deep_error < 3e-25, f"Deep speed error {max_deep_error} m/s")
    print(f"{args.reference.name} frames=9 IDs={n} Q8 deep points={rows['deep_Q8_count'][0]:.0f}")
    print("Maximum absolute differences by column", dict(zip(FIELDS, map(float, max_diff))))
    print(f"Independent max relative free residual {max_free:.10g}, max row difference / old scale {max_row_error:.10g}, "
          f"solver max {max(logged_norms):.10g}, deep max |V-Vp| {max_deep_error:.10g} m/s")
    print("Final rates (j-2,j-1,j)/Vp", *data[j-2:j+1, 4]/VP)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["run", "check"])
    p.add_argument("reference", type=Path, help="Original A/B-coarse/fine run directory")
    p.add_argument("output", type=Path, help="Fresh replay directory")
    p.add_argument("--package", type=Path, help="Unpacked bp3 with built plugins")
    p.add_argument("--probe", type=Path, help="Built junction_balance shared library")
    p.add_argument("--mpi", default="/opt/openmpi/5.0.6/bin/mpiexec")
    args = p.parse_args()
    if args.mode == "run":
        if args.package is None or args.probe is None:
            p.error("run requires --package and --probe")
        run(args)
    check(args)


if __name__ == "__main__":
    main()
