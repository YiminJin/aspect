"""Compare ordinary mature Picard corrections with a dense physical Q1 section solve."""
import argparse
from pathlib import Path
import os
import subprocess

import numpy as np


HERE = Path(__file__).resolve().parent
STIFFNESS = .01 / 1.01  # h G /(1+h G/eta), in Pa s
DRIVE = np.array([3.25, 3.28, 3.25])  # Pa at x = 0, 1/2, 1 m
TARGET = .45  # prescribed speed (m/s) at vertex zero
STOP = 64 * np.finfo(float).eps
# Absolute budgets in Pa m for a force, m/s for a rate, or dimensionless for
# a fraction. Double precision Q8 and Q24 log moments agree within this budget
# on the eight column mesh, including the negative control at V = 0.1 m/s.
ATOL = 3.e-12
FAILURE = "Fault section Newton correction reached the minimum admissible speed."


def close(label, measured, expected, atol=ATOL):
    np.testing.assert_allclose(measured, expected, rtol=0., atol=atol, err_msg=label)


def basis(x):
    """Q1 hats on the three physical material stations, spacing 1/2 m."""
    return np.maximum(1 - np.abs(2*x[:, None] - np.arange(3)), 0.)


def equations(nodal_speed, driving, order=24):
    """Independent force and minus its speed derivative, integrated along x.

    The transverse interval is 1 m and chi=1/m throughout. The startup
    velocity gradient, parent stress and reference slip are all zero.
    """
    q, weights = np.polynomial.legendre.leggauss(order)
    x = ((np.arange(8)[:, None] + (1+q)/2) / 8).ravel()
    weights = np.tile(weights/16, 8)
    shape = basis(x)
    v = shape @ nodal_speed
    drive = shape @ driving
    resistance = 4 + np.log(v)
    force = shape.T @ (weights * (drive - STIFFNESS*v - resistance))
    scale = shape.T @ (weights * np.maximum(abs(drive), abs(resistance)))
    tangent = shape.T @ ((weights * (STIFFNESS + 1/v))[:, None] * shape)
    return force, tangent, scale


def read(directory, stem, rank):
    records = np.genfromtxt(directory / f"{stem}-{rank}.csv", delimiter=",", names=True, ndmin=1)
    if not records.size or not all(np.isfinite(records[k]).all() for k in records.dtype.names):
        raise ValueError(f"Missing or nonfinite {stem} observations on rank {rank}")
    return records


def observations(directory, ranks, drive):
    """Invert the sampled Q1 interpolation of the actual resistance arguments."""
    shapes, histories = [], []
    totals = {}
    area = 0.
    for rank in range(ranks):
        points = read(directory, "points", rank)
        x = (points["segment"] + points["xi"])/2
        shape = basis(x)
        close("startup driving stress", points["drive"], shape @ drive)
        close("normal transfer density", points["chi"], 1.)
        close("reference slip speed", points["reference_speed"], 0.)
        close("effective viscosity", points["stiffness"], STIFFNESS)
        if np.min(points["area"]) <= 0:
            raise ValueError(f"Nonpositive contribution from rank {rank}")
        area += np.sum(points["area"])
        shapes.append(shape)
        rates = read(directory, "rates", rank)
        count = len(points)
        sweeps, leftover = divmod(len(rates), count)
        if leftover:
            raise ValueError(f"Incomplete resistance evaluation on rank {rank}")
        close("sweep order", rates["sweep"], np.repeat(np.arange(sweeps), count), 0)
        close("local point order", rates["point"], np.tile(np.arange(count), sweeps), 0)
        histories.append(rates["speed"].reshape(sweeps, count))
        rows = read(directory, "residual", rank)
        close("physical row order", rows["vertex"], np.tile(np.arange(3), sweeps), 0)
        close("physical force sweeps", rows["sweep"], np.repeat(np.arange(sweeps), 3), 0)
        for name in ("force", "scale", "diagonal", "upper"):
            if name not in totals:
                totals[name] = np.zeros((sweeps, 3))
            totals[name] += rows[name].reshape(sweeps, 3)
    close("supported area, square metres", area, 1.)
    shape = np.vstack(shapes)
    speed = np.concatenate(histories, axis=1)
    nodes, _, matrix_rank, _ = np.linalg.lstsq(shape, speed.T, rcond=None)
    if matrix_rank != 3:
        raise ValueError("Missing section speed degree of freedom")
    close("observed section speed interpolation", shape @ nodes, speed.T)
    return nodes.T, totals


def accepted(directory, ranks):
    reference = read(directory, "accepted", 0)
    close("accepted timesteps", reference["step"], [0, 0, 0, 1, 1, 1], 0)
    close("accepted vertices", reference["vertex"], [0, 1, 2, 0, 1, 2], 0)
    close("accepted prescribed rate", reference["speed"][::3], TARGET, 0)
    for rank in range(1, ranks):
        if not np.array_equal(reference, read(directory, "accepted", rank)):
            raise ValueError("Different accepted section histories on the MPI ranks")
    return reference["speed"].reshape(2, 3)


def check_case(directory, ranks, mode):
    blocked = mode == "blocked"
    floor = .35 if mode == "damped" else .1
    initial = np.array([TARGET, .1 if blocked else 1., .1 if blocked else 1.])
    drive = np.ones(3) if blocked else DRIVE
    nodes, rows = observations(directory, ranks, drive)
    forces, scales = rows["force"], rows["scale"]
    close("initial rates", nodes[0], initial)
    close("kinematically held speed", nodes[:, 0], TARGET)
    if np.min(scales) <= 0:
        raise ValueError("Invalid native section stopping scale")
    scaled = np.max(abs(forces[:, 1:])/scales[:, 1:], axis=1)
    delta_error = 0.
    fractions = []
    for i, v in enumerate(nodes):
        # Use the exact initial condition for the zero-step test at the floor.
        if i == 0:
            v = initial
        force, matrix, _ = equations(v, drive)
        upper = rows["upper"][i, :-1]
        native_matrix = np.diag(rows["diagonal"][i]) + np.diag(upper, 1) + np.diag(upper, -1)
        close(f"sweep {i} physical tangent before row replacement, Pa s", native_matrix, matrix)
        close(f"sweep {i} physical force before row replacement, Pa m", forces[i], force)
        if not (matrix[0, 1] > .01 and matrix[1, 2] > .01):
            raise ValueError("Section tangent does not couple the adjacent vertices")
        # A cross-check with Q8 isolates quadrature differences at this state.
        native_rule_force, native_rule_matrix, native_rule_scale = equations(v, drive, 8)
        close("native Q8 stopping scale, Pa m", scales[i], native_rule_scale)
        close("Q8 and Q24 physical force, Pa m", native_rule_force, force)
        close("Q8 and Q24 physical tangent", native_rule_matrix, matrix)
        # Prescribed speed already equals its target. Its physical reaction
        # above survives even though its increment is identically zero.
        delta = np.r_[0., np.linalg.solve(matrix[1:, 1:], force[1:])]
        crossing = v + delta < floor
        alpha = min(1., np.min(.9*(v[crossing]-floor)/(-delta[crossing]))) if np.any(crossing) else 1.
        if blocked:
            if len(nodes) != 1 or scaled[0] <= STOP or alpha != 0 or FAILURE.encode() not in (directory/"log").read_bytes():
                raise ValueError("Expected no admissible step and the ordinary Picard failure")
            if list(directory.glob("accepted-*.csv")):
                raise ValueError("An inadmissible startup published a material step")
            print(f"{mode} np={ranks}: first free dense correction {delta[1:]}, "
                  f"fraction {alpha:g}, original prescribed reaction {force[0]:+.12g} Pa m; failed")
            return
        if i == len(nodes)-1:
            close("physical free rows at convergence, normalized", force[1:]/scales[i, 1:], 0., STOP)
        else:
            if scaled[i] <= STOP or not 0 < alpha <= 1:
                raise ValueError(f"Unexpected inner Picard step at sweep {i}")
            observed = nodes[i+1] - nodes[i]
            close(f"sweep {i} nodal increments, m/s", observed, alpha*delta)
            close(f"sweep {i} updated rates, m/s", nodes[i+1], v + alpha*delta)
            delta_error = max(delta_error, np.max(abs(observed-alpha*delta)))
            measured_row = forces[i] - native_matrix @ observed
            dense_row = force - matrix @ (alpha*delta)
            close("original linearized rows at measured increment, Pa m", measured_row, dense_row)
            if i == 0:
                print(f"{mode} np={ranks}: first linearized prescribed reaction {measured_row[0]:+.12g} Pa m "
                      f"(dense {dense_row[0]:+.12g})")
            fractions.append(alpha)
    if len(nodes) < 3 or scaled[-1] > STOP or min(nodes[:, 1:].ravel()) < floor - ATOL:
        raise ValueError("Expected convergence at the first accepted free residual below 64 epsilon")
    # The signed physical row at the prescribed station changes sign while
    # solving for the neighboring free rates at this immutable bulk iterate.
    if not forces[0, 0] < -.01 or not forces[-1, 0] > .001:
        raise ValueError("Missing signed reaction of the kinematic constraint")
    if (mode == "damped") != (fractions[0] < 1) or 1 not in fractions:
        raise ValueError("Unexpected safeguard activation")
    print(f"{mode} np={ranks}: {len(fractions)} corrections; first updated speeds {nodes[1]}, "
          f"last speeds {nodes[-1]}, max increment defect {delta_error:.3g} m/s, "
          f"reaction {forces[0,0]:+.12g} -> {forces[-1,0]:+.12g} Pa m, "
          f"last scaled free residual {scaled[-1]:.3g}")
    return nodes, fractions[0], accepted(directory, ranks)


def run(exe, plugin, directory, ranks, mode, mpi):
    directory.mkdir(parents=True)
    overrides = {"full": "", "damped": "set Minimum speed = .35",
                 "blocked": "set Initial slip rate = .1\n    set Initial label shear tractions = 1, 1, 1"}
    prm = directory / "case.prm"
    prm.write_text(f"""include {HERE}/section.prm
set Additional shared libraries = {plugin}
set Output directory = {directory}
subsection Material model
  subsection Phase field fault
    {overrides[mode]}
  end
end
""")
    command = ([mpi, "-np", str(ranks)] if ranks != 1 else []) + [exe, prm]
    env = os.environ | dict.fromkeys(("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "DEAL_II_NUM_THREADS"), "1")
    env["ASPECT_SOURCE_DIR"] = str(HERE.parents[2])
    with (directory/"log").open("w") as stream:
        status = subprocess.run(command, env=env, stdout=stream, stderr=subprocess.STDOUT, timeout=180)
    if (status.returncode != 0) != (mode == "blocked"):
        raise RuntimeError(f"Unexpected ASPECT exit {status.returncode}; see {directory/'log'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("aspect", "plugin", "work"):
        parser.add_argument(name, type=lambda p: Path(p).resolve())
    parser.add_argument("--mpiexec", default="mpiexec")
    parser.add_argument("--ranks", nargs="+", type=int, default=[1, 2])
    parser.add_argument("--inspect", action="store_true")
    args = parser.parse_args()
    reference = {}
    for ranks in args.ranks:
        results = {}
        for mode in ("full", "damped", "blocked"):
            directory = args.work/f"{mode}-{ranks}"
            if not args.inspect:
                run(args.aspect, args.plugin, directory, ranks, mode, args.mpiexec)
            results[mode] = check_case(directory, ranks, mode)
            if mode != "blocked":
                nodes, _, labels = results[mode]
                if mode in reference:
                    close("MPI section iterates", nodes, reference[mode][0])
                    close("MPI accepted section rates", labels, reference[mode][1])
                reference[mode] = nodes, labels
        # The low-floor twin observes the production full increment. Use it
        # to measure the actual fraction, without importing a solver fraction.
        full, _, full_history = results["full"]
        damped, expected, damped_history = results["damped"]
        increment = (full[1] - full[0])[1:]
        close("initial physical state of the safeguard twins", full[0], damped[0])
        if np.min(abs(increment)) < .1 or min(full[1, 1:]) >= .35:
            raise ValueError("The full correction must cross the higher floor")
        actual = (damped[1] - damped[0])[1:] / increment
        close("actual fraction at both adjacent free vertices", actual, expected)
        close("full and damped accepted histories", full_history, damped_history)
        print(f"twins np={ranks}: measured full increments {increment} m/s, "
              f"observed fractions {actual}, dense fraction {expected:.12g}; "
              f"accepted at 0.025 s {damped_history[-1]} m/s")


if __name__ == "__main__":
    main()
