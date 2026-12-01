"""Independently integrate the granite wall predictor and check its accepted startup."""
import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from vtkmodules.util.numpy_support import vtk_to_numpy
from vtkmodules.vtkIOXML import vtkXMLUnstructuredGridReader


def initial_pressure_residual(folder):
    """Integrate -q div(h u_wall) on the actual initial Cartesian mesh, in m²."""
    reader = vtkXMLUnstructuredGridReader()
    piece, = folder.glob("solution/solution-00000.*.vtu")
    reader.SetFileName(str(piece))
    reader.Update()
    grid = reader.GetOutput()
    np.testing.assert_array_equal(vtk_to_numpy(grid.GetPointData().GetArray("velocity")), 0.)
    points = vtk_to_numpy(grid.GetPoints().GetData()).astype(float).reshape(-1, 3, 3, 3)[..., :2]
    if len(points) != 738:
        raise ValueError("Expected the 738-cell granite startup")

    # An x-displacement is prescribed on all four walls; every free incoming
    # velocity coefficient is zero. Interpolate hanging Q2 nodes from the
    # neighboring coarse edge. Push Q1 midpoint tests back to its two corners.
    height = 0.75
    def displacement(point):
        x, y = point
        on_wall = x in (0., 1.5) or y in (0., height)
        return 3.75e-6 * 0.001 * (y - height / 2) / height if on_wall else 0.

    values = {tuple(p): displacement(p) for p in points.reshape(-1, 2)}
    corners = {tuple(p) for p in points[:, ::2, ::2].reshape(-1, 2)}
    parents = {}
    for cell in sorted(points, key=lambda p: p[0, 2, 0] - p[0, 0, 0], reverse=True):
        for edge in (cell[0], cell[2], cell[:, 0], cell[:, 2]):
            a, m, b = map(tuple, edge)
            if m in corners:
                parents[m] = (a, b)
            for i in (0.25, 0.75):
                node = tuple(edge[0] + i * (edge[2] - edge[0]))
                if node in values:
                    values[node] = ((1-i)*(1-2*i)*values[a] + 4*i*(1-i)*values[m]
                                    + i*(2*i-1)*values[b])

    # Integrals on [0,1] of each linear test times the quadratic basis
    # (y) or its derivative (x). The x cell width cancels the derivative.
    mass = np.array([[1, 2, 0], [0, 2, 1]]) / 6
    deriv = np.array([[-5, 4, 1], [-1, -4, 5]]) / 6
    rows = defaultdict(float)
    for cell in points:
        xcoeff = np.array([[values[tuple(node)] for node in row] for row in cell])
        height_cell = cell[2, 0, 1] - cell[0, 0, 1]
        local = -height_cell * (mass @ xcoeff @ deriv.T)
        for corner, value in zip(cell[::2, ::2].reshape(-1, 2), local.flat):
            row = tuple(corner)
            targets = parents.get(row, (row,))
            for target in targets:
                rows[target] += value / len(targets)
    return np.linalg.norm(list(rows.values()))


def check_startup(folder, reference):
    log = (folder / "log.txt").read_text()
    blocks = re.split(r"\*\*\* Timestep (\d+):", log)
    steps = dict(zip(map(int, blocks[1::2]), blocks[2::2]))
    if "Repeating the current time step" in log or not set(range(9)).issubset(steps):
        raise ValueError("Missing clean startup")
    rows = r"Midpoint continuity (before|after) projection: residual ([^ ]+) m\^2, unsigned assembly scale ([^ ]+) m\^2"
    for step in range(1, 9):
        block = steps[step]
        checks = [(stage, float(r), float(s)) for stage, r, s in re.findall(rows, block)]
        if not checks or checks[0][0] != "before":
            raise ValueError(f"Missing incoming divergence at step {step}")
        _, defect, scale = checks[0]
        needs_projection = defect > 64 * np.finfo(float).eps * scale
        expected = ["before", "after"] if needs_projection else ["before"]
        if [stage for stage, _, _ in checks] != expected:
            raise ValueError(f"Incorrect projection decision at step {step}")
        if step == 1:
            independent = initial_pressure_residual(folder)
            np.testing.assert_allclose(defect, independent, rtol=5e-6, atol=0)  # printed precision
            if not needs_projection or checks[-1][1] > 64*np.finfo(float).eps*checks[-1][2]:
                raise ValueError("First wall predictor was not restored to weak continuity")
        if step == 6 and needs_projection:
            raise ValueError("Roundoff-sized predictor was projected at the stock failure")
        data = np.loadtxt(folder / f"granite-strips-{step:04d}.csv", delimiter=",", skiprows=1)
        np.testing.assert_array_equal(data[:, 1], np.arange(48))
        np.testing.assert_allclose(data[:, 0], float(reference[step]["endpoint_s"]), rtol=0, atol=1e-14)
        np.testing.assert_allclose(data[35, 4]*1e6, float(reference[step]["near_um_s"]), rtol=1e-10, atol=1e-10)
    print(f"{folder}: first weak residual {independent:.12g} m²; step 8 at {data[0,0]*1e6:.12g} µs")


def check_survey(folder, reference):
    """Compare the larger-ceiling native output to the packaged 31-step run."""
    files = sorted(folder.glob("granite-strips-*.csv"))
    if len(files) != len(reference) + 1:
        raise ValueError(f"{folder}: wrong number of accepted outputs")
    max_rate_error = 0.
    for step, path in enumerate(files[1:], 1):
        truth = reference[step]
        data = np.loadtxt(path, delimiter=",", skiprows=1)
        np.testing.assert_array_equal(data[:, 1], np.arange(48))
        np.testing.assert_allclose(data[:, 0], float(truth["endpoint_s"]), rtol=0, atol=1e-14)
        peak = np.argmax(data[:, 4])
        np.testing.assert_equal(peak, int(truth["peak_id"]))
        rates = data[[35, peak], 4] * 1e6
        expected = [float(truth[k]) for k in ("near_um_s", "peak_um_s")]
        np.testing.assert_allclose(rates, expected, rtol=1e-10, atol=1e-10)
        max_rate_error = max(max_rate_error, np.max(abs(rates - expected)))
        np.testing.assert_allclose(data[35, 5], float(truth["slip_near_m"]), rtol=1e-10, atol=1e-18)
        np.testing.assert_allclose(data[35, 6], float(truth["age_near_s"]), rtol=0, atol=3e-13)
    print(f"{folder}: {len(reference)} accepted records; max near/peak speed difference "
          f"{max_rate_error:.4g} µm/s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, nargs="+")
    parser.add_argument("--reference", type=Path, default=Path(__file__).resolve().parents[1]
                        / "friction-solvers/accepted_steps.csv")
    parser.add_argument("--through-25ms", action="store_true", help="Also check the full 1.25 ms schedule")
    args = parser.parse_args()
    with args.reference.open() as f:
        reference = {int(r["step"]): r for r in csv.DictReader(f) if r["case"] == "lagged-1250"}
    for folder in args.output:
        check_startup(folder, reference)
        if args.through_25ms:
            check_survey(folder, reference)
