"""Read-only check of the saved BP3 data. The argument is the August bp3 directory."""
import hashlib
import sys
from pathlib import Path

import numpy as np
from vtkmodules.util.numpy_support import vtk_to_numpy
from vtkmodules.vtkIOXML import vtkXMLUnstructuredGridReader

from profiles import G, compliance, fracture_energy, length, lookup, peak

normal = np.array([np.sqrt(3)/2, .5])
tangent = np.array([-.5, np.sqrt(3)/2])
center = np.array([50000., 35000.]) + tangent * (35000./tangent[1] - 8000.)


def read(path, name, number, fields, digest):
    pieces = []
    for file in sorted((path/name).glob(f"{name}-{number:05}.????.vtu")):
        digest.update(file.read_bytes())
        reader = vtkXMLUnstructuredGridReader()
        reader.SetFileName(str(file))
        reader.Update()
        output = reader.GetOutput()
        xy = vtk_to_numpy(output.GetPoints().GetData())[:, :2].astype(float)
        local = xy-center
        keep = (abs(local @ tangent) < 300) & (abs(local @ normal) < 600)
        values = [vtk_to_numpy(output.GetPointData().GetArray(field)) for field in fields]
        pieces.append(np.column_stack([xy] + values)[keep])
    assert len(pieces) == 4
    return np.vstack(pieces)


def sample(path, number, digest):
    nodes = read(path, "solution", number, ["phase_field", "core_phase_field", "p"], digest)
    particles = read(path, "particles", number,
                     ["id", "slip_rate", "slip_state", "cohesive_force", "friction_coefficient",
                      "ve_stress_0", "ve_stress_1", "ve_stress_2"], digest)
    points = particles[:, :2] - center
    keep = (abs(points @ tangent) < 100) & (abs(points @ normal) < 450)
    held = particles[keep]
    held = held[held[:, 2].argsort()]
    h = 10000. / 256
    # The 39.0625 m patch is uniformly refined. Pick original Q1 corners
    # from the visualization grid, skipping inserted edge and center nodes.
    fields = {tuple(np.rint(row[:2]/h).astype(int)): row[2:] for row in nodes
              if np.max(abs(row[:2]/h - np.rint(row[:2]/h))) < .001}
    corner = np.floor(held[:, :2]/h).astype(int)
    u, v = (held[:, :2]/h - corner).T
    interpolated = np.zeros((len(held), 3))
    for i, wx in enumerate([1-u, u]):
        for j, wy in enumerate([1-v, v]):
            values = np.array([fields[x+i, y+j] for x, y in corner])
            interpolated += (wx*wy)[:, None] * values
    return np.column_stack([held, interpolated])


def distribution(values):
    return " ".join(f"{x:.7g}" for x in np.percentile(values, [0, 5, 50, 95, 100]))


def startup(data, error):
    """Identify whether the initial stored field represents shear or H times shear."""
    x, y, ids, rate, age, force, mu, xx, yy, xy, damage, core, pressure = data.T
    worst = np.argmax(abs(error))
    print("largest startup residual: id, x, y, d, core, Pa",
          ids[worst], x[worst], y[worst], damage[worst], core[worst], error[worst])
    H = compliance(damage)
    fraction = -np.expm1(-4.e6*G/1.e22)
    added = 1.e22*fraction*rate*H/lookup(core)
    incoming = (force-added)/(1-fraction)

    def stationary_shear(height):
        return np.sqrt(2*G*fracture_energy/(np.pi*length)
                       * (2-height)*height/compliance(height))

    generated = stationary_shear(core)
    print("H", distribution(H))
    print("stationary_shear_Pa", distribution(generated))
    print("plugin_shear_Pa", stationary_shear(peak))
    print("recovered_initial_C_Pa", distribution(incoming))
    print("C_minus_shear_Pa", distribution(incoming-generated))
    print("C_minus_H_shear_Pa", distribution(incoming-H*generated))
    print("initial_C_divided_by_H_Pa", distribution(incoming/H))
    assert max(abs(incoming-generated)) < 100.
    assert np.median(abs(incoming-H*generated)) > 1.e6


def examine(path, number, parent=None):
    digest = hashlib.sha256()
    data = sample(path, number, digest)
    print(path.name, number, len(data), digest.hexdigest())
    x, y, ids, rate, age, cohesive, mu, xx, yy, xy, damage, core, pressure = data.T
    assert len(np.unique(ids)) == len(ids)
    H = compliance(damage)
    local_I = lookup(core)
    tau = (yy-xx)*np.sqrt(3)/4 + xy/2
    resolved = pressure - .75*xx - .25*yy - np.sqrt(3)*xy/2
    required = tau - cohesive/H - 4.624e6*rate
    predicted = .01*np.arcsinh(rate/2.e-6 * np.exp((.6 + .015*np.log(age*1.e-6/.008))/.01))
    assert np.max(abs(predicted-mu)) < 1.e-7
    for key, values in dict(phase=damage, core=core, K_MPa_m=G/local_I/1.e6, V_m_s=rate,
                            age_s=age, Vtheta_Dc=rate*age/.008, projected_MPa=resolved/1.e6,
                            fixed_error_Pa=required-mu*50.e6, projected_error_Pa=required-mu*resolved).items():
        print(key, distribution(values))
    if number == 0:
        startup(data, required-mu*50.e6)
    if parent is None:
        return data
    assert np.array_equal(parent[:, 2], ids)
    duration = np.loadtxt(path/"statistics", usecols=2)[1]
    eta = 1.e22
    factor = -np.expm1(-duration*G/eta)
    elastic = (cohesive - (1-factor)*parent[:, 5]) / (H*rate*duration)
    expected = eta*factor / (duration*local_I)
    print("step_s", duration)
    print("increment_MPa_m", distribution(elastic/1.e6))
    print("increment_abs_relative_error", distribution(abs(elastic/expected-1)))
    assert np.max(abs(elastic/expected-1)) < .02
    # Finite difference at a fixed accepted parent. Include the age
    # response separately from the frozen-age scalar return derivative.
    def resistance(log_change, update):
        v = rate * np.exp(log_change)
        travel = duration*v/.008
        theta = parent[:, 4]*np.exp(-travel) - .008*np.expm1(-travel)/v if update else age
        coefficient = .6 + .015*np.log(theta*1.e-6/.008)
        friction = .5e6*np.arcsinh(v/2.e-6 * np.exp(coefficient/.01))
        spring = ((1-factor)*parent[:, 5] + eta*factor*v*H/local_I)/H
        return friction + 4.624e6*v + spring

    step = 1.e-4
    for update in [False, True]:
        slope = (resistance(step, update)-resistance(-step, update))/(2*step)
        print("age_updated" if update else "age_frozen", "dR_dlogV_Pa", distribution(slope))
        if not update:
            assert np.max(abs(slope-(.5e6 + 4.624e6*rate + duration*expected*rate))) < .001
    travel = duration*rate/.008
    age_rebuilt = parent[:, 4]*np.exp(-travel) - .008*np.expm1(-travel)/rate
    print("age_abs_relative_error", distribution(abs(age_rebuilt/age-1)))
    assert np.max(abs(age_rebuilt/age-1)) < 1.e-6


if __name__ == "__main__":
    root = Path(sys.argv[1])
    early = root/"output-tmp3"
    late = root/"output_tacc"
    for file in [early/"original.prm", early/"parameters.prm", early/"log.txt",
                 early/"statistics", late/"original.prm", late/"parameters.prm",
                 late/"log.txt", root/"plugin/bp3.cc"]:
        print(file.relative_to(root), hashlib.sha256(file.read_bytes()).hexdigest())
    print("Distributions are min, p05, median, p95, max")
    initial = examine(early, 0)
    examine(early, 1, initial)
    examine(late/"output-00160", 160)
