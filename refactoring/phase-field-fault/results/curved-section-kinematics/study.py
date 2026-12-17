"""Independent Cartesian, face and tangential observations on three fixed strips."""
import csv
from math import pi
from pathlib import Path
import sys

import numpy as np
from numpy.polynomial.legendre import leggauss

from cartesian import measure
from geometry import Tube, amplitude, dot, omega, width


angles = 2*pi*(np.arange(97)+.23)/97


def save(folder, name, rows):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / (name+".csv")).open("w", newline="") as stream:
        table = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        table.writeheader()
        table.writerows(rows)


def peak(values):
    return np.max(abs(values))


def differentiate(function, h):
    return (8*(function(h)-function(-h))-(function(2*h)-function(-2*h)))/(12*h)


def smooth(tube, case, u, w, step):
    z, weights = leggauss(24)
    z, dz = w*z, w*weights
    _, m, n, _ = tube.frame(u)
    curvature = tube.curvature(u)[0]
    J = 1-curvature*z
    xy = tube.points(u, z)
    dx, dy = [differentiate(lambda t: tube.cartesian(xy+t*axis, case), step)
              for axis in np.eye(2)]
    gradient = np.stack((dx, dy), axis=-1)
    strain = gradient+gradient.swapaxes(-1, -2)
    gamma = np.einsum("...i,...ij,...j->...", m, strain, n)
    div = dx[..., 0]+dy[..., 1]
    total = (gamma/J) @ dz
    theory, extra = tube.normal_rate(u, z, case)
    normal = theory @ dz
    faces = tube.faces(u[:, 0], w, case)

    # Independent derivative of the entire weighted integral, including J_s.
    def weighted(offset):
        t = u+offset
        v = tube.velocity(t, z, case)
        return (dot(tube.frame(t)[2], v)/(1-tube.curvature(t)[0]*z)**2) @ dz

    outside = differentiate(weighted, step/.1)/tube.frame(u)[3][:, 0]
    assert peak(outside-normal-extra @ dz) < 2.e-11
    return faces, total, normal, outside, gamma, J, z, dz, peak(div), peak(outside-normal-extra @ dz)


def splits(tube, values):
    faces, total, normal, _, gamma, J, z, dz, _, _ = values
    phase = tube.k*tube.arc(angles)[:, None]
    xi = z/width
    rows = []
    for case in ("zero", "odd", "near", "signed", "bulk"):
        if case == "bulk":
            bulk = .17*np.sin(phase+.4)*(1+.4*xi)
            q = gamma-bulk
        else:
            bias = {"zero": 0., "odd": 0., "near": 1.e-9, "signed": .35}[case]
            factor = 0. if case == "zero" else .4
            q = factor*J*(1-xi**2)*(xi+bias*(1-xi**2))*np.cos(phase+.2)
            exact = factor*width*16/15*bias*np.cos(phase[:, 0]+.2)
            assert peak((q/J) @ dz-exact) < 1.e-17
            bulk = gamma-q
        direct = (q/J) @ dz
        B = (bulk/J) @ dz
        scale = peak(((abs(q)+abs(bulk))/J) @ dz)+peak(abs(faces)+abs(normal))
        error = peak(direct-(faces-B+normal))
        wrong = peak(direct-(faces-B))
        assert error < 1.e-10*scale and wrong > .01*scale
        rows.append(dict(shape=tube.shape, split=case, V_m_s=peak(direct), B_m_s=peak(B),
                         scale_m_s=scale, error_m_s=error, missing_N_m_s=wrong))
    return rows


def controls(tube):
    rows = []
    tests = ["translation", "rigid", "stream", "walls", "combined"]
    if tube.shape == "circle":
        tests.append("axisymmetric")
    for case in tests:
        u, w = angles[:, None], width
        if case == "translation" and tube.shape == "circle":
            w = 2*width
            u = np.vstack((u, [[pi/2]]))
        first = smooth(tube, case, u, w, 2.e-5)
        values = smooth(tube, case, u, w, 1.e-5)
        W, total, normal, outside, gamma, J, _, _, div, corrected = values
        error = peak(W+normal-total)
        assert np.min(J) > .79 and div < 1.e-8 and error < 1.e-11
        if case in ("translation", "rigid"):
            assert peak(gamma) < 1.e-9
        if case == "translation" and tube.shape == "circle":
            assert abs(W[-1]-.001*5/12) < 1.e-16
        if case == "rigid" and tube.shape == "flat":
            assert peak(W+2*w*omega) < 1.e-16
        if case == "axisymmetric":
            assert peak(total-.08) < 1.e-11 and peak(normal) == 0
        if case == "stream":
            assert peak(W) < 1.e-16 and peak(total) > .001
            if tube.shape == "flat":
                flat = 16/15*w*amplitude*tube.k**2*np.cos(tube.k*tube.arc(angles))
                assert peak(normal-flat) < 1.e-17
            if tube.shape == "ellipse":
                assert peak(outside-normal) > 1.e-6
            stream = values
        if case == "walls":
            walls = values
        if case == "combined":
            assert peak(W-walls[0]) < 1.e-15 and peak(normal-stream[2]) < 1.e-15
            assert peak(total-walls[1]-stream[1]) < 1.e-11
            split_rows = splits(tube, values)
        rows.append(dict(shape=tube.shape, case=case, min_J=np.min(J), W_m_s=peak(W),
                         shear_m_s=peak(total), N_m_s=peak(normal), identity_m_s=error,
                         fd_change_m_s=peak(total-first[1]), divergence_s=div,
                         outside_m_s=peak(outside-normal), corrected_m_s=corrected))
    return rows, split_rows


def interpolation(tube):
    mesh, quadrature, trace = [], [], []
    z, w = leggauss(36)
    for case in ("combined", "stream"):
        W = tube.faces(angles, width, case)
        normal = width*(tube.normal_rate(angles[:, None], width*z, case)[0] @ w)
        previous = np.inf
        for n in (1, 2, 4, 8, 16):
            wall, total, N, projection = measure(tube, angles, n, 8, case)
            residual = peak(wall-total+N)
            error = peak(total-W-normal)
            assert residual < 1.e-13 and error < previous and projection < 1.e-14
            previous = error
            mesh.append(dict(shape=tube.shape, case=case, cells_per_w=n, dx_m=width/n,
                             projection_m=projection, identity_m_s=residual, wall_m_s=peak(wall-W),
                             normal_m_s=peak(N-normal), shear_m_s=error))
        assert error < 5.e-7
        if case == "stream":
            for i, s in enumerate(tube.arc(angles)):
                trace.append(dict(shape=tube.shape, s_m=s, N_m_s=normal[i], W_m_s=W[i],
                                  FE_total_m_s=total[i], FE_W_m_s=wall[i], FE_N_m_s=N[i]))
        if case == "combined":
            ref = measure(tube, angles, 2, 12)
            for split, order in [(False, 12), (False, 32), *[(True, n) for n in (1, 2, 3, 4, 6, 8)]]:
                wall, total, N, _ = measure(tube, angles, 2, order, split=split)
                quadrature.append(dict(shape=tube.shape, split=split, order=order,
                                       shear_m_s=peak(total-ref[1]), normal_m_s=peak(N-ref[2]),
                                       identity_m_s=peak(wall-total+N)))
            assert peak(total-ref[1]) < 1.e-14
    return mesh, quadrature, trace


def work(tube):
    t, wt = leggauss(80)
    u = pi*(1+t)
    xi, wz = leggauss(12)
    z = width*xi
    _, _, n, speed = tube.frame(u)
    ds = pi*wt*speed
    phase = tube.arc(u)*tube.k
    f = 35.e6*(np.cos(phase)+.3*np.sin(3*u))
    assert min(f) < 0 < max(f) and min(ds) < max(ds)
    J = 1-tube.curvature(u)[0][:, None]*z
    B = np.zeros((len(u), J.size))
    for i in range(len(u)):
        B[i, i*len(z):(i+1)*len(z)] = width*wz/J[i]
    # Measure actual area using the Cartesian map determinant.
    du = np.imag(tube.points(u[:, None]+1.e-20j, z))/1.e-20
    jacobian = abs(du[..., 0]*n[:, 1, None]-du[..., 1]*n[:, 0, None])
    area = pi*wt[:, None]*width*wz*jacobian
    local = (B.T @ (f*ds)).reshape(J.shape)/area
    expected = f[:, None]/J**2
    assert peak(local-expected) < 1.e-6
    # A biased independent shear, and a second arbitrary nodal direction.
    rng = np.random.default_rng(1703)
    results = []
    for name, trial in [("biased", np.cos(phase[:, None]+.3)*(.2+xi)),
                        ("independent", rng.normal(size=J.shape))]:
        line = (f*ds) @ (B @ trial.ravel())
        bulk = np.sum(area*trial*expected)
        scale = np.sum(abs(area*trial*expected))
        wrong = np.sum(area*trial*f[:, None])
        assert abs(line-bulk) < 1.e-14*scale
        if name == "biased" and tube.shape != "flat":
            assert abs(wrong-line) > .05*scale
        results.append(dict(shape=tube.shape, trial=name, line_W_m=line, area_W_m=bulk,
                            scale_W_m=scale, transpose_Pa=peak(local-expected),
                            uniform_W_m=wrong, wrong_scaled=abs(wrong-line)/scale))
    # The stream has zero face action, but nonzero integrated strain action.
    W, total, normal = smooth(tube, "stream", u[:, None], width, 1.e-5)[:3]
    strain_load = (f*ds) @ total
    face_load = (f*ds) @ W
    corrected = (f*ds) @ (total-normal)
    assert abs(strain_load) > 1000. and abs(corrected-face_load) < 1.e-6
    return results, dict(shape=tube.shape, face_W_m=face_load, strain_W_m=strain_load,
                         corrected_W_m=corrected)


def equilibrium(tube):
    # Constant global stress is divergence-free with the corresponding boundary loads.
    stress = 1.e6*np.array([[32., 13.], [13., -9.]])
    _, m, n, g = tube.frame(angles)
    T = dot(m @ stress, n)
    kappa = tube.curvature(angles)[0]

    def tangential(h):
        tangent = tube.frame(angles+h)[1]
        return dot(tangent @ stress, tangent)

    gradient = differentiate(tangential, 1.e-4)/g
    J = 1-kappa[:, None]*np.array([-width, 0., width])
    variation = peak((J[:, -1]**2-J[:, 0]**2)*T)
    residual = peak(J*(gradient-2*kappa*T)[:, None])
    assert residual < .01
    if tube.shape != "flat":
        assert variation > 1.e6
    return dict(shape=tube.shape, variation_Pa=variation, residual_Pa_m=residual)


def main(folder):
    tables = {k: [] for k in ("smooth", "split", "mesh", "quadrature", "trace", "work",
                              "velocity", "equilibrium")}
    for name in ("flat", "circle", "ellipse"):
        tube = Tube(name)
        smooth_rows, split_rows = controls(tube)
        tables["smooth"].extend(smooth_rows)
        tables["split"].extend(split_rows)
        for key, rows in zip(("mesh", "quadrature", "trace"), interpolation(tube)):
            tables[key].extend(rows)
        power, adjoint = work(tube)
        tables["work"].extend(power)
        tables["velocity"].append(adjoint)
        tables["equilibrium"].append(equilibrium(tube))
    for key, rows in tables.items():
        save(folder, key, rows)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
