"""Uniform translation along the first axis. Independent modal DGQ2 replay.

Input arrays start with cell, Gauss point. Later axes are transverse indices.
The weak form uses P0, P1, P2 on [-1,1] and the left upwind flux.
"""
import numpy as np
from numpy.polynomial.legendre import leggauss, legvander

nodes, weights = leggauss(6)
values = legvander(nodes, 2)
moments = (values.T*weights)*np.array([.5, 1.5, 2.5])[:, None]
projection = values @ moments


def along(matrix, data, axis=1):
    return np.moveaxis(np.tensordot(matrix, data, axes=(1, axis)), 0, axis)


def project(data):
    result = along(projection, data)
    return along(projection, result, 3) if data.ndim == 4 else result


def depart(native, motion, periodic=False):
    """Interpolate degree-five native data, zero remainder at known inflow."""
    position = .5*(nodes+1)-motion
    offset = np.floor(position).astype(int)
    local = 2*(position-offset)-1
    rule = legvander(local, 5) @ np.linalg.inv(legvander(nodes, 5))
    result = along(rule, native)
    for j, shift in enumerate(offset):
        result[:, j] = np.roll(result[:, j], -shift, axis=0)
        if not periodic and shift < 0:
            result[:-shift, j] = 0.
        elif not periodic and shift > 0:
            result[-shift:, j] = 0.
    return result


def subdivisions():
    # End and interior Bernstein coefficients from three evaluations on
    # each sixteenth. The tensor product has the depth-four enclosure.
    v = legvander(np.linspace(-1, 1, 33), 2)
    v[1::2] = 2*v[1::2]-.5*(v[:-1:2]+v[2::2])
    return v


hull = subdivisions()


def bounded(u):
    """Scale about the mapped cell mean. Only sharp 2-D phase uses this."""
    cells = u.transpose(0, 2, 1, 3).copy()
    mean = cells[:, :, 0, 0].copy()
    assert mean.min() > -1.e-12 and mean.max() < 1
    basis = np.array([[1, -1, 1], [1, 0, -2], [1, 1, 1]])
    coarse = basis @ cells @ basis.T
    suspect = (coarse.min((2, 3)) < 0) | (coarse.max((2, 3)) > 1)
    fine = hull @ cells[suspect] @ hull.T
    lo, hi, m = fine.min((1, 2)), fine.max((1, 2)), mean[suspect]
    assert np.all(hi <= 1)
    scale = np.ones_like(m)
    np.divide(m, m-lo, where=(lo < 0) & (lo < m), out=scale)
    cells[suspect] *= np.maximum(scale, 0.)[:, None, None]
    cells[:, :, 0, 0] = mean
    return cells.transpose(0, 2, 1, 3)


def advect(data, motion, steps, inlet=None, limit=False):
    modal = along(moments, data)
    if data.ndim == 4:
        modal = along(moments, modal, 3)
    cfl = motion/steps
    assert 0 < cfl <= .100001

    def stage(u, fraction):
        outflow = u.sum(axis=1)
        inflow = np.roll(outflow, 1, axis=0)
        if inlet is not None:
            inflow[0] = 0.
            inflow[0, :, 0] = inlet
        rhs = np.stack([inflow-outflow, 3*(2*u[:, 0]-outflow-inflow),
                        5*(2*u[:, 1]+inflow-outflow)], axis=1)
        new = (1-fraction)*modal+fraction*(u+cfl*rhs)
        return bounded(new) if limit else new

    if limit:
        modal = bounded(modal)
    for _ in range(steps):
        modal = stage(stage(stage(modal, 1.), .25), 2/3)
    result = along(values, modal)
    return along(values, result, 3) if data.ndim == 4 else result


def reconstruct(a, H, receiving, motion, steps, periodic=False):
    """Scalar plane component of the production Cartesian update on a fixed plane."""
    F, target = H/(1+H), receiving/(1+receiving)
    assert np.all(a[H == 0] == 0)
    mobile = np.divide(a, F, where=H > 0, out=np.zeros_like(a))
    resolved = project(mobile)
    local = mobile-resolved
    donor = depart(local, motion, periodic)
    change = advect(resolved, motion, steps, None if periodic else 0.)-resolved
    raw = target*(mobile+change+donor-local)
    conjugate = a[H > 0]/H[H > 0]
    final = np.clip(raw, receiving*conjugate.min(), receiving*conjugate.max())
    return dict(mobile=mobile, projected=resolved, local=local, donor=donor,
                change=change, raw=raw, correction=final-raw, final=final)
