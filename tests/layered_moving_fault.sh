#!/usr/bin/env python3
"""Verify the material equations through the first cell crossing."""
import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"benchmarks/layered_moving_fault"))
from check import Frame, h, origin, read, require, same


def section_rates(directory, step, parent, dt):
    # Solve the 20 Q1 virtual-work rows independently on the converged bulk
    # quadrature data, advancing each vertex age to the physical midpoint.
    points = np.concatenate([read(path) for path in sorted(directory.glob(f"section-{step}-rank*.csv"))])
    n = len(parent.surface)
    shape = np.zeros((len(points), n))
    j, xi = points["vertex"], points["xi"]
    shape[np.arange(len(j)), j] = 1-xi
    shape[np.arange(len(j)), j+1] = xi
    weight = points["area"]*points["chi"]
    stiffness = points["stiffness"]*points["chi"]
    rates = parent.surface["V_m_s"].copy()
    for _ in range(60):
        x = -.5*dt*rates/.008
        theta = shape @ (parent.surface["Theta_s"]*np.exp(x)-.008/rates*np.expm1(x))
        scale = .002*np.exp(-(.6+.015*np.log(theta*.001/.008))/.025)
        speed = shape @ rates
        strength = points["compression"]*.025*np.arcsinh(speed/scale) + speed
        traction = points["drive"]-stiffness*(speed-points["reference_speed"])-strength
        # A fixed-age approximate slope preconditions this independent iteration.
        slope = 1+stiffness+points["compression"]*.025/np.hypot(speed,scale)
        correction = np.linalg.solve(shape.T @ ((weight*slope)[:,None]*shape), shape.T @ (weight*traction))
        rates += correction
        if np.max(abs(correction)) < 1e-14:
            return rates
    raise ValueError("Independent section solve did not converge")


def verify(directory, verbose):
    parent = Frame(directory, 0)
    crossed = False
    dt = .0125

    def cell_indices(x):
        return np.floor((x-origin)/h).astype(int)

    for step in (1, 2):
        new = Frame(directory, step)
        mid, end, viscosity, expected, wrong = new.label_step(parent,dt)
        rate_error = same(new.surface["V_m_s"], section_rates(directory,step,parent,dt), 1e-8, "solved section rates")
        for path in directory.glob(f"material-{step}-surface-*.csv"):
            replica = read(path)
            for key in new.surface.dtype.names:
                same(replica[key],new.surface[key],0.,f"replicated material label {key}")
        if verbose:
            print(f"step {step}: maximum rate error {rate_error:.3g} m/s, "
                  f"memory error {np.max(abs(new.surface['Z_Pa_m']-expected)):.3g} Pa m")
        # Order crossings in physical time on the two straight Euler legs.
        events = []
        for leg, (a,b) in enumerate(((parent.X,mid),(mid,end))):
            cells = cell_indices(a)
            for i,axis in np.argwhere(cells!=cell_indices(b)):
                length = b[i,axis]-a[i,axis]
                face = origin[axis]+h*(cells[i,axis]+int(length>0))
                fraction = (face-a[i,axis])/length
                events.append((dt*(step-1+.5*(leg+fraction)),i))
        for time,i in sorted(events):
            crossed = True
            actual = new.surface["Z_Pa_m"][i]
            require(abs(wrong[i]-actual)>max(1e-14,2e-13*abs(actual)),
                    "Endpoint viscosity passed the crossing-label memory tolerance")
            if verbose:
                print(f"t={time:.15g} s, label {i}, cell {cell_indices(parent.X)[i]} -> {cell_indices(end)[i]}")
                print(f"X0 {parent.X[i]} Xm {mid[i]} X1 {new.X[i]} m, "
                      f"eta_mid {viscosity[i]:.16g} eta_end {new.surface['eta'][i]:.16g} Pa s")
                print(f"Z0 {parent.surface['Z_Pa_m'][i]:.16g}, V {new.surface['V_m_s'][i]:.16g} m/s, "
                      f"Z1 {actual:.16g}, reference {expected[i]:.16g}, endpoint-eta {wrong[i]:.16g} Pa m")
                print(f"age {parent.surface['Theta_s'][i]:.16g} -> {new.surface['Theta_s'][i]:.16g} s")
        parent = new
    require(crossed, "No material label crossed a cell")
    print("The finite fault crossed a cell and published its layered material history.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory", type=Path, default=Path("output-layered_moving_fault"))
    p.add_argument("--verbose", action="store_true")
    # The CTest harness supplies its raw screen output as a positional argument.
    p.add_argument("screen_output", nargs="?")
    args = p.parse_args()
    verify(args.directory,args.verbose)
