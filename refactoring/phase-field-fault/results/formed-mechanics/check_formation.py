"""Audit the second accepted interval of the compact AT1 seed.

Strip 11 first admits cohesive strain in this interval, after initialization
and one positive-duration step. Read the native area, tensor, phase and slip
increments independently of the ledger. Compare its turn with a transport-on
baseline and recover the arclength from the undeformed strip width.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT/'benchmarks/granite_fault_growth/amr'),
                str(ROOT/'benchmarks/granite_fault_growth')]
from trajectory import Case, check_interval, values
from check_remesh_history import assert_bounded


def check(folder, reference):
    case = Case(folder)
    par = json.loads((folder/'parameters.json').read_text())
    material = par['Material model']['Phase field fault']
    G = float(values(material,'Shear modulus'))
    strength = float(values(material,'Cohesion'))
    kf = float(values(par['Phase field'],'Fracture energy'))/((8/3)*case.ell)
    magnitude = 2*G*kf/strength**2
    initial = case.load(0)
    parent, endpoint = case.load(1), case.load(2)
    points, fields, strips, ledger = endpoint
    dt = ledger['time'][0] - parent[3]['time'][0]
    np.testing.assert_allclose(dt, .0025, rtol=0, atol=1e-15)
    check_interval(case, parent[2], strips, dt)

    for frame in (initial, parent, endpoint):
        for _, _, patch in case.phase_patches(*frame[:2]):
            assert_bounded(patch)
    for key in ('cell', 'q'):
        np.testing.assert_array_equal(parent[0][key], points[key])
    np.testing.assert_array_equal(parent[2]['section'], np.arange(15))
    np.testing.assert_array_equal(np.flatnonzero(strips['formed']-parent[2]['formed']), [11])
    k = 11
    affected = points['section'] == k
    for name in ('Axx','Ayy','Azz','Axy','signed_shear','absolute_shear','phi'):
        np.testing.assert_array_equal(parent[0][name][affected], 0.)
    plane = strips['beta'][k]
    # Use the previous rank-/mesh-matched turn and the original width in metres.
    ref = Case(reference).load(2)[2]
    np.testing.assert_allclose(plane, ref['beta'][k], rtol=1e-7, atol=1e-7)
    np.testing.assert_allclose(strips['ds'][k], initial[2]['ds'][k]/np.cos(plane), rtol=0, atol=1e-15)
    if not abs(plane) > 1e-6:
        raise ValueError('Expected a new turn on the advancing strip')

    area, ids = points['weight'], points['section'].astype(int)
    slip = points['signed_shear']-parent[0]['signed_shear']
    rates = np.bincount(ids, weights=area*slip)/(strips['ds']*dt)
    np.testing.assert_allclose(rates, strips['V'], rtol=1e-10, atol=1e-14)
    # Unlike measuring only the product, this checks the constitutive sign.
    speed = abs(strips['V'][k])
    x = .5*dt*speed/case.dc
    stage_age = parent[2]['age'][k]*np.exp(-x)-.5*dt*np.expm1(-x)/x
    def parameter(name):
        return float(values(material, name))

    pressure = np.genfromtxt(folder/'friction-pressure-0002.csv', names=True, delimiter=',')
    np.testing.assert_equal(pressure['section'][k], k)
    np.testing.assert_equal(pressure['compression'][k], 200.)
    a, b, v0 = (parameter(name) for name in ('Direct effect', 'Evolution effect', 'Reference speed'))
    state_term = b*np.log(stage_age*v0/case.dc)
    z = speed/(2*v0)*np.exp((parameter('Reference friction coefficient')+state_term)/a)
    f = pressure['compression'][k]*a*np.arcsinh(z) + parameter('Radiation damping')*speed
    np.testing.assert_allclose(strips['force'][k], -f, rtol=1e-10, atol=1e-11)
    friction = dt*strips['ds']*strips['V']*strips['force']
    np.testing.assert_allclose(sum(friction), ledger['Df'][0], rtol=1e-11, atol=1e-15)

    phi = points['phi']
    a2 = sum(points['A'+c]**2*(2 if c=='xy' else 1) for c in ('xx','yy','zz','xy'))
    np.testing.assert_array_equal(a2[phi==0], 0.)
    density = G*np.divide(a2*(1-phi)**2, magnitude*phi*(1+phi), out=np.zeros_like(phi), where=phi!=0)
    stored = np.bincount(ids, weights=area*density)
    np.testing.assert_allclose(sum(stored), ledger['cohesive'][0], rtol=1e-10, atol=1e-15)
    if not (strips['V'][k] < 0 and friction[k] > 0 and stored[k] > 0):
        raise ValueError('Expected reversed slip, positive friction work and stored energy on the new strip')
    physical = ledger['Wext']+ledger['transport_energy']+ledger['projection_energy']-(ledger['energy_change']+
               ledger['Db']+ledger['Dc']+ledger['Df'])
    balance_error = physical-ledger['phase_remainder']+ledger['phase_work']
    np.testing.assert_allclose(balance_error,0.,rtol=0,atol=1e-9)
    print(f"Strip {k} first forms at {ledger['time'][0]} s, beta={plane:.12g} rad, "
          f"ds={strips['ds'][k]:.12g} m, peak phase={max(phi[affected]):.12g}; "
          f"V={strips['V'][k]:.12g} m/s, f={strips['force'][k]:.12g} Pa, "
          f"slip={strips['slip'][k]:.12g} m, age={strips['age'][k]:.12g} s.")
    print(f"Strip cohesive energy {stored[k]:.12g}, dissipated {friction[k]:.12g}, "
          f"total cohesive {sum(stored):.12g}, total dissipated {sum(friction):.12g}, "
          f"physical work difference {physical[0]:.12g}, compliance remainder "
          f"{ledger['phase_remainder'][0]:.12g}, closed defect {balance_error[0]:.3g} J/m.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('transport_on_reference', type=Path)
    args = parser.parse_args()
    check(args.output, args.transport_on_reference)
