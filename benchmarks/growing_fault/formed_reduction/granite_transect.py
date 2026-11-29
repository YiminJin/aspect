#!/usr/bin/env python3
"""Recover the accepted granite transect and band resistance from native ASPECT records."""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "granite_fault_growth/amr"))
from trajectory import Case, bernstein


def write(path, rows):
    with path.open("w") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("startup", "resume", "destination"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--historical-endpoint", type=Path, help="Earlier 1.004775 ms native granite frame")
    args = parser.parse_args()
    args.destination.mkdir(parents=True, exist_ok=True)
    case = Case(args.startup)
    previous, _, _, _ = case.load(0)
    rows = []
    for step, directory in enumerate((args.startup,args.resume), start=1):
        case = Case(directory)
        points, fields, sections, ledger = case.load(step)
        np.testing.assert_array_equal(previous["cell"], points["cell"])
        np.testing.assert_array_equal(previous["q"], points["q"])
        dt = 7.5e-6
        np.testing.assert_allclose(ledger["time"], step*dt, atol=1e-18, rtol=0)
        shear_modulus, viscosity, ell, toughness, cohesion = 2.6666666667e10, 3.17e16, .0625, 1e4, 8.5e7
        m = 2*shear_modulus*toughness/((8/3)*ell*cohesion**2)
        if step == 2:
            trace = []
            station = sections["xi"][19]
            for base, size, patch in case.phase_patches(points, fields):
                u = (station-base[0])/size[0]
                if 0 < u < 1:
                    values = patch @ bernstein(np.array([u]))[0]
                    # dyadic mesh face coordinates, recovered from physical moments
                    lo, hi = (round(y*128)/128 for y in (base[1],base[1]+size[1]))
                    np.testing.assert_allclose([lo,hi], [base[1],base[1]+size[1]], atol=1e-12, rtol=0)
                    trace.append(dict(lo_m=lo,hi_m=hi,b0=values[0],b1=values[1],b2=values[2]))
            trace.sort(key=lambda x:x['lo_m'])
            np.testing.assert_equal([r['hi_m'] for r in trace[:-1]], [r['lo_m'] for r in trace[1:]])
            np.testing.assert_equal([trace[0]['lo_m'],trace[-1]['hi_m']], [0,.75])
            write(args.destination/"granite-profile.csv",trace)
        # Each strip has a horizontal formed plane. Use the endpoint recovery
        # and the *material* rate to eliminate the transported strain, including
        # on step two, when it differs from last step's local value.
        phi = (previous["phi"]+points["phi"])/2
        compliance = m*phi*(1+phi)/(1-phi)**2
        rate = (points["signed_shear"]-previous["signed_shear"])/dt
        a = (2*points["Axy"] - .5*dt*rate)/(1-.5*dt*shear_modulus/viscosity)
        for k in (19,31,35):
            assert sections["formed"][k] and sections["beta"][k]==0
            sel = (points["section"]==k) & (compliance>0)
            area, H, r = points["weight"][sel], compliance[sel], rate[sel]
            excess = shear_modulus*a[sel]/H
            if step==1:
                # The incoming stress is uniform. These eight entire cells
                # belong to this strip and lie inside support. The DG output
                # preserves their area moments through stress projection.
                np.testing.assert_array_equal(sel,np.isin(points['cell'],np.unique(points['cell'][sel])))
                measured = .5*(points['tauxy'][sel]+previous['tauxy'][sel])-sections['force'][k]
                np.testing.assert_allclose(area@measured/area.sum(),area@excess/area.sum(),rtol=0,atol=1e-6)
            length = sections["ds"][k]
            v = area@r/length
            np.testing.assert_allclose(v,sections["V"][k],rtol=2e-11,atol=0.)
            rows.append(dict(step=step,time_s=ledger["time"][0],section=k,x_m=sections["xi"][k],
                             native_peak=phi[sel].max(),I_m=area@H/length,
                             resistance_Pa=sections["force"][k],rate_m_s=v,slip_m=sections["slip"][k],
                             chi_excess_Pa=(area*H)@excess/(area@H),
                             work_excess_Pa=(area*r)@excess/(area@r),
                             area_excess_Pa=area@excess/area.sum(),
                             min_excess_Pa=excess.min(),max_excess_Pa=excess.max()))
        previous = points
    write(args.destination/"granite-strips.csv",rows)
    if args.historical_endpoint:
        # This older run has one native endpoint and no transported parent.
        # The elastic spring state is observable at that endpoint. Its last
        # midpoint traction and local slip power cannot be reconstructed.
        points, _, sections, ledger = Case(args.historical_endpoint).load(135)
        H = m*points["phi"]*(1+points["phi"])/(1-points["phi"])**2
        endpoint_rows = []
        for k in (19,31,35):
            assert sections["beta"][k]==0
            sel = (points["section"]==k) & (H>0)
            area = points["weight"][sel]
            excess = shear_modulus*2*points["Axy"][sel]/H[sel]
            endpoint_rows.append(dict(time_s=ledger["time"][0],section=k,x_m=sections["xi"][k],
                                      slip_m=sections["slip"][k],chi_excess_Pa=(area*H[sel])@excess/(area@H[sel]),
                                      area_excess_Pa=area@excess/area.sum(),
                                      min_excess_Pa=excess.min(),max_excess_Pa=excess.max()))
        write(args.destination/"legacy-endpoint.csv",endpoint_rows)


if __name__ == "__main__":
    main()
