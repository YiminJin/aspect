"""Compare the matched fresh granite startup by physical identity and project the old native tensor."""
import argparse
from collections import defaultdict
import csv
from pathlib import Path
import sys

import numpy as np

GROWING = Path(__file__).resolve().parents[4]/'benchmarks/growing_fault'
sys.path.insert(0, str(GROWING))
from compare import rows, plane_tolerances
from timestep.frames import field_names


def compare(first, second, report, enforce=True):
    if not first.keys() == second.keys() or not first:
        raise ValueError("Missing or unmatched physical records")
    common = next(iter(first.values())).keys() & next(iter(second.values())).keys()
    if not set(report) <= common:
        raise ValueError("Missing physical column")
    ids = sorted(first)
    for col, (atol,rtol) in report.items():
        a,b = [np.array([float(table[k][col]) for k in ids]) for table in (first,second)]
        error = abs(b-a)
        if not np.isfinite(error).all():
            raise ValueError(f"Nonfinite {col}")
        j = np.argmax(error)
        over = error > atol+rtol*abs(a)
        print(f"{col}: maximum {error[j]:.12g}, key {ids[j]}, {sum(over)} over original budget")
        if enforce and np.any(over):
            raise ValueError(f"{col} exceeded its reference tolerance at {ids[np.flatnonzero(over)[0]]}")


def main(reference, candidate, second_interval=False):
    names = (field_names(reference),field_names(candidate))
    for step in (('0002',) if second_interval else ('0000','0001')):
        print(step)
        # At the second endpoint the old and new clocks include different
        # mechanical histories. Measure every exceeded original tolerance.
        def compare_frame(a, b, limits):
            compare(a,b,limits,enforce=not second_interval)
        p,q = [rows(path.glob(f'points-{step}-r*.csv'), ('cell','q')) for path in (reference,candidate)]
        compare_frame(p,q,dict(x=(1e-14,0),y=(1e-14,0),weight=(1e-14,0),section=(0,0),phi=(1e-9,1e-7),
                         **{k:(1e-10,1e-7) for k in ('Axx','Ayy','Azz','Axy','signed_shear','absolute_shear')},
                         **{k:(1e-6,1e-7) for k in ('tauxx','tauyy','tauzz','tauxy')}))
        strips = [rows([path/f'sections-{step}.csv'],('section',)) for path in (reference,candidate)]
        compare_frame(*strips,dict(V=(1e-11,1e-7),force=(1e-6,1e-7),formed=(0,0),
                             **{k:plane_tolerances(k) for k in ('xi','ds','beta','slip','age')}))
        f,g = [rows(path.glob(f'fields-{step}-r*.csv'),('cell','component','local')) for path in (reference,candidate)]
        for component,tol in [('velocity_x',1e-10),('velocity_y',1e-10),('pressure',1e-6),('temperature',1e-12),('phase_field',1e-9)]:
            cols = [{(cell,i):row for (cell,c,i),row in fields.items() if c==lookup.index(component)}
                    for fields,lookup in zip((f,g),names)]
            print(component, end=' ')
            compare_frame(*cols, {'value':(tol,1e-7)})
        by_cell = defaultdict(list)
        for key in sorted(p):
            by_cell[key[0]].append(key)
        maximum = np.zeros(4)
        squared = np.zeros(4)
        for keys in by_cell.values():
            xyz = np.array([[float(p[k][s]) for s in ('x','y','weight')] for k in keys])
            x,y = ((xyz[:,:2]-np.mean(xyz[:,:2],axis=0))/np.ptp(xyz[:,:2],axis=0)).T
            basis=np.polynomial.legendre.legvander2d(x,y,[2,2])
            weights=np.sqrt(xyz[:,2])[:,None]
            before, after = [np.array([[float(a[k][s]) for s in ('tauxx','tauyy','tauzz','tauxy')] for k in keys]) for a in (p,q)]
            coef, _, rank, _ = np.linalg.lstsq(weights*basis, weights*(before-before[0]),rcond=None)
            if rank!=9:
                raise ValueError(f"Unresolved stress projection on {keys[0]}")
            projected = before[0]+basis@coef
            if not second_interval:
                np.testing.assert_allclose(after,projected,rtol=0,atol=1e-6,
                                       err_msg=f'{step} projected stress at {keys[0][0]}')
            maximum = np.maximum(maximum, np.max(abs(projected-after),axis=0))
            squared += np.sum((weights*(before-projected))**2,axis=0)
        print('absolute stress defects from independently projected old endpoint xx yy zz xy (Pa)', maximum)
        print('area-weighted stress projection norms xx yy zz xy (Pa m)',np.sqrt(squared))
        if step!='0000':
            balances = [rows([path/f'balance-{step}.csv'],('step',)) for path in (reference,candidate)]
            ledger_names = ('bulk','cohesive','fracture','Wext','Db','Dc','Df','phase_remainder','phase_work','energy_change')
            compare_frame(*balances, {key:(1e-11,1e-6) for key in ledger_names})
            for path in (reference,candidate):
                with (path/f'balance-{step}.csv').open() as stream:
                    print(path,'ledger',next(csv.DictReader(stream)))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference',type=Path)
    parser.add_argument('candidate',type=Path)
    parser.add_argument("--second-interval",action="store_true",help="Measure the second endpoint against the transport-off interval")
    args=parser.parse_args()
    main(args.reference,args.candidate,args.second_interval)
