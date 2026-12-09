"""Construct a stationary irreversible CZM obstacle without advancing physical time."""
import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, block_diag

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT/'benchmarks/granite_fault_growth'))
from check_surface_evolution import records
from check_fracture_rows import Cell, LAWS, surface_quadrature


def mesh(rows):
    return [Cell(r['cell'], np.array([r['x0'],r['y0']],float),
                 np.array([r['x1'],r['y1']],float),np.arange(i,i+9),0)
            for i,r in enumerate(rows) if i % 9 == 0]


def prepare(source, target, tail_factor=1.):
    rows = records(source.glob('phase-rows-0001-r*.csv'))
    assert len(rows)==288
    original = np.array([r['parent'] for r in rows],float)
    cells = mesh(rows)
    volume, H, _, _ = surface_quadrature(cells,.25,10.)
    M = block_diag([coo_matrix(v.T@(dw[:,None]*v)) for _,v,dw in volume]).tocsr()
    mass = M@np.ones(288)
    # Identify coincident trace coefficients solely to obtain single-valued
    # initial data for ASPECT's ordinary spatial ASCII interpolator.
    node = []
    for cell in cells:
        x,y = np.rint(8*cell.lo).astype(int)
        node.extend(x+i+17*(y+j) for j in range(3) for i in range(3))
    T = coo_matrix((np.ones(288),(np.arange(288),node)),shape=(288,153)).tocsr()
    lower = np.zeros(153)
    np.maximum.at(lower,node,original)
    kf = 26.6666666667/(.25*LAWS['CZM'][2])
    # Minimize added damage subject to ALL discontinuous test-row reactions
    # being at least 1 Pa after division by positive Bernstein test mass.
    sol = linprog(T.T@mass, A_ub=-(H-2*M)@T, b_ub=(2-1/kf)*mass,
                  bounds=list(zip(lower,np.ones(153))), method='highs')
    assert sol.success,sol.message
    # Private sensitivity control for nominal zeros in the manufactured seed.
    tiny=(sol.x>0) & (sol.x<1e-14)
    sol.x[tiny] *= tail_factor
    d = T@sol.x
    reaction = kf*(2*mass+(H-2*M)@d)/mass
    assert min(d-original)>-1e-11 and min(reaction)>1-1e-8
    B = np.array([[1,0,0],[.25,.5,.25],[0,0,1]])
    values = np.zeros((9,17))
    for c in cells:
        x,y = np.rint(8*c.lo).astype(int)
        values[y:y+3,x:x+3] = B@d[c.dofs].reshape(3,3)@B.T
    yy,xx = np.indices(values.shape)/8
    np.savetxt(target,np.column_stack([xx.ravel(),yy.ravel(),np.zeros((153,3)),values.ravel()]),
               header='POINTS: 17 9',fmt='%.17g')
    np.save(target.with_suffix('.npy'),d)
    print('minimum signed reaction Pa, max added phase, initial and prepared integral m²:',
          min(reaction),max(d-original),mass@original,mass@d)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('target',type=Path)
    p.add_argument('--tail-factor',type=float,default=1.,help='scale the positive roundoff-sized seed coefficients for the storage control')
    args=p.parse_args()
    prepare(args.source,args.target,args.tail_factor)
