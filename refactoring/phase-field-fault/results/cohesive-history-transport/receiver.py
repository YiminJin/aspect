"""Independently decompose the SSPRK3 increment at the prepared seed receiver."""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np
from scipy.integrate import solve_ivp

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / 'benchmarks/growing_fault'))
from compare import rows
from transport.cartesian import advance, basis
from transport.onecut import OnecutParcel


def read_direct(path):
    with path.open() as stream:
        table = list(csv.DictReader(stream))
    assert [r['component'] for r in table] == ['00', '11', '01']
    return {key: np.array([float(r[key]) for r in table]) for key in
            ('accepted', 'resolved', 'increment', 'incoming', 'plane')}


def trace(out, plateau=False):
    step, cid, qid, file = ((2,"18_0:",14,"interior-parent.csv") if plateau else
                            (3,"10_0:",5,"cohesive-parent.csv"))
    previous = f"{step-1:04d}"
    dt, dx, G = .00125, .25, 1.e6
    m = 4*26.6666666667/(np.pi*.25)
    pts = rows(out.glob(f'points-{previous}-r*.csv'), ('cell','q'))
    keys = sorted(pts)
    def column(key):
        return np.array([float(pts[k][key]) for k in keys])
    ids = np.array([k[0] for k in keys])
    xy = np.column_stack([column('x'), column('y')])/dx
    pos = np.floor(xy).astype(int)
    coords = {c:tuple(pos[np.flatnonzero(ids == c)[0]]) for c in set(ids)}
    parcel = OnecutParcel(ids,coords,xy-pos,column('weight'),[4,5,6])
    parent = np.column_stack([column(s) for s in ('Axx','Ayy','Axy')])
    projected = parcel.project(parent)
    fields = rows(out.glob(f'fields-{previous}-r*.csv'), ('cell','component','local'))
    v = {grid:np.array([[float(fields[c,k,j]['value']) for k in (0,1)]
                        for j in (0,4,2,6,8,7,1,5,3)]) for c,grid in coords.items()}
    idx = keys.index((cid,qid))
    cell = coords[cid]
    local = xy[idx]-cell
    test = basis(*local.reshape(2,1))[0][0]
    z,w = np.polynomial.legendre.leggauss(8)
    z,w = (z+1)/2,w/2
    x,y = np.meshgrid(z,z,indexing='ij')
    S,X,Y = basis(x.ravel(),y.ravel())
    weights = np.outer(w,w).ravel()
    M = S.T@(weights[:,None]*S)
    lift = np.linalg.solve(M,test)/dx
    terms = {}
    def add(key,vector):
        terms[key] = terms.get(key,0.)+vector

    def split(stage, time, rk_dt):
        field = stage[cell]
        u = S@v[cell]
        add('volume', -rk_dt*((S@lift)*weights) @
            (u[:,0,None]*(X@field)+u[:,1,None]*(Y@field)))
        for axis in range(2):
            for side in (0,1):
                points = [z,z]
                points[axis] = np.full_like(z,side)
                face = basis(*points)[0]
                neighbor = list(cell)
                neighbor[axis] += 2*side-1
                speed = np.maximum(0., (1-2*side)*(face@v[cell])[:,axis])
                factor = rk_dt*(face@lift)*w*speed
                if tuple(neighbor) in stage:
                    points[axis] = 1-points[axis]
                    up = basis(*points)[0]@stage[tuple(neighbor)]
                    add(f'interior {axis},{side}', factor@(up-face@field))
                else:
                    add('inflow exterior data', factor@np.zeros_like(face@field))
                    add('inflow minus inside trace', -factor@(face@field))

    carried = advance(projected,v,lambda t,p:np.zeros(3),dx,(step-1)*dt,dt,observe_stage=split)
    delta = test@(carried[cell]-projected[cell])
    np.testing.assert_allclose(sum(terms.values()),delta,rtol=1e-11,atol=1e-34)
    direct = read_direct(out/file)
    for name,expected in [('accepted',parent[idx]),('resolved',test@projected[cell]),('increment',delta)]:
        np.testing.assert_allclose(direct[name],expected,rtol=2e-11,atol=1e-36)
    plane = direct['plane']
    inner = np.array([1.,1.,2.])*plane
    projected_delta = 2*(inner@delta)*plane if column('phi')[idx]>0 else np.zeros(3)
    np.testing.assert_allclose(direct['incoming'],parent[idx]+projected_delta,rtol=1e-11,atol=1e-35)
    end = rows(out.glob(f'points-{step:04d}-r*.csv'),('cell','q'))[keys[idx]]
    B = 1/(1+dt*G/(2e8))
    slip_change = float(end['signed_shear'])-column('signed_shear')[idx]
    endpoint = np.array([float(end[n]) for n in ('Axx','Ayy','Axy')])
    recovered = (2*(inner@endpoint)-B*slip_change)/(2*B-1)
    np.testing.assert_allclose(2*(inner@direct['incoming']),recovered,atol=2e-28,rtol=1e-11)
    phi = column('phi')[idx]
    C = m*phi*(1+phi)/(1-phi)**2
    energy = column('weight')[idx]*G*recovered**2/(2*C) if C else 0.
    print(f'receiver {cell}, phase {phi:.12g}, C {C:.12g}, incoming shear {recovered:.12g}, energy {energy:.12g} J/m')
    for key,vec in terms.items():
        print(f'{key}: {2*(inner@vec):+.12g}')
    def velocity(t,p):
        return (basis(*p.reshape(2,1))[0]@v[cell])[0]/dx
    path = solve_ivp(velocity,(dt,0.),local,rtol=1e-12,atol=1e-15)
    assert path.success and np.all((path.y>0)&(path.y<1))
    departure = path.y[:,-1]
    parcel_delta = (basis(*departure.reshape(2,1))[0][0]-test)@projected[cell]
    print('projected within-cell characteristic departure (m)',dx*(cell+departure),
          'engineering shear increment',2*(inner@parcel_delta))
    return recovered,energy


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--plateau',action='store_true')
    args = parser.parse_args()
    trace(args.output,args.plateau)
