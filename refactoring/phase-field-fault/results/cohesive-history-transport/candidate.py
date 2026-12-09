"""Compare native endpoints by identity and integrate storage without using the ledger."""
import argparse
from pathlib import Path
import numpy as np

M = 4*26.6666666667/(np.pi*.25)
G = 1.e6


def read(out, pattern, keys):
    rows = np.concatenate([np.genfromtxt(file, delimiter=',', names=True, dtype=None, encoding='utf8', ndmin=1)
                           for file in sorted(out.glob(pattern))])
    if any(not np.all(np.isfinite(rows[k])) for k in rows.dtype.names if rows[k].dtype.kind in 'if'):
        raise ValueError(f'Nonfinite record in {out}/{pattern}')
    return rows[np.lexsort(tuple(rows[k] for k in reversed(keys)))]


def energy(points):
    p = points['phi']
    norm2 = points['Axx']**2+points['Ayy']**2+points['Azz']**2+2*points['Axy']**2
    if np.any((p==0)&(norm2!=0)):
        raise ValueError('Intact point carries recoverable strain')
    return np.sum(points['weight']*G*np.divide(norm2*(1-p)**2,M*p*(1+p),out=np.zeros_like(p),where=p!=0.))


def compare(left, right):
    peak = {}
    for k in range(1,13):
        for filename,keys,tolerances in [
                ('points',('cell','q'),dict(phi=1e-7,tauxx=1e-6,tauyy=1e-6,tauxy=1e-6,Axy=1e-11,signed_shear=1e-10,absolute_shear=1e-10)),
                ('sections',('section',),dict(V=1e-10,slip=1e-10,force=1e-5))]:
            pattern=f'{filename}-{k:04}*.csv'
            a,b = (read(folder,pattern,keys) for folder in (left,right))
            for key in keys:
                np.testing.assert_array_equal(a[key],b[key])
            for field,tol in tolerances.items():
                delta = max(abs(a[field]-b[field]))
                np.testing.assert_allclose(a[field],b[field],rtol=0,atol=tol)
                peak[field] = max(peak.get(field,0.),delta)
    return peak


def audit(folder):
    for k in range(1,13):
        pts = read(folder,f'points-{k:04}-r*.csv',('cell','q'))
        ledger = read(folder,f'balance-{k:04}.csv',('step',))[0]
        np.testing.assert_allclose(energy(pts),ledger['cohesive'],atol=2e-14,rtol=1e-12)
        assert ledger['phase_KKT']<=1e-7 and ledger['mechanical_residual']<=1e-9
        if k in (1,3,12):
            p = pts[(pts['cell']=='10_0:')&(pts['q']==5)][0]
            print(folder.parent.name,k,'phi',p['phi'],'Axy',p['Axy'],'storage',energy(pts),
                  'mechanical',ledger['mechanical_residual'],'KKT',ledger['phase_KKT'])
    return energy(pts)


def incoming_point(out, plateau=False):
    name,step,cell,q = ('interior-parent.csv',2,'18_0:',14) if plateau else ('cohesive-parent.csv',3,'10_0:',5)
    parent = np.genfromtxt(out/name, delimiter=',', names=True)
    samples = read(out, f'points-{step:04}-r*.csv', ('cell','q'))
    end = samples[(samples['cell']==cell)&(samples['q']==q)][0]
    plane = parent['plane']*np.array([1,1,2])
    a = 2*plane@parent['incoming']
    endpoint = 2*plane@np.array([end['Axx'],end['Ayy'],end['Axy']])
    phase = parent['incoming_phase'][0]
    slip = end['signed_shear']-parent['incoming_signed_shear'][0]
    B = 1./(1.+.00125*G/(2.e8))
    recovered = (endpoint-B*slip)/(2*B-1)
    np.testing.assert_allclose(recovered,a,rtol=1e-10,atol=1e-29)
    compliance = M*phase*(1+phase)/(1-phase)**2
    stored = end['weight']*G*.5*a**2/compliance if compliance else 0.
    print(f'{step*1.25} ms, {cell} q{q}, incoming phase, shear, independently recovered shear, '
          'weighted storage (J/m)',phase,a,recovered,stored)
    return stored


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--receiver',action='store_true')
    args=parser.parse_args()
    root=args.root
    if args.receiver:
        incoming_point(root)
        raise SystemExit
    for tail in (1e-4,1e-8,1e-12,1e-16,0.):
        stored = incoming_point(root/'tails'/f'{tail:g}'/'output',plateau=True)
        if tail<=1e-12:
            assert stored < 1e-10
    for history in ('constant','hold'):
        a,b=[root/f'{history}-{i}/output' for i in (1,2)]
        audit(a)
        audit(b)
        print(history,'largest backend/layout differences',compare(a,b))
    energies=[audit(root/name/'output') for name in ('constant-1','clean','tail100')]
    # The small input perturbation must preserve the finite endpoint storage.
    np.testing.assert_allclose(energies,energies[0],atol=1e-9,rtol=1e-8)
