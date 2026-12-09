"""Compare exact-cell L2 representation and production transport on the same Eulerian receivers."""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np
from numpy.polynomial import Polynomial
from numpy.polynomial.legendre import leggauss, legvander
from numpy.polynomial.polynomial import polyval

ROOT=Path(__file__).resolve().parents[4]
sys.path.insert(0,str(ROOT/'benchmarks/growing_fault/nodal_friction'))
from run import CENTERS, ETA, G, H, KNOT, M, START, T, WIDTH, reference
from check import records, shards


def pulse(x,center,smooth):
    z=(x-center)/WIDTH
    if smooth:
        return np.maximum(0.,1-z*z)**4
    return np.maximum(0.,1-abs(z))


def axis_projection(count,origin,width,center,smooth):
    """Integrate cell moments split at all pulse breaks. Enclose the axis error
    by checking every endpoint and stationary point of each polynomial piece."""
    dx=width/count
    nodes,weights=leggauss(8)
    coeffs=np.zeros((count,3))
    error=0.
    for cell in range(count):
        left=origin+cell*dx
        bounds=sorted({left,left+dx,*[v for v in (center-WIDTH,center,center+WIDTH) if left<v<left+dx]})
        if left+dx<=center-WIDTH or left>=center+WIDTH:
            continue
        modes=np.zeros(3)
        for lo,hi in zip(bounds,bounds[1:]):
            x=(lo+hi+(hi-lo)*nodes)/2
            modes+=(legvander(2*(x-left)/dx-1,2).T@(weights*pulse(x,center,smooth)))*(hi-lo)/(2*dx)*[1,3,5]
        coeffs[cell]=np.polynomial.legendre.leg2poly(modes)
        for lo,hi in zip(bounds,bounds[1:]):
            x=Polynomial([.5*(lo+hi),.5*(hi-lo)])
            z=(x-center)/WIDTH
            exact=Polynomial([0.])
            if abs(z(0))<1:
                exact=(1-z*z)**4 if smooth else 1-np.sign(z(0))*z
            proj=Polynomial(coeffs[cell])(2*(x-left)/dx-1)
            diff=exact-proj
            roots=diff.deriv().roots()
            interior=roots.real[(abs(roots.imag)<1e-8)&(abs(roots.real)<1)]
            error=max(error,max(abs(diff(np.r_[-1.,interior,1.]))))
    return coeffs,error


def stress(x,y,nx,smooth,time,sign):
    """Exact physical resolved stress, its Q2 projection, and a uniform error bound (Pa)."""
    dx=2/nx
    ix=np.minimum((x/dx).astype(int),nx-1)
    iy=np.minimum((y/dx).astype(int),nx//2-1)
    u=2*(x/dx-ix)-1
    v=2*(y/dx-iy)-1
    base=2500+1200*(x-6*time+y-1.5) if smooth else np.full_like(x,2500.+sign*.125)
    exact=base.copy()
    projected=base.copy()
    bound=0.
    amplitude=.0004 if smooth else 4.
    for (cx,cy),weight in zip(CENTERS,(1.,-.65)):
        cx+=6*time
        px,ex=axis_projection(nx,0.,2.,cx,smooth)
        py,ey=axis_projection(nx//2,0.,1.,cy,smooth)
        factor=sign*G*H*amplitude*weight
        exact+=factor*pulse(x,cx,smooth)*pulse(y,cy,smooth)
        projected+=factor*polyval(u,px[ix].T,tensor=False)*polyval(v,py[iy].T,tensor=False)
        # |XY-PxPy| <= ex + (1+ex)*ey for unit-height factors.
        bound+=abs(factor)*(ex+ey+ex*ey)
    return exact,projected,bound


def measure(case,cells,smooth,outgoing=None):
    out=case/'output'
    stage=shards(out,'trial-*.csv',['cell','q'])
    raw=shards(out,'returned-1-*.csv',['cell','q'])
    end=shards(out,'points-0001-r*.csv',['cell','q'])
    for key in ('cell','q'):
        np.testing.assert_array_equal(stage[key],raw[key])
    nodes=records(out/'nodes-1.csv')
    slips=nodes['V']
    for clock,time in [('m',H),('1',2*H)]:
        np.testing.assert_allclose(nodes['x'+clock],START[0]+KNOT*T[0]+6*time,atol=3e-14,rtol=0.)
        np.testing.assert_allclose(nodes['y'+clock],START[1]+KNOT*T[1],atol=3e-14,rtol=0.)
    _,ref=reference(.0004 if smooth else 4.,16 if smooth else 6,smooth)
    work=records(out/'balance-0001.csv')[0]['Df']
    refwork=2*H*ETA*(ref@M@ref)
    result=dict(case=case.name,cells=cells,dx_m=2/cells,rate_error_m_s=max(abs(slips-ref)),
                work_J_m=work,reference_work_J_m=refwork,work_error_J_m=abs(work-refwork))
    for j,(rate,target) in enumerate(zip(slips,ref)):
        result[f'rate_{j}_m_s']=rate
        result[f'reference_rate_{j}_m_s']=target
    source=shards(out,'points-0000-r*.csv',['cell','q'])
    comparisons=[('source',source,source['weight'],(source['tauyy']-source['tauxx'])*.5,0.,1),
            ('incoming',stage,stage['area'],stage['parent_tau'],H,1),
            ('returned',stage,stage['area'],raw['returned_tau'],H,-1),
            ('published',end,end['weight'],(end['tauyy']-end['tauxx'])*.5,2*H,-1)]
    if outgoing:
        # Separate run initialized from the analytically recovered stress.
        # Its first DG leg advances that field from X_m to X_1 before mechanics.
        initial=shards(outgoing/'output','points-0000-r*.csv',['cell','q'])
        moved=shards(outgoing/'output','trial-*.csv',['cell','q'])
        comparisons.extend([('outgoing_source',initial,initial['weight'],(initial['tauyy']-initial['tauxx'])*.5,H,-1),
                            ('outgoing_only',moved,moved['area'],moved['parent_tau'],2*H,-1)])
    for name,tab,weights,values,t,sign in comparisons:
        x,y=tab['x'],tab['y']
        exact,projected,bound=stress(x,y,cells,smooth,t,sign)
        result[name+'_repr_bound_Pa']=bound
        for label,err in [('repr',projected-exact),('actual',values-exact),('versus_projection',values-projected)]:
            result[f'{name}_{label}_max_Pa']=max(abs(err))
            result[f'{name}_{label}_rms_Pa']=np.sqrt(np.average(err**2,weights=weights))
        assert max(abs(projected-exact)) <= bound+1e-8
        if smooth and name!='source':
            wrong=stress(x,y,cells,smooth,2*H if t==H else H,sign)[0]
            result[name+'_wrong_clock_Pa']=max(abs(values-wrong))
            assert bound<1 and max(abs(values-exact))<1 and max(abs(values-wrong))>30
    if smooth:
        resolved_stage=(stage['parent_tau']+stage['returned_tau'])*.5
        result['stage_stress_error_Pa']=max(abs(resolved_stage-(2500+1200*(stage['x']-6*H+stage['y']-1.5))))
        result['knot_momentum_Pa_m']=float(records(out/'knot-momentum.csv')[0]['residual_Pa_m'])
        assert result['stage_stress_error_Pa']<1.
        result['midpoint_centroid_m']=np.average(stage['x'],weights=stage['area']*stage['phi'])
        result['endpoint_centroid_m']=np.average(end['x'],weights=end['weight']*end['phi'])
        assert abs(result['midpoint_centroid_m']-.9675)<.001
        assert abs(result['endpoint_centroid_m']-.9975)<.001
        assert result['rate_error_m_s']<1e-5
        np.testing.assert_allclose(slips,ref,rtol=.04,atol=1e-13)
        assert abs(work/refwork-1)<.05 and result['work_error_J_m']<1e-5
        assert abs(records(out/'knot-momentum.csv')[0]['residual_Pa_m'])<.01
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--sharp',nargs=2,action='append',default=[],metavar=('NX','CASE'))
    parser.add_argument('--outgoing',nargs=2,action='append',default=[],metavar=('NX','CASE'))
    parser.add_argument('--smooth',nargs=2,action='append',default=[],metavar=('NX','CASE'))
    args=parser.parse_args()
    outgoing={int(n):Path(case) for n,case in args.outgoing}
    data=[measure(Path(case),int(n),is_smooth,None if is_smooth else outgoing.get(int(n))) for is_smooth,cases in [(False,args.sharp),(True,args.smooth)] for n,case in cases]
    with args.output.open('w') as f:
        writer=csv.DictWriter(f,list(dict.fromkeys(k for row in data for k in row)),lineterminator='\n')
        writer.writeheader()
        writer.writerows(data)
    for r in data:
        print(r['case'],r['rate_error_m_s'],r['work_error_J_m'],r['incoming_actual_max_Pa'],r['returned_actual_max_Pa'],r['published_actual_max_Pa'])
