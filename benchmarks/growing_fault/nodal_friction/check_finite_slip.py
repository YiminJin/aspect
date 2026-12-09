"""Evaluate the frozen Stage B criteria on native receiver records and accepted node data."""
import argparse
from pathlib import Path
import re
import numpy as np

from check import MC, records, shards, write
from finite_slip import CELL, bubble, bubble_gradient, fields, lobes, moments
from run import B, ETA, G, H, KNOT, M, START, T, shape


def frame(x, y, shift):
    dx, dy = x-shift-START[0], y-START[1]
    s, n = (dx+dy)/np.sqrt(2), (dy-dx)/np.sqrt(2)
    active = (abs(n)<=.105) & (s>=0) & (s<=.8)
    return s, active, shape(s)*active[:, None]


def reference(x, y, shift, force):
    phase, rate = fields(x-shift,y)
    _, _, N = frame(x,y,shift)
    c = MC*phase*(1+phase)/(1-phase)**2
    a = c*(2500-N@force)/(G*B)-H*rate
    return phase, rate, 2500/B+G*H*rate, a


def rigid_trial(phase, parent, strain, area, N):
    compliance = MC*phase*(1+phase)/(1-phase)**2
    fraction = compliance/(1+compliance)
    free = (fraction*parent/G-strain/(1+compliance))/H
    mobility = fraction/(G*B*H)
    trial = np.linalg.solve(M+ETA*(N.T@((area*mobility)[:,None]*N)), N.T@(area*free))
    return free-mobility*(N@(ETA*trial))


def measure(case, speed, dest):
    folder = case/'output'
    keys = ['cell','q']
    source = shards(folder,'points-0000-r*.csv',keys)
    t = shards(folder,'trial-*.csv',keys)
    raw = shards(folder,'returned-1-*.csv',keys)
    end = shards(folder,'points-0001-r*.csv',keys)
    for table in [source,raw,end]:
        for key in keys:
            np.testing.assert_array_equal(t[key],table[key])
    d = records(folder/'nodes-1.csv')
    ledger = records(folder/'balance-0001.csv')[0]
    knot = records(folder/'knot-momentum.csv')[0]
    log = (case/'log').read_text()
    shift = H*speed
    x,y,area = t['x'],t['y'],t['area']
    s,active,N = frame(x,y,shift)
    _,v = moments(12)
    force = ETA*v
    phi,r,parent,a = reference(x,y,shift,force)
    _,r1,parent1,a1 = reference(end['x'],end['y'],2*shift,force)
    fails, metrics, stresses, profiles, nodes = [], [], [], [], []

    def metric(name, value, target, tolerance):
        passed = abs(value-target)<=tolerance
        metrics.append(dict(quantity=name,value=value,target=target,abs_tolerance=tolerance,passed=int(passed)))
        if not passed:
            fails.append(name)

    def stress(clock, table, weights, shift_at_clock, values, exact, gated=True):
        err = values-exact
        left,right = lobes(table['x']-shift_at_clock,table['y'])
        for region,mask in [('domain',np.ones(len(err),bool)),('supports',(left+right)>0),
                            ('positive',left>0),('negative',right>0),('tails',(left+right)==0)]:
            i = np.flatnonzero(mask)[np.argmax(abs(err[mask]))]
            rms = np.sqrt(np.average(err[mask]**2,weights=weights[mask]))
            stresses.append(dict(clock=clock,region=region,max_Pa=abs(err[i]),rms_Pa=rms,cell=table['cell'][i],
                                 q=table['q'][i],x_m=table['x'][i],y_m=table['y'][i],actual_Pa=values[i],exact_Pa=exact[i]))
            if gated and region=='domain':
                metric(clock+' maximum Pa',abs(err[i]),0.,600.)
            if gated and region=='supports':
                metric(clock+' support RMS Pa',rms,0.,200.)

    _,_,p0,_ = reference(source['x'],source['y'],0.,force)
    stress('source',source,source['weight'],0.,.5*(source['tauyy']-source['tauxx']),p0,False)
    stress('arriving',t,area,shift,t['parent_tau'],parent)
    # The observer's trial is the prescribed rigid field. Recovery at an
    # accepted candidate is a separate buffer at these same coordinates.
    stage = .5*(t['returned_tau']+t['parent_tau'])
    stress('rigid stage',t,area,shift,stage,np.full_like(x,2500.))
    p1 = 5000-parent
    stress('recovered',t,area,shift,raw['returned_tau'],p1)
    stress('published',end,end['weight'],2*shift,.5*(end['tauyy']-end['tauxx']),5000-parent1)
    probe = np.argmin((x-1.5)**2+(y-.8)**2)
    for clock,value,target in [('arriving',t['parent_tau'],2500.125),('stage',stage,2500.),('recovered',t['returned_tau'],2499.875)]:
        metric('interior '+clock+' Pa',value[probe],target,.01)
    if speed:
        wrong = max(abs(t['parent_tau']-(2500/B+G*H*fields(x-2*shift,y)[1])))
        if not wrong>7000:
            fails.append('wrong clock')
    else:
        wrong = 0.

    rigid_rate = rigid_trial(t['phi'],t['parent_tau'],t['parent_a'],area,N)
    exact_rate = rigid_trial(phi,parent,a,area,N)
    np.testing.assert_allclose(t['rate'],rigid_rate,rtol=1e-8,atol=2e-10)
    np.testing.assert_allclose(t['returned_tau'],(2*B-1)*t['parent_tau']-2*G*B*H*rigid_rate,rtol=1e-11,atol=1e-7)
    np.testing.assert_allclose(t['returned_a'],(2*B-1)*t['parent_a']+2*B*H*rigid_rate,rtol=1e-11,atol=2e-13)
    x0,y0 = knot['x0'],knot['y0']
    np.testing.assert_allclose([x0,y0],np.floor((START+KNOT[1]*T+[shift,0])/CELL)*CELL,atol=1e-14,rtol=0)
    ix = (x>x0)&(x<x0+CELL)&(y>y0)&(y<y0+CELL)
    grad = area[ix]*bubble_gradient(x[ix],y[ix],x0,y0)
    slip = G*B*H*(grad@t['rate'][ix])
    maxwell = -B*(grad@t['parent_tau'][ix])
    np.testing.assert_allclose(maxwell+slip,knot['residual_Pa_m'],atol=2e-8,rtol=1e-8)
    ref_slip = bubble(shift)
    metric('rigid knot momentum Pa m',knot['residual_Pa_m'],0.,.02*abs(ref_slip))
    metric('rigid knot slip term Pa m',slip,ref_slip,.02*abs(ref_slip))

    np.testing.assert_array_equal(d['id'],np.arange(4))
    end_s,end_active,_ = frame(end['x'],end['y'],2*shift)
    for table,station,inside in [(t,s,active),(end,end_s,end_active)]:
        label = np.searchsorted(KNOT,station,side='right')-1
        np.testing.assert_array_equal(table['node_left'],np.where(inside,label,-1))
        j = label[inside]
        np.testing.assert_allclose(table['xi'][inside],(station[inside]-KNOT[j])/(KNOT[j+1]-KNOT[j]),rtol=0,atol=3e-14)
    # Each physical cell owns one tensor product rule of area CELL squared.
    _,weights = np.polynomial.legendre.leggauss(6)
    mapped = np.outer(weights,weights).ravel()*CELL**2/4
    for table,w in [(t,area),(end,end['weight'])]:
        np.testing.assert_allclose(w,mapped[table['q']],atol=2e-17,rtol=1e-12)
        np.testing.assert_allclose(w.sum(),2.,atol=2e-13,rtol=0)
    for tag,delta in [('m',shift),('1',2*shift)]:
        np.testing.assert_allclose(d['x'+tag],START[0]+KNOT*T[0]+delta,atol=2e-14,rtol=0.)
        np.testing.assert_allclose(d['y'+tag],START[1]+KNOT*T[1],atol=2e-14,rtol=0.)
    for clock,table,w,delta in [('midpoint',t,area,shift),('endpoint',end,end['weight'],2*shift)]:
        metric(clock+' centroid m',np.average(table['x'],weights=w*table['phi']),.921875+delta,.001)
    rates = raw['signed_shear']/(2*H)
    np.testing.assert_allclose(raw['returned_a'],(2*B-1)*t['parent_a']+2*B*H*rates,rtol=1e-11,atol=2e-13)
    native_moments = N.T@(area*rates)
    np.testing.assert_allclose(native_moments,M@d['V'],rtol=1e-12,atol=2e-13)
    reactions = M@d['f']-ETA*native_moments
    np.testing.assert_allclose(reactions,0.,rtol=0,atol=2e-12)
    np.testing.assert_allclose(d['slip'],2*H*d['V'],rtol=0.,atol=1e-15)
    for j in range(4):
        metric(f'node {j} rate m/s',d['V'][j],v[j],.02*abs(v[j]))
        nodes.append(dict(id=j,s_m=KNOT[j],rate_m_s=d['V'][j],reference_m_s=v[j],relative_error=abs(d['V'][j]/v[j]-1),
                          reaction_Pa_m=reactions[j],measured_integral_m2_s=native_moments[j]))
    bulk_work = 2*H*(area@((N@d['f'])*rates))
    nodal_work = 2*H*(d['f']@M@d['V'])
    np.testing.assert_allclose([bulk_work,ledger['Df']],nodal_work,atol=1e-15,rtol=1e-12)
    metric('work-adjoint J/m',ledger['adjoint_error'],0.,1e-12)
    work_ref = 2*H*ETA*(v@M@v)
    metric('accepted work J/m',ledger['Df'],work_ref,.02*work_ref)

    for j,(lo,hi) in enumerate(zip(KNOT,KNOT[1:])):
        for quantity,err,mask,weights in [
                ('native shear rate (1/s)',rates-r,active&(s>=lo)&(s<hi),area),
                ('returned engineering strain',raw['returned_a']-((2*B-1)*a+2*B*H*r),active&(s>=lo)&(s<hi),area),
                ('published engineering strain',end['Ayy']-end['Axx']-((2*B-1)*a1+2*B*H*r1),
                 end_active&(end_s>=lo)&(end_s<hi),end['weight'])]:
            profiles.append(dict(segment=j,s0_m=lo,s1_m=hi,quantity=quantity,max_abs=max(abs(err[mask])),
                                 rms=np.sqrt(np.average(err[mask]**2,weights=weights[mask]))))
    tangent = list(map(float,re.findall(r'Nodal momentum tangent, epsilon [^,]+, relative error (\S+)',log)))
    assert len(tangent)==2 and max(tangent)<1e-7
    stats = dict(case=case.name,speed_m_s=speed,rigid_cell=knot['cell'],row=knot['row'],slip_Pa_m=slip,
                 maxwell_Pa_m=maxwell,assembled_row_Pa_m=knot['residual_Pa_m'],reference_slip_Pa_m=ref_slip,
                 exact_inputs_native_row_Pa_m=-grad@(B*parent[ix]-G*B*H*exact_rate[ix]),
                 rigid_rate_reconstruction_max_per_s=max(abs(t['rate']-rigid_rate)),
                 exact_inputs_max_shear_error_per_s=max(abs(exact_rate-r)),max_tangent_error=max(tangent),
                 bulk_work_J_m=bulk_work,nodal_work_J_m=nodal_work,max_wrong_clock_Pa=wrong,
                 max_incoming_strain_error=max(abs(t['parent_a']-a)),max_incoming_phase_error=max(abs(t['phi']-phi)),
                 interior_probe_x_m=x[probe],interior_probe_y_m=y[probe],signed_native_moment_max_defect_m2_s=max(abs(native_moments-M@d['V'])),
                 corrections=sum(map(int,re.findall(r'prescribed solves (\d+)',log))),
                 krylov_iterations=sum(map(int,re.findall(r'Growing FGMRES iterations (\d+)',log))),
                 retries=log.count('Repeating the current time step'),
                 wall_s=float(re.findall(r'Total wallclock time elapsed since start\s*\|\s*([\d.]+)s',log)[-1]))
    dest.mkdir(parents=True,exist_ok=True)
    for name,rows in [('metrics',metrics),('stresses',stresses),('nodes',nodes),('profiles',profiles),('run',[stats])]:
        write(dest/(case.name+'-'+name+'.csv'), rows)
    return fails


def compare_ranks(one,two,dest):
    """Report every column at the frozen MPI tolerances, even after a physical failure."""
    report, failed = [], []
    for pattern,keys in [('points-0000-r*.csv',['cell','q']),('trial-*.csv',['cell','q']),('nodes-1.csv',['id']),
                         ('returned-1-*.csv',['cell','q']),('points-0001-r*.csv',['cell','q'])]:
        a,b = (shards(c/'output',pattern,keys) for c in [one,two])
        for field in a.dtype.names:
            if field in keys or field=='node_left':
                np.testing.assert_array_equal(a[field],b[field])
                continue
            atol = 1e-8 if 'tau' in field or field=='f' else 1e-11
            diff = abs(a[field]-b[field])
            outside = ~np.isclose(a[field],b[field],rtol=3e-11,atol=atol)
            i = np.argmax(diff)
            report.append(dict(records=pattern,column=field,max_abs_difference=diff[i],
                               identity='/'.join(str(a[k][i]) for k in keys),one=a[field][i],two=b[field][i],
                               abs_tolerance=atol,rel_tolerance=3e-11,violations=sum(outside)))
            if np.any(outside):
                failed.append(pattern+' '+field+' rank comparison')
    write(dest/'rank-comparison.csv',report)
    return failed


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('case',type=Path)
    p.add_argument('speed',type=float,choices=[0.,6.])
    p.add_argument('dest',type=Path)
    p.add_argument('--compare',type=Path)
    args = p.parse_args()
    failed = measure(args.case,args.speed,args.dest)
    if args.compare:
        failed.extend(compare_ranks(args.compare,args.case,args.dest))
    if failed:
        raise SystemExit('Failed checks: '+', '.join(failed))
