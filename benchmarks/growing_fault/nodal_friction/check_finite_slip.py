"""Evaluate the frozen Stage B criteria on native receiver records and accepted node data."""
import argparse
from pathlib import Path
import re
import numpy as np

from check import MC, records, shards, write
from finite_slip import bubble, bubble_gradient, fields, lobes, moments
from run import B, ETA, G, H, KNOT, M, START, T, shape


def frame(x, y, shift):
    dx, dy = x-shift-START[0], y-START[1]
    s, n = (dx+dy)/np.sqrt(2), (dy-dx)/np.sqrt(2)
    active = (abs(n)<=.105) & (s>=0) & (s<=.8)
    return s, active, shape(s)*active[:, None]


def reference(x, y, shift, force, sense=1):
    phase, rate = fields(x-shift,y)
    rate = sense*rate
    _, _, N = frame(x,y,shift)
    c = MC*phase*(1+phase)/(1-phase)**2
    a = c*(sense*2500-N@force)/(G*B)-H*rate
    return phase, rate, sense*2500/B+G*H*rate, a


def rigid_trial(phase, parent, strain, area, N, rsf=False):
    compliance = MC*phase*(1+phase)/(1-phase)**2
    fraction = compliance/(1+compliance)
    free = (fraction*parent/G-strain/(1+compliance))/H
    mobility = fraction/(G*B*H)
    K = N.T@((area*mobility)[:,None]*N)
    rhs = N.T@(area*free)
    if rsf:
        from scipy.optimize import root
        from signed_reference import integrate
        def residual(v):
            f,_ = integrate(v,8,4)
            return M@v+K@f-rhs
        sol = root(residual,np.linalg.solve(M+ETA*K,rhs),tol=1.e-11)
        assert np.max(abs(residual(sol.x)))<1e-12
        f,_ = integrate(sol.x,8,4)
    else:
        f = ETA*np.linalg.solve(M+ETA*K,rhs)
    return free-mobility*(N@f)


def stress_errors(clock, table, weights, shift_at_clock, values, exact):
    err = values-exact
    left,right = lobes(table['x']-shift_at_clock,table['y'])
    for region,mask in [('domain',np.ones(len(err),bool)),('supports',(left+right)>0),
                        ('positive',left>0),('negative',right>0),('tails',(left+right)==0)]:
        i = np.flatnonzero(mask)[np.argmax(abs(err[mask]))]
        rms = np.sqrt(np.average(err[mask]**2,weights=weights[mask]))
        yield dict(clock=clock,region=region,max_Pa=abs(err[i]),rms_Pa=rms,cell=table['cell'][i],
                             q=table['q'][i],x_m=table['x'][i],y_m=table['y'][i],actual_Pa=values[i],exact_Pa=exact[i])


def mesh_dimensions(case):
    deck = (case/'case.prm').read_text()
    subdivisions = [int(re.findall(rf'^\s*set {axis} repetitions\s*=\s*(\d+)\s*$',deck,re.M)[-1])
                    for axis in ('X','Y')]
    return np.array([2.,1.])/subdivisions


def check_native_grid(table, weights, dimensions):
    """Check physical cell identity, the six-by-six Gauss rule and the area."""
    dx, dy = dimensions
    nx, ny = round(2/dx), round(1/dy)
    z, w = np.polynomial.legendre.leggauss(6)
    q = table['q'].reshape(-1,36)
    np.testing.assert_array_equal(q,np.tile(np.arange(36),(nx*ny,1)))
    cell = table['cell'].reshape(-1,36)
    assert np.all(cell == cell[:,:1]) and len(np.unique(cell[:,0]))==nx*ny
    x,y = (table[k].reshape(-1,36) for k in ('x','y'))
    ix,iy = np.floor(x[:,:1]/dx).astype(int), np.floor(y[:,:1]/dy).astype(int)
    assert np.all((ix>=0)&(ix<nx)) and np.all((iy>=0)&(iy<ny))
    np.testing.assert_array_equal(np.sort((nx*iy+ix).ravel()),np.arange(nx*ny))
    np.testing.assert_allclose(x,dx*(ix+(1+z[q//6])/2),rtol=0,atol=2e-14)
    np.testing.assert_allclose(y,dy*(iy+(1+z[q%6])/2),rtol=0,atol=2e-14)
    np.testing.assert_allclose(weights,np.outer(w,w).ravel()[table['q']]*dx*dy/4,atol=2e-17,rtol=1e-12)
    np.testing.assert_allclose(weights.sum(),2.,atol=2e-13,rtol=0)


def knot_test(knot, trial, shift, dimensions):
    origin = np.floor((START+KNOT[1]*T+[shift,0])/dimensions)*dimensions
    np.testing.assert_allclose([knot['x0'],knot['y0'],knot['dx'],knot['dy']],
                               [*origin,*dimensions],atol=1e-14,rtol=0)
    x,y = trial['x'],trial['y']
    ix = (x>origin[0])&(x<origin[0]+dimensions[0])&(y>origin[1])&(y<origin[1]+dimensions[1])
    assert ix.sum()==36 and np.all(trial['cell'][ix]==knot['cell'])
    return ix,trial['area'][ix]*bubble_gradient(x[ix],y[ix],*origin,*dimensions)


def measure(case, speed, dest, rsf=False, sense=1):
    folder = case/'output'
    if not (folder/'balance-0001.csv').is_file():
        raise SystemExit(f"{case}: missing accepted step 1 balance. Inspect the solver log before measuring publication.")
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
    v *= sense
    if rsf:
        from signed_reference import integrate
        force,reference_work = integrate(v)
    else:
        force = ETA*v
    rel = .005 if rsf and not speed else .02
    phi,r,parent,a = reference(x,y,shift,force,sense)
    _,r1,parent1,a1 = reference(end['x'],end['y'],2*shift,force,sense)
    fails, metrics, stresses, profiles, nodes = [], [], [], [], []

    def metric(name, value, target, tolerance):
        passed = abs(value-target)<=tolerance
        metrics.append(dict(quantity=name,value=value,target=target,abs_tolerance=tolerance,passed=int(passed)))
        if not passed:
            fails.append(name)

    def stress(clock, table, weights, shift_at_clock, values, exact, gated=True):
        for row in stress_errors(clock,table,weights,shift_at_clock,values,exact):
            stresses.append(row)
            if gated and row['region']=='domain':
                metric(clock+' maximum Pa',row['max_Pa'],0.,600.)
            if gated and row['region']=='supports':
                metric(clock+' support RMS Pa',row['rms_Pa'],0.,200.)

    _,_,p0,_ = reference(source['x'],source['y'],0.,force,sense)
    stress('source',source,source['weight'],0.,.5*(source['tauyy']-source['tauxx']),p0,False)
    stress('arriving',t,area,shift,t['parent_tau'],parent)
    # The observer's trial is the prescribed rigid field. Recovery at an
    # accepted candidate is a separate buffer at these same coordinates.
    stage = .5*(t['returned_tau']+t['parent_tau'])
    stress('rigid stage',t,area,shift,stage,np.full_like(x,sense*2500.))
    p1 = sense*5000-parent
    stress('recovered',t,area,shift,raw['returned_tau'],p1)
    stress('published',end,end['weight'],2*shift,.5*(end['tauyy']-end['tauxx']),sense*5000-parent1)
    probe = np.argmin((x-1.5)**2+(y-.8)**2)
    for clock,value,target in [('arriving',t['parent_tau'],2500.125),('stage',stage,2500.),('recovered',t['returned_tau'],2499.875)]:
        metric('interior '+clock+' Pa',value[probe],sense*target,.01)
    if speed:
        wrong = max(abs(t['parent_tau']-sense*(2500/B+G*H*fields(x-2*shift,y)[1])))
        if not wrong>7000:
            fails.append('wrong clock')
    else:
        wrong = 0.

    rigid_rate = rigid_trial(t['phi'],t['parent_tau'],t['parent_a'],area,N,rsf)
    exact_rate = rigid_trial(phi,parent,a,area,N,rsf)
    np.testing.assert_allclose(t['rate'],rigid_rate,rtol=1e-8,atol=2e-10)
    np.testing.assert_allclose(t['returned_tau'],(2*B-1)*t['parent_tau']-2*G*B*H*rigid_rate,rtol=1e-11,atol=1e-7)
    np.testing.assert_allclose(t['returned_a'],(2*B-1)*t['parent_a']+2*B*H*rigid_rate,rtol=1e-11,atol=2e-13)
    dimensions = mesh_dimensions(case)
    for table,col in [(source,'weight'),(t,'area'),(end,'weight')]:
        check_native_grid(table,table[col],dimensions)
    ix,grad = knot_test(knot,t,shift,dimensions)
    slip = G*B*H*(grad@t['rate'][ix])
    maxwell = -B*(grad@t['parent_tau'][ix])
    np.testing.assert_allclose(maxwell+slip,knot['residual_Pa_m'],atol=2e-8,rtol=1e-8)
    ref_slip = sense*bubble(shift,dimensions)
    metric('rigid knot momentum Pa m',knot['residual_Pa_m'],0.,.02*abs(ref_slip))
    metric('rigid knot slip term Pa m',slip,ref_slip,.02*abs(ref_slip))

    if rsf:
        metric('rigid knot Maxwell term Pa m',maxwell,-ref_slip,.02*abs(ref_slip))

    np.testing.assert_array_equal(d['id'],np.arange(4))
    end_s,end_active,_ = frame(end['x'],end['y'],2*shift)
    for table,station,inside in [(t,s,active),(end,end_s,end_active)]:
        label = np.searchsorted(KNOT,station,side='right')-1
        np.testing.assert_array_equal(table['node_left'],np.where(inside,label,-1))
        j = label[inside]
        np.testing.assert_allclose(table['xi'][inside],(station[inside]-KNOT[j])/(KNOT[j+1]-KNOT[j]),rtol=0,atol=3e-14)
    for tag,delta in [('m',shift),('1',2*shift)]:
        np.testing.assert_allclose(d['x'+tag],START[0]+KNOT*T[0]+delta,atol=2e-14,rtol=0.)
        np.testing.assert_allclose(d['y'+tag],START[1]+KNOT*T[1],atol=2e-14,rtol=0.)
    for clock,table,w,delta in [('midpoint',t,area,shift),('endpoint',end,end['weight'],2*shift)]:
        metric(clock+' centroid m',np.average(table['x'],weights=w*table['phi']),.921875+delta,.001)
    rates = raw['signed_shear']/(2*H)
    np.testing.assert_allclose(raw['returned_a'],(2*B-1)*t['parent_a']+2*B*H*rates,rtol=1e-11,atol=2e-13)
    native_moments = N.T@(area*rates)
    np.testing.assert_allclose(native_moments,M@d['V'],rtol=1e-12,atol=2e-13)
    if rsf:
        projected,line_work = integrate(d['V'],8,4)
        reactions = M@(d['f']-projected)
        for j in range(4):
            metric(f'kinematic row {j}',(native_moments-M@d['V'])[j],0.,1e-9*max(abs(M@v)))
            metric(f'resistance row {j}',reactions[j],0.,1e-9*max(abs(M@force)))
            metric(f'node {j} projected Pa',d['f'][j],force[j],rel*abs(force[j]))
    else:
        reactions = M@d['f']-ETA*native_moments
        np.testing.assert_allclose(reactions,0.,rtol=0,atol=2e-12)
    np.testing.assert_allclose(d['slip'],2*H*d['V'],rtol=0.,atol=1e-15)
    for j in range(4):
        metric(f'node {j} rate m/s',d['V'][j],v[j],rel*abs(v[j]))
        nodes.append(dict(id=j,s_m=KNOT[j],rate_m_s=d['V'][j],reference_m_s=v[j],relative_error=abs(d['V'][j]/v[j]-1),
                          reaction_Pa_m=reactions[j],measured_integral_m2_s=native_moments[j]))
    bulk_work = 2*H*(area@((N@d['f'])*rates))
    nodal_work = 2*H*(d['f']@M@d['V'])
    if rsf:
        for name,work in [('native',bulk_work),('ledger',ledger['Df']),('fixed law',line_work[0])]:
            metric(name+' work identity J/m',work,nodal_work,1e-10)
        _, refined_work = integrate(d['V'])
        metric('refined identity J/m',refined_work[0],nodal_work,1.e-5)
        for i,name in [(2,'positive'),(3,'negative')]:
            metric(name+' work J/m',refined_work[i],reference_work[i],.01*reference_work[i])
        work_ref = reference_work[0]
    else:
        np.testing.assert_allclose([bulk_work,ledger['Df']],nodal_work,atol=1e-15,rtol=1e-12)
        work_ref = 2*H*ETA*(v@M@v)
    metric('work-adjoint J/m',ledger['adjoint_error'],0.,1e-10 if rsf else 1e-12)
    metric('accepted work J/m',ledger['Df'],work_ref,rel*work_ref)

    for j,(lo,hi) in enumerate(zip(KNOT,KNOT[1:])):
        for quantity,err,mask,weights in [
                ('native shear rate (1/s)',rates-r,active&(s>=lo)&(s<hi),area),
                ('returned engineering strain',raw['returned_a']-((2*B-1)*a+2*B*H*r),active&(s>=lo)&(s<hi),area),
                ('published engineering strain',end['Ayy']-end['Axx']-((2*B-1)*a1+2*B*H*r1),
                 end_active&(end_s>=lo)&(end_s<hi),end['weight'])]:
            profiles.append(dict(segment=j,s0_m=lo,s1_m=hi,quantity=quantity,max_abs=max(abs(err[mask])),
                                 rms=np.sqrt(np.average(err[mask]**2,weights=weights[mask]))))
    tangent = list(map(float,re.findall(r'Nodal momentum tangent, epsilon [^,]+, relative error (\S+)',log)))
    if rsf:
        assert len(tangent)>=5 and sum(e<=1e-7 for e in tangent)>=2
        check_station_histories(folder,d,sense,dest,case.name)
    else:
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
    if rsf:
        stats.update(fixed_line_work_J_m=line_work[0], refined_line_work_J_m=refined_work[0],
                     damping_J_m=refined_work[1], rsf_J_m=refined_work[0]-refined_work[1])
        sweep=re.findall(r'Nodal momentum tangent, epsilon ([^,]+), relative error (\S+)',log)
        write(dest/(case.name+'-bulk-tangent.csv'),
              [dict(epsilon=eps,relative_error=err) for eps,err in sweep])
    for name,rows in [('metrics',metrics),('stresses',stresses),('nodes',nodes),('profiles',profiles),('run',[stats])]:
        write(dest/(case.name+'-'+name+'.csv'), rows)
    return fails


def check_station_histories(folder,nodes,sense,dest,name):
    from signed_reference import age, law, SEED
    data = records(folder/'ages-1.csv')
    assert len(data)==96
    g,w = np.polynomial.legendre.leggauss(8)
    np.testing.assert_array_equal(data['element'],np.repeat(np.arange(3),32))
    xi = np.tile(np.concatenate([(panel+.5*(1+g))/4 for panel in range(4)]),3)
    np.testing.assert_allclose(data['xi'],xi,atol=2e-15,rtol=0)
    np.testing.assert_allclose(data['weight'],np.tile(w/8,12),atol=2e-15,rtol=0)
    j = data['element']
    n = shape(KNOT[j]+xi*np.diff(KNOT)[j])
    v, parent = n@nodes['V'], n@SEED
    np.testing.assert_array_equal(data['pressure'],3000*np.ones(96))
    np.testing.assert_allclose(data['rate'],v,atol=5e-16,rtol=1e-13)
    stage,endpoint = age(v,parent,H),age(v,parent,2*H)
    for key,ref in [('parent',parent),('midpoint',stage),('endpoint',endpoint)]:
        np.testing.assert_allclose(data[key],ref,atol=1e-11,rtol=1e-10)
    np.testing.assert_allclose(data['traction'],law(v,stage),atol=1e-10,rtol=1e-12)
    dv=1e-6*np.maximum(abs(v),1e-4)
    slope=(law(v+dv,age(v+dv,parent,H))-law(v-dv,age(v-dv,parent,H)))/(2*dv)
    np.testing.assert_allclose(data['slope'],slope,rtol=1e-7)
    curve=records(folder/'curve-tangent.csv')
    assert np.any((curve['relative_error'][1:]<=1e-6)&(curve['relative_error'][:-1]<=1e-6))
    dest.mkdir(exist_ok=True,parents=True)
    write(dest/(name+'-ages.csv'),[dict(zip(data.dtype.names,row)) for row in data])
    write(dest/(name+'-curve-tangent.csv'),[dict(zip(curve.dtype.names,row)) for row in curve])


def compare_ranks(one,two,dest, *, trial_only=False):
    """Report every column at the frozen MPI tolerances, even after a physical failure."""
    report, failed = [], []
    tables=[('points-0000-r*.csv',['cell','q']),('trial-*.csv',['cell','q']),('nodes-1.csv',['id']),
            ('returned-1-*.csv',['cell','q']),('points-0001-r*.csv',['cell','q'])]
    if trial_only:
        tables = tables[:2]
    elif (one/'output/ages-1.csv').exists():
        tables.append(('ages-1.csv',['element','xi']))
    for pattern,keys in tables:
        a,b = (shards(c/'output',pattern,keys) for c in [one,two])
        for field in a.dtype.names:
            if field in keys or field=='node_left':
                np.testing.assert_array_equal(a[field],b[field])
                continue
            atol = 1e-8 if 'tau' in field or field in ('f','traction','slope') else 1e-11
            diff = abs(a[field]-b[field])
            outside = ~np.isclose(a[field],b[field],rtol=3e-11,atol=atol)
            i = np.argmax(diff)
            first = np.flatnonzero(outside)[:1]
            report.append(dict(records=pattern,column=field,max_abs_difference=diff[i],
                               identity='/'.join(str(a[k][i]) for k in keys),one=a[field][i],two=b[field][i],
                               abs_tolerance=atol,rel_tolerance=3e-11,violations=np.count_nonzero(outside),
                               first_violation="/".join(str(a[k][first[0]]) for k in keys) if len(first) else ""))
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
    p.add_argument('--rsf',action='store_true')
    p.add_argument('--sense',type=int,choices=(-1,1),default=1)
    args = p.parse_args()
    failed = measure(args.case,args.speed,args.dest,args.rsf,args.sense)
    if args.compare:
        failed.extend(compare_ranks(args.compare,args.case,args.dest))
    if failed:
        raise SystemExit('Failed checks: '+', '.join(failed))
