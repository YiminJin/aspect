"""Check the pilot's physical equations and preserve the first failed comparison."""
import argparse
import csv
from pathlib import Path
import re
import numpy as np
from numpy.polynomial.legendre import leggauss
from run import KNOT,START,T,WIDTH,M,ETA,B,G,H,CENTERS,shape,fields,reference

MC=2*1.e6*(26.6666666667/(8/3*.25))/1000**2


def records(path):
    return np.genfromtxt(path,delimiter=',',names=True,dtype=None,encoding='utf8',ndmin=1)


def shards(folder,pattern,keys):
    a=np.concatenate([records(f) for f in sorted(folder.glob(pattern))])
    return np.sort(a,order=keys)


def write(path,rows):
    with path.open('w') as out:
        writer=csv.DictWriter(out,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def operator(root,dest):
    one,two=[records(root/f'A-{n}/output/operator.csv') for n in (1,2)]
    for name in ['row','rate','bulk_power','nodal_power','area','probe_minus','probe_plus']:
        np.testing.assert_allclose(one[name],two[name],rtol=0.,atol=5e-12)
    analytic=.8*.02*np.array([1/24,17/96,-1/16,-1/32])
    rates=.02*np.array([0.,1.,-.5,0.])
    rows=[]
    for start in range(0,len(two),4):
        group=two[start:start+4]
        g=group[0]
        np.testing.assert_array_equal(group['node'],np.arange(4))
        assert g['active_owners']==2
        np.testing.assert_allclose(g['bulk_power'],g['nodal_power'],rtol=0.,atol=5e-12)
        if g['split'] and not g['vertical']:
            np.testing.assert_allclose(group['rate'],rates,rtol=0.,atol=2e-11)
            np.testing.assert_allclose(group['row'],analytic,rtol=0.,atol=2e-12)
            np.testing.assert_allclose(g['bulk_power'],2.,rtol=0.,atol=2e-10)
            np.testing.assert_allclose(g['area'],2*.105*.8,rtol=0.,atol=2e-13)
        if g['vertical']:
            np.testing.assert_allclose([g['probe_minus'],g['probe_plus']],[75.,225.],rtol=0.,atol=1e-9)
            assert abs(group['row'][0]-analytic[0])>4e-5
        else:
            np.testing.assert_allclose([g['xi_minus'],g['xi_plus']],[.5,.5],rtol=0.,atol=1e-12)
            np.testing.assert_allclose([g['probe_minus'],g['probe_plus']],[150.,150.],rtol=0.,atol=1e-9)
        for k,row in enumerate(group):
            item={name:row[name] for name in one.dtype.names}
            item.update(reference_row=analytic[k],reference_rate=rates[k],
                        serial_seconds=one[start]['seconds'],serial_points=one[start]['points'])
            rows.append(item)
    write(dest/'operator.csv',rows)


def material(x,y,amp,force):
    phi,r=fields(x,y,amp)
    c=MC*phi*(1+phi)/(1-phi)**2
    N=shape((x+y-sum(START))/np.sqrt(2.))
    a=c*(2500.-N@force)/(G*B)-H*r
    parent=2500./B+G*H*r
    return phi,r,c,parent,a


def continuum(amp,delta,order=12):
    # Source data are material-frame functions. Delta deliberately displaces
    # them relative to the stage curve in the timing control only.
    _,v=reference(amp)
    force=ETA*v
    z,w=leggauss(order)
    load=np.zeros(4)
    mobility=np.zeros((4,4))
    unrepresented=0.
    for cx,cy in CENTERS:
        # Subdivide on the source hats, both sets of knots, and normal caps.
        # In these source coordinates each break is a straight line y=c +/- x.
        cuts=[(-1.,sum(START)+np.sqrt(2.)*k-dx) for k in KNOT for dx in (0.,delta)]
        cuts += [(1.,START[1]-START[0]+delta+j*.105*np.sqrt(2.)) for j in (-1,1)]
        xs={cx-WIDTH,cx,cx+WIDTH}
        for slope,intercept in cuts:
            for y in (cy-WIDTH,cy,cy+WIDTH):
                q=(y-intercept)/slope
                if cx-WIDTH<q<cx+WIDTH: xs.add(q)
            for m,b in cuts:
                if m!=slope:
                    q=(b-intercept)/(slope-m)
                    if cx-WIDTH<q<cx+WIDTH: xs.add(q)
        xs=sorted(xs)
        for left,right in zip(xs,xs[1:]):
            for x,wx in zip((left+right+(right-left)*z)/2,w*(right-left)/2):
                ys={cy-WIDTH,cy,cy+WIDTH}
                ys.update(m*x+b for m,b in cuts if cy-WIDTH<m*x+b<cy+WIDTH)
                ys=sorted(ys)
                for lo,hi in zip(ys,ys[1:]):
                    y=(lo+hi+(hi-lo)*z)/2
                    phi,r,c,parent,a=material(x,y,amp,force)
                    F=c/(1+c)
                    free=(F*parent/G-a/(1+c))/H
                    mu=F/(G*B*H)
                    station=(x+delta+y-sum(START))/np.sqrt(2)
                    normal=(y-START[1]-x-delta+START[0])/np.sqrt(2)
                    active=(station>=0)&(station<=.8)&(abs(normal)<.105)
                    N=shape(station)*active[:,None]
                    weight=wx*w*(hi-lo)/2
                    load+=N.T@(weight*free)
                    mobility+=N.T@((weight*mu)[:,None]*N)
                    unrepresented+=sum(weight*abs(r)*~active)
    return np.linalg.solve(M+ETA*mobility,load),load,mobility,unrepresented


def bulk(case,mode,cells,amp,speed,dest):
    folder=case/'output'
    t=shards(folder,'trial-*.csv',['x','y'])
    end=shards(folder,'points-0001-r*.csv',['cell','q'])
    raw=shards(folder,'returned-1-*.csv',['cell','q'])
    stage=np.sort(t,order=['cell','q'])
    for key in ('cell','q'): np.testing.assert_array_equal(raw[key],stage[key])
    d=records(folder/'nodes-1.csv')
    np.testing.assert_array_equal(d['id'],np.arange(4))
    for tag,time in [('m',H),('1',2*H)]:
        np.testing.assert_allclose(d['x'+tag],START[0]+KNOT*T[0]+speed*time,atol=2e-14,rtol=0.)
        np.testing.assert_allclose(d['y'+tag],START[1]+KNOT*T[1],atol=2e-14,rtol=0.)
    ledger=records(folder/'balance-0001.csv')[0]
    log=(case/'log').read_text()
    rows,v=reference(amp)
    vr,b,k,_=continuum(amp,0.)
    np.testing.assert_allclose(v,vr,rtol=0.,atol=1e-12)
    wrong,_,_,lost=continuum(amp,H*speed)
    V=d['V']; f=d['f']
    lhs=M@V
    # Every node is free. The weak resistance reaction has units Pa m.
    reaction=M@f-ETA*lhs
    np.testing.assert_allclose(reaction,0.,rtol=0,atol=2e-12)
    q=2*H*(f@lhs)
    np.testing.assert_allclose(q,ledger['Df'],atol=1e-15,rtol=1e-12)
    np.testing.assert_allclose(d['slip'],2*H*V,atol=1e-15,rtol=0.)
    force=ETA*v
    x=t['x']; y=t['y']; area=t['area']
    phi,r,c,parent,a=material(x-H*speed,y,amp,force)
    trial_centroid=np.average(x,weights=area*t['phi'])
    phi1,r1,c1,parent1,a1=material(end['x']-2*H*speed,end['y'],amp,force)
    analytic_tau=5000.-parent1
    analytic_a=(2*B-1)*a1+2*B*H*r1
    published_tau=.5*(end['tauyy']-end['tauxx'])
    rate=raw['signed_shear']/(2*H)
    a_end=end['Ayy']-end['Axx']
    # Raw full-duration recovery lives at the stage coordinates. The two
    # arrays use a fixed native rule but the rock at that index has moved.
    _,r_mid,c_mid,parent_mid,a_mid=material(stage['x']-H*speed,stage['y'],amp,force)
    raw_tau_ref=5000.-parent_mid
    raw_a_ref=(2*B-1)*a_mid+2*B*H*r_mid
    endpoint_centroid=np.average(end['x'],weights=end['weight']*end['phi'])
    # Raw increments for the first physical step (zero initial inventory).
    s=((stage['x']-H*speed-START[0])+(stage['y']-START[1]))/np.sqrt(2)
    n=((stage['y']-START[1])-(stage['x']-H*speed-START[0]))/np.sqrt(2)
    inside=(abs(n)<=.105)&(s>=0)&(s<=.8)
    N=shape(s)*inside[:,None]
    np.testing.assert_allclose(N.T@(stage['area']*rate),lhs,atol=2e-13,rtol=1e-12)
    unassigned=sum(stage['area']*abs(rate)*~inside)
    width=2./cells
    knot=records(folder/'knot-momentum.csv')[0]
    x0,y0=knot['x0'],knot['y0']
    # Integrate the x-velocity Q2 bubble on the one cell that contains node 1.
    # Cut analytic reference at all translated hat breaks, independent of
    # production quadrature. Intact Maxwell shear cancels the slip term.
    def grad(x,y):
        u=(x-x0)/width
        v=(y-y0)/width
        return 16*(1-2*u)*v*(1-v)/width
    z,w=leggauss(5)
    slip_ref=0.
    xs=sorted({x0,x0+width,*[xx+dd+H*speed for xx,_ in CENTERS for dd in (-WIDTH,0.,WIDTH) if x0<xx+dd+H*speed<x0+width]})
    ys=sorted({y0,y0+width,*[yy+dd for _,yy in CENTERS for dd in (-WIDTH,0.,WIDTH) if y0<yy+dd<y0+width]})
    for l,u in zip(xs,xs[1:]):
        for btm,top in zip(ys,ys[1:]):
            xx,yy=np.meshgrid((u+l+(u-l)*z)/2,(top+btm+(top-btm)*z)/2)
            _,rr=fields(xx-H*speed,yy,amp)
            slip_ref+=G*B*H*(u-l)*(top-btm)/4*np.sum(np.outer(w,w)*grad(xx,yy)*rr)
    ix=(x>x0)&(x<x0+width)&(y>y0)&(y<y0+width)
    slip_row=G*B*H*sum(area[ix]*t['rate'][ix]*grad(x[ix],y[ix]))
    # Independent dense solve at the rigid trial. Replace just the incoming
    # material fields with their exact midpoint values on the identical rule.
    # This isolates timing + DG transfer from FE integration and global Newton.
    coord=(x-H*speed-START[0]+y-START[1])/np.sqrt(2.)
    distance=(y-START[1]-x+H*speed+START[0])/np.sqrt(2.)
    shape_q=shape(coord)*(abs(distance)<=.105)[:,None]
    def solve_trial(phi_q,tau_q,a_q):
        compliance=MC*phi_q*(1+phi_q)/(1-phi_q)**2
        fraction=compliance/(1+compliance)
        free=(fraction*tau_q/G-a_q/(1+compliance))/H
        mu=fraction/(G*B*H)
        load=shape_q.T@(area*free)
        K=shape_q.T@((area*mu)[:,None]*shape_q)
        v_trial=np.linalg.solve(M+ETA*K,load)
        rates=free-mu*(shape_q@(ETA*v_trial))
        tau_stage=B*tau_q-G*B*H*rates
        row=-sum(area[ix]*tau_stage[ix]*grad(x[ix],y[ix]))
        return v_trial,rates,row
    trial_V,trial_rate,recovered_row=solve_trial(t['phi'],t['parent_tau'],t['parent_a'])
    np.testing.assert_allclose(trial_rate,t['rate'],rtol=1e-8,atol=2e-10)
    np.testing.assert_allclose(recovered_row,knot['residual_Pa_m'],rtol=1e-8,atol=2e-8)
    trial_tau=(2.*B-1.)*t['parent_tau']-2.*G*B*H*trial_rate
    trial_a=(2.*B-1.)*t['parent_a']+2.*B*H*trial_rate
    np.testing.assert_allclose(t['returned_tau'],trial_tau,rtol=1e-11,atol=1e-7)
    np.testing.assert_allclose(t['returned_a'],trial_a,rtol=1e-11,atol=2e-13)
    exact_trial_V,_,exact_row=solve_trial(phi,parent,a)
    # The first signed-material peak in a fixed cell distinguishes full-step
    # from midpoint histories long before a resistance is eliminated.
    peak=np.argmin((x-(CENTERS[0][0]+H*speed))**2+(y-CENTERS[0][1])**2)
    endpoint_phi,_,_,endpoint_parent,_=material(x[peak]-2*H*speed,y[peak],amp,force)
    foot_end=(end['x']-2*H*speed-START[0]+end['y']-START[1])/np.sqrt(2.)
    offset_end=(end['y']-START[1]-end['x']+2*H*speed+START[0])/np.sqrt(2.)
    active=(foot_end>=0)&(foot_end<=.8)&(abs(offset_end)<=.105)
    label=np.searchsorted(KNOT,foot_end,side='right')-1
    np.testing.assert_array_equal(end['node_left'],np.where(active,label,-1))
    jl=label[active]
    np.testing.assert_allclose(end['xi'][active],(foot_end[active]-KNOT[jl])/(KNOT[jl+1]-KNOT[jl]),rtol=0,atol=3e-14)
    profiles=[]
    s1=((end['x']-2*H*speed-START[0])+(end['y']-START[1]))/np.sqrt(2)
    normal=((end['y']-START[1])-(end['x']-2*H*speed-START[0]))/np.sqrt(2)
    for j,(lo,hi) in enumerate(zip(KNOT,KNOT[1:])):
        band=(s1>=lo)&(s1<hi)&(abs(normal)<.105)
        at_mid=(s>=lo)&(s<hi)&inside
        for key,err,mask,weights in [('rate_per_s',rate-r_mid,at_mid,stage['area']),('returned_strain',raw['returned_a']-raw_a_ref,at_mid,stage['area']),
                             ('strain',a_end-analytic_a,band,end['weight']),('returned_Pa',raw['returned_tau']-raw_tau_ref,at_mid,stage['area']),
                             ('published_Pa',published_tau-analytic_tau,band,end['weight'])]:
            profiles.append(dict(case=case.name,element=j,s0_m=lo,s1_m=hi,quantity=key,max_abs=max(abs(err[mask])),
                                 rms=np.sqrt(np.average(err[mask]**2,weights=weights[mask]))))
    work0=2*H*ETA*(v@M@v)
    report=dict(case=case.name,mid_centroid_m=trial_centroid,expected_mid_m=.9375+H*speed,
                max_V_error=max(abs(V-v)),fixed_trial_V_error=max(abs(trial_V-v)),exact_midpoint_V_error=max(abs(exact_trial_V-v)),
                timing_only_V_error=max(abs(wrong-v)),native_trial_row_Pa_m=recovered_row,exact_midpoint_row_Pa_m=exact_row,
                probe_x_m=x[peak],probe_y_m=y[peak],incoming_phi=t['phi'][peak],midpoint_phi=phi[peak],endpoint_phi=endpoint_phi,
                incoming_tau_Pa=t['parent_tau'][peak],midpoint_tau_Pa=parent[peak],endpoint_tau_Pa=endpoint_parent,
                max_kinematic_ref_error=max(abs(lhs-b+k@f)),
                work_J_m=q,ref_work_J_m=work0,work_defect_J_m=ledger['adjoint_error'],
                max_reaction_Pa_m=max(abs(reaction)),unassigned_abs_rate_m2_s=unassigned,
                ref_timing_only_unassigned_m2_s=lost,knot_cell=knot['cell'],knot_dof=knot['row'],
                momentum_Pa_m=knot['residual_Pa_m'],slip_load_Pa_m=slip_row,ref_slip_load_Pa_m=slip_ref,
                end_centroid_m=endpoint_centroid,expected_end_m=.9375+2*H*speed,
                incoming_transport_J_m=ledger['transport_energy']-ledger['outgoing_transport_energy'],
                projection_J_m=ledger['projection_energy'],outgoing_transport_J_m=ledger['outgoing_transport_energy'],
                max_rate_error=max(abs(rate-r_mid)),max_strain_error=max(abs(a_end-analytic_a)),
                max_returned_stress_error_Pa=max(abs(raw['returned_tau']-raw_tau_ref)),max_published_stress_error_Pa=max(abs(published_tau-analytic_tau)),
                max_tangent_error=max(map(float,re.findall(r'Nodal momentum tangent, epsilon [^,]+, relative error (\S+)',log))),
                solves=sum(map(int,re.findall(r'prescribed solves (\d+)',log))),repeats=log.count('Repeating the current time step'),
                phase_work_J_m=ledger['phase_work'],
                max_rank_rss_KiB=max(int(f.read_text().split()[0]) for f in folder.glob('memory-0001-r*.txt')),
                krylov_iterations=sum(map(int,re.findall(r'Growing FGMRES iterations (\d+)',log))),
                wall_s=float(re.findall(r'Total wallclock time elapsed since start\s*\|\s*([\d.]+)s',log)[-1]))
    nodes=[dict(case=case.name,id=j,exact_b=rows[j],measured_MV=lhs[j],exact_V=v[j],measured_V=V[j],
                exact_shifted_fields_V=wrong[j],exact_f=force[j],measured_f=f[j],reaction=reaction[j]) for j in range(4)]
    return report,nodes,profiles


def main(args):
    dest=args.results
    dest.mkdir(exist_ok=True,parents=True)
    operator(args.runs,dest)
    trials=[('static','static',32,4,0),('static-2','static',32,4,0),('static-high','static',32,4,0),
            ('moving-1','moving',32,4,6),('moving-2','moving',32,4,6),('moving-fine','moving',64,4,6),
            ('rigid-1','rigid',32,0,6),('retry-2','moving',32,4,6)]
    out=[]; nodes=[]; profiles=[]
    for name,mode,cells,amp,speed in trials:
        report,n,p=bulk(args.runs/name,mode,cells,amp,speed,dest)
        out.append(report); nodes.extend(n); profiles.extend(p)
    write(dest/'coupled.csv',out);write(dest/'nodes.csv',nodes);write(dest/'profiles.csv',profiles)
    for name in ('static','moving'):
        a,b=(args.runs/(name if name=='static' else 'moving-1')/'output',args.runs/(name+'-2')/'output')
        for pattern,keys in [('nodes-1.csv',['id']),('points-0001-r*.csv',['cell','q']),
                             ('returned-1-*.csv',['cell','q'])]:
            aa,bb=(shards(d,pattern,keys) for d in [a,b])
            for field in aa.dtype.names:
                if field in keys or field=='node_left':
                    np.testing.assert_array_equal(aa[field],bb[field])
                else:
                    # Stress and force have units Pa. The remaining columns
                    # are coordinates, weights, strain, phase, slip and rate.
                    atol=1e-8 if 'tau' in field or field=='f' else 1e-11
                    np.testing.assert_allclose(aa[field],bb[field],rtol=3e-11,atol=atol)
    for path in (args.runs/'moving-2/output').glob('*.csv'):
        assert path.read_bytes()==(args.runs/'retry-2/output'/path.name).read_bytes(),path
    assert out[-1]['repeats']==1
    for r in out:
        print(r['case'],'max rate error m/s',r['max_V_error'],'momentum Pa m',r['momentum_Pa_m'],
              'stage phase centroid error m',r['mid_centroid_m']-r['expected_mid_m'])
    rigid=next(r for r in out if r['case']=='rigid-1')
    assert rigid['max_rate_error']<1e-10 and abs(rigid['phase_work_J_m'])<1e-12 and rigid['work_J_m']<1e-20
    # Apply the same physical gates to every case and retain all failures.
    failures=[]
    for r in out:
        for quantity,value,limit in [
                ('midpoint damage centroid (m)',r['mid_centroid_m']-r['expected_mid_m'],1e-3),
                ('endpoint damage centroid (m)',r['end_centroid_m']-r['expected_end_m'],1e-3),
                ('knot momentum (Pa m)',r['momentum_Pa_m'],.01),
                ('free rate (m/s)',r['max_V_error'],1e-5),
                ('returned stress (Pa)',r['max_returned_stress_error_Pa'],1.),
                ('published stress (Pa)',r['max_published_stress_error_Pa'],1.),
                ('work (J/m)',r['work_J_m']-r['ref_work_J_m'],1e-5)]:
            if not abs(value)<limit:
                failures.append(f"{r['case']} {quantity}: {value:.9g}, tolerance {limit:g}")
    if failures:
        raise SystemExit('Physical reference failures\n'+'\n'.join(failures))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('runs',type=Path);p.add_argument('results',type=Path)
    main(p.parse_args())
