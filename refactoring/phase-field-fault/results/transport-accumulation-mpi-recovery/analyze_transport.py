"""Compare each continuous arrival with an independent pullback of the original discrete parent."""
import argparse
from pathlib import Path
import sys
import numpy as np
from numpy.polynomial.legendre import leggauss
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'trace-mpi-stress-and-knot-force'))
from observations import owned,points,weights,save
from knot import gauss_weights,MC
from check_finite_slip import frame,rigid_trial
from finite_slip import bubble_gradient,bubble,moments,CENTERS,SPACING,lobes
from run import B,G,H,M,START,KNOT,T

def discrete_pullback(case,x,y):
    """Extend the previous single-shift calculation, holding its discrete parent fixed."""
    z=owned(case,'incoming_dg',8,9)
    tau=.5*(z[:,:,1]-z[:,:,0])
    mobile=z[:,:,4]-z[:,:,3]
    phase=owned(case,'limited_phase',3,9)[:,:,0]
    remainder=owned(case,'subcell',3,36)[:,:,0]
    grid=owned(case,'flow',23,1)[:,:4]
    lookup=np.full((128,64),-1)
    i,j=np.rint(grid[:,:2]*64).astype(int).T
    lookup[i,j]=np.arange(len(grid))
    assert (lookup>=0).all()
    def evaluate(shift):
        xd=x-shift
        outside=xd<0
        donor=lookup[np.clip(np.floor(xd*64).astype(int),0,127),np.floor(y*64).astype(int)]
        u=np.clip((xd-grid[donor,0])*64,0,1)
        v=(y-grid[donor,1])*64
        def sample(field,basis):
            local=field[donor]
            return local[:,0]+np.einsum('ij,ij->i',basis,local-local[:,:1])
        basis=weights(u,v)
        p=sample(phase,weights(u,v,True))
        stress=sample(tau,basis)
        native=(gauss_weights(u)[:,:,None]*gauss_weights(v)[:,None,:]).reshape(len(x),36)
        C=MC*p*(1+p)/(1-p)**2
        a=(sample(mobile,basis)+sample(remainder,native))*C/(1+C)
        # The inlet is constant at every crossing clock j*h-x/6.
        p[outside],stress[outside],a[outside]=0,2500/B,0
        return np.column_stack((p,stress,a))
    return evaluate,lookup,grid

def analyze(work,old,dest):
    case=work/'fine1'
    source=old/'fine1'
    for ranks,expected_legs in [(1,11),(2,2)]:
        lines=(work/f'fine{ranks}'/'log').read_text().splitlines()
        transports=[line for line in lines if 'DG physical stress transport:' in line]
        assert len(transports)==expected_legs and all('20 SSPRK3 substeps' in line for line in transports)
    t=points(source,'0000').reshape(-1,10)
    x,y=t[:,:2].T
    original=np.column_stack((t[:,2],.5*(t[:,4]-t[:,3]),t[:,8]-t[:,7]))
    ref,lookup,grid=discrete_pullback(source,x,y)
    # Native rule has y in the inner loop. Verify every mapped point and area.
    z,w=leggauss(6)
    dx=1/64
    ux,uy=np.meshgrid(.5*(z+1),.5*(z+1),indexing='ij')
    for j,(coord,unit) in enumerate(((x,ux),(y,uy))):
        np.testing.assert_allclose(coord.reshape(-1,36),grid[:,j,None]+dx*unit.ravel(),rtol=0,atol=8e-16)
    area=np.tile(np.outer(w,w).ravel()*dx**2/4,len(grid))
    assert abs(area.sum()-2)<1e-14
    assert np.all(CENTERS-1.5*SPACING>0) and np.all(CENTERS+1.5*SPACING+[.30,0]<[2.,1.])
    exact_rates=moments(12)[1]
    source_physical=original[:,0]>0
    support_lo=grid[np.any(source_physical.reshape(-1,36),axis=1),:2].min(axis=0)
    support_hi=grid[np.any(source_physical.reshape(-1,36),axis=1),2:].max(axis=0)
    assert np.all(support_lo>0) and np.all(support_hi+[.30,0]<[2.,1.])
    print('original positive-damage donor cells:',support_lo,support_hi,'translated by 0.30 m',flush=True)
    boundary_cells=np.repeat(np.any((grid[:,:2]==[0,0])|(grid[:,2:]==[2,1]),axis=1),36)
    # Verify that the time-zero coefficients in the repeat reproduce those from
    # which the independent translated history is constructed.
    for name in ('fields-0000-r0.csv','points-0000-r0.csv'):
        assert (case/'output'/name).read_bytes()==(source/'output'/name).read_bytes()
    saved_trial=np.loadtxt(source/'output/trial-0.csv',delimiter=',',skiprows=1,usecols=(0,1,5,6,7),
                           converters={0:lambda s:int(s.split('_')[0])})
    trialkeys=saved_trial[:,0].astype(int)*36+saved_trial[:,1].astype(int)
    np.testing.assert_array_equal(np.sort(trialkeys),np.arange(len(x)))
    saved_arrival=saved_trial[np.argsort(trialkeys),2:]
    shape_rows=[];errors=[];rates=[];forces=[];edge=[]
    for leg in range(11):
        shift=.03*leg
        material_x=x-shift
        if leg==0: production=original
        else:
            raw=np.fromfile(case/'output'/f'leg-{leg}.bin').reshape(-1,5)
            keys=raw[:,0].astype(int)*36+raw[:,1].astype(int)
            idx=np.argsort(keys)
            np.testing.assert_array_equal(keys[idx],np.arange(len(x)))
            production=raw[idx,2:]
        if leg==1:
            np.testing.assert_allclose(production,saved_arrival,rtol=0,atol=5e-11)
            print('first whole-mesh arrival reproduction, max absolute errors',abs(production-saved_arrival).max(axis=0))
        edge.append(dict(leg=leg,travel_m=shift,max_boundary_cell_damage=np.max(abs(production[boundary_cells,0]))))
        reference=ref(shift)
        if leg==0:
            assert np.all(abs(reference-original).max(axis=0)<[1e-13,2e-10,1e-12])
        diff=production-reference
        on_support=np.sum(lobes(material_x,y),axis=0)>0
        for k,field in enumerate(('damage','resolved_stress_Pa','engineering_strain')):
            errors.append(dict(leg=leg,travel_m=shift,field=field,peak=np.max(abs(diff[:,k])),
                               rms=np.sqrt(np.average(diff[:,k]**2,weights=area)),
                               support_rms=np.sqrt(np.average(diff[on_support,k]**2,weights=area[on_support]))))
        _,_,N=frame(x,y,shift)
        at=START+KNOT[1]*T+[shift,0]
        ij=np.floor(at/dx).astype(int)
        cell=lookup[tuple(ij)]
        chosen=np.arange(cell*36,(cell+1)*36)
        base=ij*dx
        grad=area[chosen]*bubble_gradient(x[chosen],y[chosen],*base,dx,dx)
        cell_force={};speed={}
        for label,state in [('P',production),('D',reference)]:
            phi,tau,a=state.T
            for lobe,(cx,cy) in enumerate(CENTERS):
                window=(abs(material_x-cx)<=.25)&(abs(y-cy)<=.125)
                mass=phi[window]*area[window]
                mean=np.average(material_x[window],weights=mass)
                shape_rows.append(dict(leg=leg,travel_m=shift,lobe=lobe,series=label,peak=phi[window].max(),
                                       integral_m2=mass.sum(),material_centroid_m=mean,
                                       width_m=np.sqrt(np.average((material_x[window]-mean)**2,weights=mass))))
            rate=rigid_trial(phi,tau,a,area,N,True)
            speed[label]=np.linalg.solve(M,N.T@(area*rate))
            slip=G*B*H*(grad@rate[chosen])
            maxwell=-B*(grad@tau[chosen])
            cell_force[label]=np.array([slip,maxwell,slip+maxwell])
        for j in range(4):
            d=speed['P'][j]-speed['D'][j]
            rates.append(dict(leg=leg,travel_m=shift,node=j,P=speed['P'][j],D=speed['D'][j],P_minus_D=d,
                              continuum_m_s=exact_rates[j],budget_m_s=.02*abs(exact_rates[j]),
                              error_pct_of_continuum=100*d/abs(exact_rates[j])))
        analytic=bubble(shift,np.array([dx,dx]))
        for k,component in enumerate(('slip','Maxwell','sum')):
            p,d=cell_force['P'][k],cell_force['D'][k]
            target=(analytic,-analytic,0.)[k]
            forces.append(dict(leg=leg,travel_m=shift,cell=cell,knot_xi=(at[0]-base[0])/dx,knot_eta=(at[1]-base[1])/dx,
                               term=component,P=p,D=d,P_minus_D=p-d,continuum=target,P_minus_continuum=p-target,
                               budget_Pa_m=.02*abs(analytic)))
        if leg==1:
            np.testing.assert_allclose([cell_force['P'][0],cell_force['D'][0]],[-12.868003924799416,-12.6014778635899],
                                       rtol=0,atol=5e-9)
        print(leg,cell,cell_force['P'][0],cell_force['D'][0],flush=True)
    for filename,rows in [('profiles',shape_rows),('field-errors',errors),('nodal-rates',rates),('cell-forces',forces),('boundary-damage',edge)]:
        save(dest/(filename+'.csv'),rows)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('work','archive','dest'):p.add_argument(name,type=Path)
    args=p.parse_args()
    analyze(args.work,args.archive,args.dest)
