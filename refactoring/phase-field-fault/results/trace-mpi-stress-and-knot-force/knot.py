"""Exactly translate the input DG polynomials and the stored native strain remainder."""
import argparse
from pathlib import Path
import sys
import numpy as np
from numpy.polynomial.legendre import leggauss
from observations import owned,points,fields,weights,save
sys.path.insert(0,str(Path(__file__).resolve().parents[4]/'benchmarks/growing_fault/nodal_friction'))
from check_finite_slip import frame, reference, rigid_trial, knot_test, mesh_dimensions, records, shards, MC
from finite_slip import moments,bubble
from signed_reference import integrate
from run import B,G,H,M

def gauss_weights(z):
    nodes=.5*(1+leggauss(6)[0])
    return np.stack([np.prod([(z-x)/(nodes[j]-x) for k,x in enumerate(nodes) if j!=k],axis=0)
                     for j in range(6)],axis=-1)

def measure(case,arch,dest):
    t=shards(arch/'output','trial-*.csv',['cell','q'])
    dims=mesh_dimensions(arch)
    x,y,area=t['x'],t['y'],t['area']
    ids=np.array([int(s.split('_')[0]) for s in t['cell']])
    q=t['q']
    source=owned(case,'incoming_dg',8,9)
    limited=owned(case,'limited_phase',3,9)[:,:,0]
    raw=owned(case,'parent_phase',3,9)[:,:,0]
    initial=fields(arch,'0000')
    np.testing.assert_array_equal(initial[:,4:7].transpose(0,2,1),source[:,:,:3])
    np.testing.assert_array_equal(initial[:,7],raw)
    diff_limit=np.max(abs(limited-raw))
    rem=owned(case,'subcell',3,36)[:,:,0]
    grid=owned(case,'flow',23,1)[:,:4]
    lookup=np.full((128,64),-1)
    lookup[np.rint(grid[:,0]/dims[0]).astype(int),np.rint(grid[:,1]/dims[1]).astype(int)]=np.arange(len(grid))
    assert (lookup>=0).all()
    def translate(dx):
        xd=x-dx
        outside=(xd<0)|(xd>2)
        i=np.clip(np.floor(xd/dims[0]).astype(int),0,127)
        j=np.minimum(np.floor(y/dims[1]).astype(int),63)
        donor=lookup[i,j]
        zx=np.clip((xd-grid[donor,0])/dims[0],0,1)
        zy=(y-grid[donor,1])/dims[1]
        assert np.min(np.minimum(zx[~outside],1-zx[~outside]))>1e-8
        def sample(degrees,basis):
            local=degrees[donor]
            return local[:,0]+np.einsum('ij,ij->i',basis,local-local[:,:1])
        shape=weights(zx,zy)
        phi=sample(limited,weights(zx,zy,True))
        parent=sample(.5*(source[:,:,1]-source[:,:,0]),shape)
        mobile=sample(source[:,:,4]-source[:,:,3],shape)
        # Native rule orders x in the outer loop and y in the inner loop.
        native_shape=(gauss_weights(zx)[:,:,None]*gauss_weights(zy)[:,None,:]).reshape(len(x),36)
        residual=sample(rem,native_shape)
        C=MC*phi*(1+phi)/(1-phi)**2
        a=(mobile+residual)*C/(1+C)
        phi[outside],parent[outside],a[outside]=0,2500/B,0
        return phi,parent,a
    age_table=records(arch/'output/ages-1.csv')
    from signed_reference import SEED
    j=age_table['element']
    np.testing.assert_allclose(age_table['parent'],(1-age_table['xi'])*SEED[j]+age_table['xi']*SEED[j+1],atol=2e-15,rtol=0)
    np.testing.assert_array_equal(age_table['pressure'],3000.)
    p0=points(arch,'0000')[ids,q]
    np.testing.assert_array_equal(p0[:,:2],np.stack((x,y),axis=1))
    zero=translate(0)
    zerr=[np.max(abs(a-b)) for a,b in zip(zero,(p0[:,2],.5*(p0[:,4]-p0[:,3]),p0[:,8]-p0[:,7]))]
    print(case.name,'max zero-shift errors phi, tau, a; limiter max change',zerr,diff_limit)
    assert zerr[0]<1e-13 and zerr[1]<2e-10 and zerr[2]<1e-12
    _,_,N=frame(x,y,.03)
    f,_=integrate(moments(12)[1])
    phi,_,tau,strain=reference(x,y,.03,f)
    states={'P':(t['phi'],t['parent_tau'],t['parent_a']),'D':translate(.03),'A':(phi,tau,strain)}
    rms=lambda v:np.sqrt(np.average(v**2,weights=area))
    wrong=translate(-.03)
    print('right and wrong shift, RMS phi and stress relative to P',
          [(rms(r[0]-t['phi']),rms(r[1]-t['parent_tau'])) for r in (states['D'],wrong)])
    assert rms(wrong[0]-t['phi'])>10*rms(states['D'][0]-t['phi'])
    k=records(arch/'output/knot-momentum.csv')[0]
    ix,grad=knot_test(k,t,.03,dims)
    target=bubble(.03,dims)
    force={};node=[];local={}
    for name,(phi,tau,a) in states.items():
        rate=rigid_trial(phi,tau,a,area,N,True)
        if name=='P':
            np.testing.assert_allclose(rate,t['rate'],atol=1e-10,rtol=1e-9)
        speed=np.linalg.solve(M,N.T@(area*rate))
        resistance,_=integrate(speed,8,4)
        for j in range(4):
            node.append(dict(state=name,node=j,speed_m_s=speed[j],resistance_Pa=resistance[j]))
        slip=G*B*H*grad*rate[ix]; mx=-B*grad*tau[ix]
        local[name]=np.stack((slip,mx),axis=1)
        force[name]=np.array([slip.sum(),mx.sum(),slip.sum()+mx.sum()])
    # Check whether additionally applying the production extrema bound to the
    # exact translation would matter for this choice of reference state.
    def compliance(p): return MC*p*(1+p)/(1-p)**2
    src_phi=p0[:,2]
    valid=src_phi>0
    ratio=(p0[valid,8]-p0[valid,7])/compliance(src_phi[valid])
    pd,td,ad=states['D']
    cd=compliance(pd)
    bounded=np.clip(ad,ratio.min()*cd,ratio.max()*cd)
    bounded_rate=rigid_trial(pd,td,bounded,area,N,True)
    print('D with secondary receiving conjugate bound: max strain change, slip-force change',
          abs(bounded-ad).max(), G*B*H*(grad@bounded_rate[ix])-force['D'][0])
    np.testing.assert_allclose([force['P'][0],force['A'][0]],[-12.868003924799,-12.599682385975],atol=1e-9,rtol=0)
    target=np.array([target,-target,0.])
    rows=[]
    for k,key in enumerate(['slip','Maxwell','sum']):
        P,D,A=(force[i][k] for i in 'PDA')
        parts=np.array([P-D,D-A,A-target[k]])
        np.testing.assert_allclose(parts.sum(),P-target[k],atol=2e-14,rtol=0)
        rows.append(dict(term=key,P=P,D=D,A=A,target=target[k],P_minus_D=parts[0],
                         D_minus_A=parts[1],A_minus_target=parts[2],total_error=P-target[k]))
    hotspots=[]
    for j in np.flatnonzero(ix):
        row=dict(q=q[j],x_m=x[j],y_m=y[j],departure_x_m=x[j]-.03)
        for key,data in states.items():
            for col,v in zip(('phi','tau_Pa','a'),data): row[key+'_'+col]=v[j]
            for c,i in [('slip',0),('Maxwell',1)]: row[key+'_'+c]=local[key][q[j],i]
        hotspots.append(row)
    for name,rs in [('forces',rows),('nodes',node),('knot-points',hotspots)]:
        save(dest/(case.name+'-'+name+'.csv'),rs)
    print('forces',rows)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('work','archive','dest'):p.add_argument(arg,type=Path)
    a=p.parse_args()
    coarse=[]
    for n in (1,2):
        arch=a.archive/f'moving-64-r{n}'
        t=shards(arch/'output','trial-*.csv',['cell','q'])
        k=records(arch/'output/knot-momentum.csv')[0]
        ix,grad=knot_test(k,t,.03,mesh_dimensions(arch))
        _,_,N=frame(t['x'],t['y'],.03)
        f,_=integrate(moments(12)[1])
        phi,_,tau,strain=reference(t['x'],t['y'],.03,f)
        for name,triplet in [('P',(t['phi'],t['parent_tau'],t['parent_a'])),('A',(phi,tau,strain))]:
            rate=rigid_trial(*triplet,t['area'],N,True)
            coarse.append(dict(ranks=n,state=name,slip=G*B*H*(grad@rate[ix]),Maxwell=-B*(grad@triplet[1][ix]),
                               target=bubble(.03,mesh_dimensions(arch))))
        measure(a.work/f'fine{n}',a.archive/f'moving-128-r{n}',a.dest)
    save(a.dest/"coarse-check.csv",coarse)
