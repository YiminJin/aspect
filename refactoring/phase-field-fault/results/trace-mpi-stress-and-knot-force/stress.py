"""Paired common-input outgoing replay, and the individual stages at the four tracked receivers."""
from pathlib import Path
import argparse
import numpy as np
from observations import NC,owned,fields,points,weights,physical_stress,save

def analyze(work,archive,dest):
    stages=[]
    for rank in (1,2):
        case=work/f'fine{rank}'
        rec=owned(case,'recovery',18,36)
        kin=owned(case,'kinematics',8,36)
        flow=owned(case,'flow',23,1)
        x,y=rec[:,:,0],rec[:,:,1]
        sq=weights((x-flow[:,None,0])*64,(y-flow[:,None,1])*64)
        def samples(coeff):
            return physical_stress(coeff[:,None,0,:3]+np.einsum('iqj,ijc->iqc',sq,coeff[:,:,:3]-coeff[:,0:1,:3]))
        coeff={k:owned(case,k,8,9) for k in ['recovered_dg','common_input','original_output','common_output']}
        ep=points(case,'0001')
        archived=points(archive/f'moving-128-r{rank}','0001')
        np.testing.assert_array_equal(ep,archived)
        np.testing.assert_array_equal(ep[:,:,:2],rec[:,:,:2])
        stored=fields(case,'0001')
        np.testing.assert_array_equal(stored[:,4:7].transpose(0,2,1),coeff['original_output'][:,:,:3])
        np.testing.assert_allclose(samples(coeff['original_output']),ep[:,:,3:7],atol=1e-10,rtol=0)
        # Check the assembled operator's actual velocity coefficients against the accepted parent.
        np.testing.assert_array_equal(fields(case,'0000')[:,:2].reshape(NC,18),flow[:,4:])
        np.testing.assert_array_equal(flow[:,4:13],6.)
        np.testing.assert_array_equal(flow[:,13:],0.)
        # The independent upper/deviator components recover the actual tensor increment.
        g=kin[:,:,2:]
        div=(g[:,:,0]+g[:,:,3])/3.
        dev=np.stack((g[:,:,0]-div,g[:,:,3]-div,-div,.5*(g[:,:,1]+g[:,:,2])),axis=-1)
        err=np.max(np.abs(dev*.005-rec[:,:,8:12]),axis=(0,1))
        print('recovery strain vs h dev sym gradient',rank,err)
        stages.append((rec,kin,flow,coeff,ep,samples(coeff['recovered_dg']),samples(coeff['common_output']),stored))
    a,b=stages
    np.testing.assert_array_equal(a[2],b[2])
    np.testing.assert_array_equal(a[3]['recovered_dg'],a[3]['common_input'])
    np.testing.assert_array_equal(a[3]['common_input'],b[3]['common_input'])
    np.testing.assert_array_equal(a[3]['original_output'],a[3]['common_output'])
    # Include all accepted inlet evaluations. Compare multisets because face visitation order differs.
    def inlet(case):
        d=np.concatenate([np.fromfile(p).reshape(-1,10) for p in (case/'output').glob('inlet-*.bin')])
        return d[np.lexsort(d.T[::-1])]
    inlet1=inlet(work/'fine1')
    np.testing.assert_array_equal(inlet1,inlet(work/'fine2'))
    print('inlet evaluations including replay',len(inlet1),'distinct clocks',len(np.unique(inlet1[:,3])),
          'range',inlet1[:,3].min(),inlet1[:,3].max(),'distinct values',np.unique(inlet1[:,4:],axis=0))
    print('common outgoing max absolute component differences',np.max(abs(a[3]['common_output']-b[3]['common_output']),axis=(0,1)))
    sections=[('incoming stress',a[0][:,:,4:8],b[0][:,:,4:8]),
              ('native recovery',a[0][:,:,12:],b[0][:,:,12:]),
              ('projected DG at q',a[5],b[5]),('published native',a[4][:,:,3:7],b[4][:,:,3:7]),
              ('common outgoing at q',a[6],b[6])]
    rows=[]; comp=('xx','yy','zz','xy')
    for c,q in ((4,23),(4,12),(1,24),(1,30),(0,23),(0,12),(1,23),(1,12)):
        for stage,one,two in sections:
            for k,key in enumerate(comp):
                left,right=one[c,q,k],two[c,q,k]
                rows.append(dict(cell=c,q=q,x=a[0][c,q,0],y=a[0][c,q,1],component=key,stage=stage,
                                 one=left,two=right,two_minus_one=right-left,
                                 outside=int(abs(right-left)>1e-8+3e-11*abs(right))))
    save(dest/'receivers.csv',rows)
    coeffrows=[]
    for cell in (0,1,4):
        for tag in ('recovered_dg','original_output','common_input','common_output'):
            for j in range(9):
                u,v=[physical_stress(t[3][tag][cell,j]) for t in stages]
                for k,key in enumerate(comp):
                    coeffrows.append(dict(cell=cell,basis=j,stage=tag,component=key,one=u[k],two=v[k],two_minus_one=v[k]-u[k]))
    save(dest/'coefficients.csv',coeffrows)
    B=1/(1+.005*1e6/1e8)
    target=b[0][:,:,12:]-a[0][:,:,12:]
    parent=(2*B-1)*(b[0][:,:,4:8]-a[0][:,:,4:8])
    motion=4*B*1e6*(b[0][:,:,8:12]-a[0][:,:,8:12])
    krows=[]
    for c,q in [(4,23),(4,12),(1,24),(1,30),(0,23),(0,12),(1,23),(1,12)]:
        for k,key in enumerate(('ux','uy','du_dx','du_dy','dv_dx','dv_dy')):
            v1,v2=(t[1][c,q,k] for t in stages)
            krows.append(dict(cell=c,q=q,quantity=key,one=v1,two=v2,two_minus_one=v2-v1))
        for k,key in enumerate(comp):
            krows.append(dict(cell=c,q=q,quantity='h dev sym grad '+key,one=a[0][c,q,8+k],two=b[0][c,q,8+k],two_minus_one=motion[c,q,k]/(4*B*1e6)))
    save(dest/'kinematics.csv',krows)
    for k in (2,3):
        print(comp[k], 'whole mesh max absolute recovery difference, incoming contribution, velocity contribution, unexplained Pa',
              *(np.max(np.abs(t[:,:,k])) for t in (target,parent,motion,target-parent-motion)))
    # Recover gradients independently from the stored converged Q2 velocity DoFs.
    # deal.II FE_Q orders its vertices, edge midpoints and interior support last.
    lex=np.array([0,2,6,8,3,5,1,7,4])
    def derivative(z): return np.stack((4*z-3,4-8*z,4*z-1),axis=-1)
    from observations import quadratic
    X=(a[0][:,:,0]-a[2][:,None,0])*64
    Y=(a[0][:,:,1]-a[2][:,None,1])*64
    def outer(left,right):
        return (left[:,:,:,None]*right[:,:,None,:]).reshape(NC,36,9)[:,:,lex]
    dx=64*outer(quadratic(Y),derivative(X))
    dy=64*outer(derivative(Y),quadratic(X))
    def grad(vel):
        return np.stack([np.einsum('iqj,ij->iq',g,vel[:,c,:]-vel[:,c,:1])
                         for c,g in ((0,dx),(0,dy),(1,dx),(1,dy))],axis=-1)
    v1,v2=[z[7][:,:2,:] for z in stages]
    for z,v in zip(stages,(v1,v2)):
        np.testing.assert_allclose(grad(v),z[1][:,:,2:],atol=2e-12,rtol=1e-11)
    dg=grad(v2-v1)
    equiv=np.stack((-(dg[:,:,0]+dg[:,:,3])/3,.5*(dg[:,:,1]+dg[:,:,2])),axis=-1)*(.005*4e6*B)
    print('peak converged velocity DoF partition differences m/s',np.max(abs(v2-v1),axis=(0,2)))
    print('round-trip endpoint velocity predicts native zz/xy difference to Pa',
          np.max(abs(target[:,:,[2,3]]-equiv),axis=(0,1)))
    donors=[]; velocity=[]
    for cell in (0,1,4):
        for j in range(9):
            for c in range(2):
                velocity.append(dict(cell=cell,basis=j,component=c,one=v1[cell,c,j],two=v2[cell,c,j],
                                     two_minus_one=v2[cell,c,j]-v1[cell,c,j]))
    save(dest/'velocity-dofs.csv',velocity)
    for cell,q,k in ((4,23,3),(4,12,2),(1,24,3),(1,30,2)):
        xd=a[0][cell,q,0]-.03
        yd=a[0][cell,q,1]
        inside=(a[2][:,0]<=xd)&(a[2][:,2]>xd)&(a[2][:,1]<=yd)&(a[2][:,3]>yd)
        loc=np.flatnonzero(inside)
        dcell=int(loc[0]) if len(loc) else -1
        assert len(loc)==int(xd>=0)
        departure=[]
        for z in stages:
            if dcell<0: departure.append(0.)
            else:
                xx,yy=(xd-z[2][dcell,0])*64,(yd-z[2][dcell,1])*64
                basis=weights(np.asarray(xx),np.asarray(yy))
                val=z[3]['recovered_dg'][dcell,:,:3]
                departure.append(physical_stress(val[0]+basis@(val-val[0]))[k])
        donors.append(dict(cell=cell,q=q,component=comp[k],donor=dcell,x_dep=xd,y_dep=yd,
                           donor_DG_delta_Pa=departure[1]-departure[0],receiver_native_delta_Pa=target[cell,q,k],
                           independently_from_velocity_Pa=equiv[cell,q,k-2],
                           published_delta_Pa=b[4][cell,q,3+k]-a[4][cell,q,3+k]))
    save(dest/'upstream.csv',donors)
    for stage,u,v in sections:
        print(stage,'all-point maxima',np.max(abs(v-u),axis=(0,1)),
              'violations',np.sum(abs(v-u)>1e-8+3e-11*np.abs(v),axis=(0,1)))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('work','archive','dest'): p.add_argument(arg,type=Path)
    args=p.parse_args()
    analyze(args.work,args.archive,args.dest)
