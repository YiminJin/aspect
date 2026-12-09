"""Separate DG/limiter, native strain transfer and projection errors on the translating tents."""
import argparse
import csv
from pathlib import Path
import sys
import numpy as np
from numpy.polynomial.legendre import leggauss,legvander

ROOT=Path(__file__).resolve().parents[4]
sys.path.insert(0,str(ROOT/'benchmarks/growing_fault/nodal_friction'))
from check import MC,records
from run import ETA,G,START,KNOT,fields,reference,shape,M


def read(folder,pattern):
    a=np.concatenate([records(f) for f in folder.glob(pattern)])
    return a[np.lexsort((np.round(a['y'],12),np.round(a['x'],12)))]


def leg(case,dt,cells,outgoing):
    folder=case/'output'
    src=read(folder,'points-0000-r*.csv')
    t=read(folder,'trial-*.csv')
    np.testing.assert_allclose(src['x'],t['x'],rtol=0,atol=1e-14)
    x,y=t['x'],t['y']
    side=cells//2
    q=6
    dx=2/cells
    h=dt/2
    B=1/(1+h*G/1.e8)
    _,v=reference(4.)
    def exact(shift):
        phi,r=fields(x-shift,y,4.)
        C=MC*phi*(1+phi)/(1-phi)**2
        f=shape((x-shift+y-sum(START))/np.sqrt(2))@(ETA*v)
        a=C*(2500.-f)/(G*B)-h*r
        tau=2500./B+G*h*r
        return phi,(5000.-tau if outgoing else tau),((2.*B-1.)*a+2.*B*h*r if outgoing else a)
    z,w=leggauss(q)
    P=legvander(z,2)
    project=P.T*w/2*np.array([1.,3.,5.])[:,None]
    def modes(data):
        grid=data.reshape(cells,q,side,q)
        return np.einsum('ap,ipjq,bq->iajb',project,grid,project)
    def sample(coef):
        return np.einsum('pa,iajb,qb->ipjq',P,coef,P).reshape(-1)
    # Modal derivative on [-1,1], positive x velocity. Continuous constants
    # give zero; the left jump is lifted by (1,-3,5)/dx. No participating
    # hat is close to either x boundary, so wraparound is immaterial here.
    def linear_step(data):
        coeff=modes(data)
        steps=int(np.ceil(6*h/dx/.1))
        def rhs(u):
            jump=np.roll(u.sum(axis=1),1,axis=0)-(u[:,0]-u[:,1]+u[:,2])
            out=jump[:,None,:,:]*np.array([1.,-3.,5.])[None,:,None,None]
            out[:,0]-=2*u[:,1]
            out[:,1]-=6*u[:,2]
            return 6/dx*out
        d=h/steps
        for _ in range(steps):
            first=coeff+d*rhs(coeff)
            second=.75*coeff+.25*(first+d*rhs(first))
            coeff=(coeff+2*(second+d*rhs(second)))/3
        return sample(coeff)
    shift=h*6 if outgoing else 0.
    oldphi,oldtau,olda=exact(shift)
    phi,tau,a=exact(shift+6*h)
    oldstress=.5*(src['tauyy']-src['tauxx'])
    oldshear=src['Ayy']-src['Axx']
    unlimited=linear_step(src['phi'])
    signed=linear_step(oldstress)
    native=t['parent_a']
    # Reconstruct the signed companion independently: project a/F, carry the
    # projection by DG, interpolate its unresolved remainder at the upstream
    # native Gauss positions. Constant exterior has zero shear.
    def fraction(damage):
        c=MC*damage*(1+damage)/(1-damage)**2
        return c/(1+c)
    F=fraction(src['phi'])
    mobile=np.divide(oldshear,F,out=np.zeros_like(F),where=F>0.)
    residual=(mobile-sample(modes(mobile))).reshape(cells,q,side,q)
    departure=x.reshape(cells,q,side,q)[:,:,0,0]-6*h
    origin=shift if case.name.startswith('aligned-outgoing') else 0.
    departure-=origin
    donor=np.floor(departure/dx).astype(int)
    unit=2*(departure/dx-donor)-1
    pulled=np.zeros_like(residual)
    for k in range(q):
        basis=np.ones_like(unit)
        for l in range(q):
            if l!=k: basis*=((unit-z[l])/(z[k]-z[l]))
        pulled+=((donor>=0)*basis)[:,:,None,None]*residual[np.maximum(donor,0),k]
    growing=fraction(t['phi'])
    before_limit=(linear_step(mobile)+pulled.ravel())*growing
    # b and K from exact midpoint histories already discriminated timing in
    # the pilot. Inventory the reference gate on each new duration as well.
    nodes=records(folder/'nodes-1.csv')
    work=records(folder/'balance-0001.csv')[0]
    maxerr=lambda e:float(np.max(np.abs(e)))
    peak=np.argmin((x-(.8125+shift+6*h))**2+(y-.375)**2)
    publication={}
    if not outgoing:
        returned=np.concatenate([records(f) for f in folder.glob('returned-1-*.csv')])
        key=lambda tab: np.argsort(tab,order=['cell','q'])
        raw=np.empty(len(src))
        raw[key(src)]=returned['returned_tau'][key(returned)]
        published=read(folder,'points-0001-r*.csv')
        projected=sample(modes(raw))
        dg_out=linear_step(projected)
        # The boundary on the coupled patch maintains the incoming reservoir.
        # Its small Maxwell relaxation jump enters only near x=0. The
        # independent patch oracle here measures the interior of the fault.
        active=(x>.6)&(x<1.5)&(y>.15)&(y<.85)
        actual=.5*(published['tauyy']-published['tauxx'])
        publication=dict(max_projection_Pa=maxerr((projected-raw)[active]),
                         peak_projection_Pa=projected[peak]-raw[peak],
                         max_second_DG_publication_defect_Pa=maxerr((dg_out-actual)[active]))
    return dict(case=case.name,dt=dt,cells=cells,leg='outgoing only' if outgoing else 'incoming',
                src_phi=maxerr(src['phi']-oldphi),src_tau_Pa=maxerr(oldstress-oldtau),src_a=maxerr(oldshear-olda),
                incoming_phi=maxerr(t['phi']-phi),unlimited_phi=maxerr(unlimited-phi),limiter_phi=maxerr(t['phi']-unlimited),
                incoming_tau_Pa=maxerr(t['parent_tau']-tau),signed_DG_replication_Pa=maxerr(signed-t['parent_tau']),
                incoming_a=maxerr(native-a),conjugate_limiter_a=maxerr(native-before_limit),
                native_remainder_a=maxerr(pulled.ravel()*growing),
                peak_x=x[peak],peak_y=y[peak],peak_exact_phi=phi[peak],peak_phi=t['phi'][peak],
                peak_unlimited_phi=unlimited[peak],peak_exact_tau=tau[peak],peak_tau=t['parent_tau'][peak],
                peak_exact_a=a[peak],peak_a=native[peak],peak_native_remainder_a=pulled.ravel()[peak]*growing[peak],
                max_V_error=(None if outgoing else maxerr(nodes['V']-v)),
                work_J_m=(None if outgoing else work['Df']),ref_work_J_m=(None if outgoing else dt*ETA*(v@M@v)),**publication)


def main(work,dest):
    data=[]
    for case,dt,cells,outgoing in [('replay/moving-1',.01,32,False),('replay/moving-fine',.01,64,False),
                                  ('outgoing32',.01,32,True),('outgoing64',.01,64,True),
                                  ('short32',.005,32,False),('short64',.005,64,False),('outgoing-short',.005,32,True),('aligned-outgoing32',.01,32,True),('aligned-outgoing64',.01,64,True)]:
        data.append(leg(work/case,dt,cells,outgoing))
    with dest.open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(data[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(data)
    for row in data:
        print(row['case'],row['incoming_phi'],row['incoming_tau_Pa'],row['incoming_a'],row['signed_DG_replication_Pa'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    p.add_argument('csv',type=Path)
    args=p.parse_args()
    main(args.work,args.csv)
