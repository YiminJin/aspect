"""Fixed labels, small cuts and changes in support. SI units."""
from pathlib import Path
import sys

import numpy as np
from scipy.integrate import quad

from columns import Columns, resistance, age_trial, star
from reference import check, local, speed, save, exact


def original(root):
    rows = []
    for order in (8,32,96):
        mesh = Columns.build(np.arange(3.),order,height=1.)
        for field in ("ramp","step","reverse","constant"):
            rate = speed*(mesh.x>1.)
            if field=="ramp":
                rate = speed*np.maximum(mesh.x-1.,0.)
            if field=="constant":
                rate = np.full_like(mesh.x,speed)
            if field=="reverse":
                rate *= -1.
            v,f,work = mesh.evaluate(mesh.field(rate))
            check(v,rate,0.,1.e-14)
            check(f,resistance(rate,b=.0100)[0])
            physical = speed*resistance(speed)[0]*(2 if field=="constant" else 1)
            if field=="ramp":
                physical = exact(0.,speed)[1]
            drive,onset,raw = mesh.phase(f,.625,.875)
            if field!="constant":
                check(drive,local)
            if order==96:
                check(work,physical)
            rows.append(dict(order=order,field=field,drive=drive,onset=onset,raw=raw,
                             work=work,physical=physical,error=work-physical))
    save(root,"original",rows)


def prescribed(name,x):
    if name=="smooth":
        return speed*(.3+x+.4*x*x)
    if name=="cross":
        return speed*(x-.5)
    if name=="patches":
        # Separated stationary patches, positive and negative sliding.
        return speed*np.select([x<.15,(x>.28)&(x<.47),x>.72],[1.,-1.,.5])
    if name=="arrest":
        return np.zeros_like(x)
    if name=="ramp":
        return speed*np.maximum(0.,x-.7389)
    if name=="tiny":
        return np.where(x>.5,1.e-60,0.)
    raise ValueError(name)


def exact_work(name):
    # Affine age in seconds. Split the reference integration at every transition.
    def density(x):
        v = prescribed(name,x)
        return v*resistance(v,1+x)[0]
    return quad(density,0.,1.,points=[.15,.28,.47,.5,.72,.7389],
                epsabs=1.e-12,epsrel=2.e-13,limit=250)


def history(root):
    # Fixed identities, independent of all maps. These contacts already exist.
    labels = np.linspace(0.,1.,129)
    parent = 1.+labels
    parent.setflags(write=False)
    original = parent.tobytes()
    rows,ties = [],[]
    for name in ("smooth","cross","patches","arrest","ramp","tiny"):
        ref,uncertainty = exact_work(name)
        exact = prescribed(name,labels)
        true_age = age_trial(parent,exact)
        for split in (False,True):
            for n in (1,2,4,8,16,32,64):
                knots = np.linspace(0.,1.,n+1)
                if split:
                    edges = {"ramp":[.7389],"patches":[.15,.28,.47,.72],"tiny":[.5]}
                    knots = np.unique(np.r_[knots,edges.get(name,[.371])])
                mesh = Columns.build(knots,8)
                age = np.interp(mesh.x,labels,parent)
                physical = prescribed(name,mesh.x)
                q = mesh.field(physical)
                if name=="arrest":
                    q[:,:4] = speed/.8
                    q[:,4:] = -speed/.8
                v,f,work = mesh.evaluate(q,age)
                check(v,physical,0.,2.e-14)
                check(f,resistance(physical,1.+mesh.x)[0],0.,2.e-14)
                rate = mesh.at(labels,v)
                if name=="tiny" and split:
                    legacy = v[np.searchsorted(np.cumsum(mesh.length),.5)]
                    ties.append(dict(n=n,legacy=legacy,anchored=rate[64],exact=exact[64]))
                    assert np.array_equal(rate==0.,exact==0.)
                trial = age_trial(parent,rate)
                assert original==parent.tobytes()
                if name=="arrest":
                    check(trial,parent+.25)
                    assert max(abs(f))==0.
                force = resistance(rate,parent)[0]
                ghost = (exact==0.) & (rate!=0.)
                # A virgin label gets no trial history. The mask comes from a
                # separate accepted contact ledger, never from the sampled V.
                if name=="arrest":
                    formed = labels>=.2
                    ledger = {i:parent[i] for i in np.flatnonzero(formed)}
                    staged = {i:float(age_trial(age,rate[i])) for i,age in ledger.items()}
                    assert len(ledger)==103 and ledger.keys()==staged.keys()
                    check(list(staged.values()),parent[formed]+.25)
                    check(list(ledger.values()),parent[formed])
                rows.append(dict(field=name,split=int(split),n=n,stations=len(rate),
                       power=work,exact=ref,error=work-ref,uncertainty=uncertainty,
                       min_f=min(f),max_f=max(f),rate_error=max(abs(rate-exact)),
                       traction_error=max(abs(force-resistance(exact,parent)[0])),
                       wrong_sign=sum(rate*exact<0.),false_motion=sum(ghost),
                       ghost_travel=.25*max(abs(rate[ghost]),default=0.),
                       travel=.25*max(abs(rate)),age_error=max(abs(trial-true_age)),
                       age_change=max(abs(trial-parent)),center_rate=rate[64],
                       center_trial=trial[64],stored_change=max(abs(parent-(1.+labels)))))
    save(root,"ties",ties)
    save(root,"history",rows)


def conditioning(root):
    rows = []
    for fraction in (.5,.1,.001,1.e-6,1.e-10,1.e-13):
        # The two orthogonal column blocks have one singular value per
        # abscissa in the physical (area,length) metrics.
        for sign in (-1,1):
            mesh = Columns.build(np.array([0.,fraction,1.]),8)
            V = speed*np.where(mesh.x<fraction,0.,sign)
            q = np.broadcast_to(V[:,None]/.8,(len(V),8))
            rates,f,power = mesh.evaluate(q)
            check(rates,V,0.,1.e-14)
            check(f,resistance(V)[0])
            check(power,(1-fraction)*speed*resistance(speed)[0])
            area = np.outer(mesh.length,mesh.width)
            T = np.kron(np.eye(len(V)),mesh.width)
            scaled = np.sqrt(mesh.length[:,None])*T/np.sqrt(area.ravel())
            values = np.linalg.svd(scaled,compute_uv=False)
            check(values,np.sqrt(.8))
            adjoint = T.T@(mesh.length*f)/area.ravel()
            check(adjoint.reshape(area.shape),mesh.adjoint(f))
            rng = np.random.default_rng(347)
            dq = speed*rng.normal(size=area.shape)
            virtual = mesh.length@(mesh.integrate(dq)*f)
            check(virtual,np.sum(area*dq*mesh.adjoint(f)))
            wrong = np.sum(area*dq*mesh.adjoint(.8*f))
            assert abs(wrong-virtual)>1.e-5
            rows.append(dict(cut=fraction,sign=sign,condition=values[0]/values[-1],
                             weights=max(mesh.length)/min(mesh.length),
                             error=max(abs(rates-V)),work=power,virtual=virtual,
                             wrong_thickness=wrong,maximum=max(abs(f))))
    save(root,"conditioning",rows)


def events(root):
    # Tangents through an actual support switch. A support end crosses the
    # centre sample of a three-point panel. At a fixed sample the hard mask
    # jumps. Report each one-sided branch and the jump separately.
    mesh = Columns.build(np.array([0.,1.]),3)
    V = speed*np.array([.6,.9,-.2])
    delta = speed*np.array([.1,-.3,.7])
    rows = []
    for side in (-1,1):
        support = mesh.x<.5 if side<0 else mesh.x<=.5
        v0 = V*support
        f,slope = resistance(v0)
        exact = slope*delta*support
        for h in (.01,.002,.001):
            def branch(j):
                u = side*j*h
                use = (mesh.x<=.5+u) if j else support
                q = mesh.field((V+u*delta)*use)
                return mesh.evaluate(q)[1]
            derivative = sum(k*(branch(j)-f) for j,k in enumerate((0,48,-36,16,-3)))/(12*side*h)
            error = max(abs(derivative-exact))
            if h==.002:
                check(derivative,exact)
            rows.append(dict(event="geometric",side=side,h=h,force=f[1],action=exact[1],
                             error=error,relative=error/max(abs(exact))))
        # Ramp front at the site. Support is unchanged and the two one-sided
        # derivatives of max(0, x-z) differ. Use V* as the perturbation unit.
        for h in (.01,.002,.001):
            def ramp(j):
                v = max(0.,-side*j*h)*star
                return mesh.evaluate(mesh.field(np.array([0.,v,speed])))[1][1]
            derivative = sum(k*ramp(j) for j,k in enumerate((0,48,-36,16,-3)))/(12*side*h)
            expected = -star*resistance(0.)[1] if side<0 else 0.
            if h==.002:
                check(derivative,expected)
            rows.append(dict(event="ramp",side=side,h=h,force=0.,action=expected,
                             error=abs(derivative-expected),relative=abs(derivative-expected)/959000.))
    save(root,"events",rows)


if __name__=="__main__":
    root = Path(sys.argv[1])
    original(root)
    history(root)
    conditioning(root)
    events(root)
