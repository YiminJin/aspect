"""Irreversible, normalized shape history and virtual shear powers in SI."""
import sys
from pathlib import Path
import numpy as np
from numpy.polynomial.legendre import leggauss

from common import density, compliance, phase, G, eta, widths, save, check

U = .001
relaxation = G/eta
V = relaxation*U
resistance = 100.


def history(ell,order,changes,local,virtual):
    r,w = leggauss(order)
    x = np.r_[(r-1)/2,(1+r)/2]
    weights = ell*np.tile(w/2,2)
    H0 = density(x)/ell

    def state(u):
        d = phase(H0*(1+u*(1+x)),ell)
        H = compliance(d,ell)
        I = weights@H
        check(I,1+u,1.e-13,0.)
        return H,d,I,U*H/I

    def derivative(u,du):
        # Differentiate reconstructed shear, including its normalization.
        if u==.5:
            return (state(u+du)[3]-state(u-du)[3])/(2*du)
        h = du if u==0 else -du
        c = np.array([-25,48,-36,16,-3])
        return c@np.array([state(u+j*h)[3] for j in range(5)])/(12*h)

    for u in (0.,.5,1.):
        H,d,I,a = state(u)
        tc = G*a/H
        check(tc,G*U/I)
        traction = resistance+G*U/I
        target = 5*U/(16*(1+u)**2)
        for du in (.01,.001,.0001,.00001):
            added = derivative(u,du)
            signed,absolute = weights@added,weights@abs(added)
            changes.append(dict(ell=ell,order=order,u=u,du=du,signed=signed,absolute=absolute,
                                error=absolute-target))
        # Fourth-order at endpoints, Richardson extrapolation in the interior.
        added = derivative(u,.001)
        if u==.5:
            added = (4*derivative(u,.0005)-added)/3
        check(added,U*H0*x/(1+u)**2,1.e-11,1.e-9)
        check(weights@added,0.,1.e-14,0.)
        check(weights@abs(added),target,1.e-14,1.e-9)
        restricted = H*V/I
        q = added+relaxation*a
        check(weights@q,V,1.e-14,0.)
        check(weights@restricted,V,1.e-14,0.)
        # Compare both alternatives against the exact normalized-shape source.
        source_rate = U*H0*x/(1+u)**2
        check(added+relaxation*a-restricted,source_rate,1.e-11,1.e-9)
        check(q,restricted+source_rate,1.e-11,1.e-9)
        check(H*(traction-resistance)/G,a,1.e-14,1.e-12)
        mismatch = weights@abs(added+relaxation*a-restricted)
        assert mismatch>7.e-5
        source = -tc*added
        power = weights@(traction*added)
        check(power,0.)
        check(weights@source,0.)
        local.append(dict(ell=ell,order=order,u=u,I=I,storage=weights@(.5*tc*a),
                          traction=traction,velocity=weights@q,signed=weights@added,
                          missing_rate=mismatch,absolute_error=mismatch-target,extra_power=power,
                          source_power=weights@source,absolute_source_power=weights@abs(source)))
        for family,A in (("uniform",0.),("fixed",1600*ell),("concentrated",600.)):
            for sign in (-1,1):
                stress = sign*(400+A*x)
                mean = weights@(H*stress)/I
                # The uniform force makes the reaction orthogonal to chi.
                f = mean-G*U/I
                reaction = stress-f-tc
                extra = weights@(stress*added)
                expected = sign*U*A/(7*(1+u)**2)
                check(extra,expected,1.e-11,1.e-9)
                check(weights@(reaction*q),extra)
                check(weights@(reaction*restricted),0.)
                virtual.append(dict(ell=ell,order=order,u=u,family=family,sign=sign,
                                    extra=extra,error=extra-expected,f=f,
                                    reaction_local=weights@(reaction*q),
                                    reaction_restricted=weights@(reaction*restricted),
                                    source=weights@source))

    # Work at fixed material coordinates. Use a distinct time quadrature
    # and a numerical history derivative, not an inferred energy remainder.
    nodes,wt = leggauss(20)
    change = np.zeros_like(x)
    cumulative = np.zeros(5)
    Hprev,dprev,_,a0 = state(0.)
    for time,factor in zip((nodes+1)/2,wt/2):
        H,d,I,a = state(time)
        assert np.all(H>=Hprev) and np.all(d>=dprev)
        Hprev,dprev = H,d
        step = .0005
        def difference(j):
            return (state(time-2*step)[j]-8*state(time-step)[j]
                    +8*state(time+step)[j]-state(time+2*step)[j])/(12*step)
        da,dH = difference(3),difference(0)
        tc = G*a/H
        q = da+relaxation*a
        XH = .5*G*(a/H)**2*dH
        Xa = -tc*da
        spring_loss = relaxation*tc*a
        work = tc*q
        change += factor*(work-spring_loss-XH)
        check(work,tc*relaxation*a-Xa)
        cumulative += factor*np.array([weights@v for v in (work,spring_loss,XH,Xa,abs(Xa))])
    end,dend,_,a1 = state(1.)
    assert np.all(end>=Hprev) and np.all(dend>=dprev)
    delta = .5*G*(a1*a1/end-a0*a0/H0)
    check(change,delta)
    work,loss,XH,Xa,absolute = cumulative
    check([weights@delta,work-loss-XH,XH,Xa],[-.25,-.25,.25,0.])
    return dict(ell=ell,order=order,delta=weights@delta,work=work,loss=loss,
                XH=XH,Xa=Xa,abs_Xa=absolute,defect=work-loss-XH-weights@delta,
                max_local_error=max(abs(change-delta)))


def main(folder):
    differences,points,virtual = [],[],[]
    balances = [history(ell,order,differences,points,virtual) for ell in widths for order in (8,24)]
    for name,rows in (("differences",differences),("moving",points),("powers",virtual),("balances",balances)):
        save(folder,name,rows)


if __name__=="__main__":
    main(Path(sys.argv[1]))
