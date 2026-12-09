"""Exact translating plane shear and space-time work for different parcel laws.

The domain is [0,2] by [0,1] m. Use scalar engineering shear a with A=aP,
P:P=1/2. The time interval is deliberately short enough for a central
receiver's characteristic to stay strictly in the interior.
"""
import numpy as np
from numpy.polynomial.legendre import leggauss

G = 1e6
SHEAR = .01
SPEED = 6.
DT = .01
TIP = 1.5
LENGTH = 2.


def compliance(x, tail, uniform):
    return tail + (0. if uniform else (x-TIP)**2)


def rule(left, right, n):
    xi, w = leggauss(n)
    return (right+left)/2 + xi*(right-left)/2, w*(right-left)/2


def balance(tail, exponent, moving=False, uniform=False):
    # For spatially fixed C, a/C**exponent is passively transported.
    # Moving C instead transports both a and C with the same parcel.
    def state(x,t):
        xd = np.maximum(x-SPEED*t,0.)
        cd = compliance(xd,tail,uniform)
        cr = cd if moving else compliance(x,tail,uniform)
        a = SHEAR*cd*(cr/cd)**exponent
        return a, .5*G*a*a/cr, G*a/cr

    def integrate(t):
        scale = np.sqrt(tail)
        cuts = {0., SPEED*t, TIP, LENGTH}
        for multiple in (.25,1,4,16,64,256,1024):
            cuts.update(x for x in (TIP-multiple*scale,TIP+multiple*scale) if 0<x<LENGTH)
        energy = source = 0.
        bounds = sorted(cuts)
        for left,right in zip(bounds,bounds[1:]):
            x,w = rule(left,right,24)
            _,psi,_ = state(x,t)
            energy += np.sum(w*psi)
            if not moving and not uniform:
                dc = 2*SPEED*(x-TIP)
                source += (2*exponent-1)*np.sum(w*psi*dc/compliance(x,tail,False))
        return energy,source

    times,weights = rule(0,DT,8)
    flux = np.sum(weights*SPEED*(state(0.,times)[1]-state(LENGTH,times)[1]))
    work = sum(w*integrate(t)[1] for t,w in zip(times,weights))
    delta = integrate(DT)[0]-integrate(0.)[0]
    np.testing.assert_allclose(delta, flux+work, atol=3e-9,rtol=2e-9)
    return (*state(TIP,DT),delta,flux,work)


def main():
    for moving,exponent in [(False,0.),(False,.5),(False,1.),(True,0.)]:
        fixed = balance(.4,exponent,moving,uniform=True)
        np.testing.assert_allclose(fixed, (.004,20.,10000.,0.,0.,0.), atol=3e-12)
        for tail in (1e-2,1e-4,1e-6):
            a,psi,traction,delta,flux,work = balance(tail,exponent,moving)
            print(f'moving_C={moving} exponent={exponent:g} tail_C={tail:g} '
                  f'a={a:.10g} psi={psi:.10g} q={traction:.10g} '
                  f'delta_E={delta:.10g} flux={flux:.10g} source={work:.10g}')
            if not moving and exponent==1.:
                np.testing.assert_allclose([a,psi,traction],[SHEAR*tail,50*tail,10000])
            elif moving:
                cd = tail+(SPEED*DT)**2
                np.testing.assert_allclose([a,psi,traction],[SHEAR*cd,50*cd,10000])
    # At d=0 the admissible set is A=0. At d=1 the ASPECT convention
    # is zero traction and storage for every finite A. No division by zero.
    for d in (0.,1.):
        a = 0. if d==0 else .037
        numerator = 3*d*(1+d)
        psi = 0. if d==0 and a==0 else .5*G*a*a*(1-d)**2/numerator
        assert psi==0.


if __name__=='__main__':
    main()
