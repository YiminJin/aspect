"""Independent arclength integration of the signed C1 law (SI units)."""
import numpy as np
from numpy.polynomial.legendre import leggauss

from finite_slip import moments
from run import H, KNOT, M, shape

SEED = np.array([.08, .12, .20, .10])
P, A, B_RSF, V0, DC, DAMP = 3000., .10, .05, .02, .002, 3000.


def age(speed, parent, duration):
    x = np.abs(speed)*duration/DC
    return parent*np.exp(-x) + duration*np.divide(-np.expm1(-x), x, out=np.ones_like(x), where=x!=0)


def law(speed, theta):
    k = np.exp((.30+B_RSF*np.log(theta*V0/DC))/A)/(2*V0)
    return P*A*np.arcsinh(k*speed)+DAMP*speed


def stations(v, order, panels=None):
    xi, weights = leggauss(order)
    for i, (left,right) in enumerate(zip(KNOT[:-1],KNOT[1:])):
        cuts = list(np.linspace(left,right,panels+1)) if panels else [left,right]
        if not panels and v[i]*v[i+1] < 0:
            cuts.insert(1, left-(right-left)*v[i]/(v[i+1]-v[i]))
        for lo,hi in zip(cuts,cuts[1:]):
            yield .5*((1-xi)*lo+(1+xi)*hi), .5*(hi-lo)*weights


def integrate(v, order=56, panels=None, incoming=False):
    force = np.zeros(4)
    work = np.zeros(4)  # total, damping, positive, negative
    for s,w in stations(v,order,panels):
        n = shape(s)
        velocity = n@v
        parent = n@SEED
        resistance = law(velocity, parent if incoming else age(velocity,parent,H))
        force += n.T@(w*resistance)
        power = velocity*resistance
        work += 2*H*np.array([w@power, DAMP*(w@velocity**2), w@(power*(velocity>0)), w@(power*(velocity<0))])
    return np.linalg.solve(M,force),work


def verify():
    _, v = moments(12)
    f, work = integrate(v)
    low, low_work = integrate(v,40)
    assert np.max(abs(f-low)) < 1.e-5 and np.max(abs(work-low_work)) < 1.e-9
    np.testing.assert_allclose(f,[-1235.938365,2300.519793,-1103.916315,-1094.431693],rtol=0,atol=1e-5)
    np.testing.assert_allclose(work,[.361798778,.040221178,.231652390,.130146388],rtol=0,atol=1e-9)
    mirrored, reverse = integrate(-v)
    np.testing.assert_allclose(mirrored,-f,atol=1e-11,rtol=0)
    np.testing.assert_allclose(reverse,work[[0,1,3,2]],atol=1e-13,rtol=0)
    fq, wq = integrate(v,8,4)
    assert max(abs(fq-f)) < .25 and abs(wq[0]-work[0]) < 1.e-5
    collocated = 2*H*(law(v,age(v,SEED,H))@M@v)
    incoming = max(abs(integrate(v,incoming=True)[0]-f))
    np.testing.assert_allclose(collocated,.282732033,rtol=0,atol=1e-9)
    assert 24.50 < incoming < 24.52
    print('rates m/s',v,'projected traction Pa',f)
    print('work J/m (total, damping, positive, negative)',work)
    print('fixed rule errors Pa, J/m',max(abs(fq-f)),wq[0]-work[0])
    print('collocated work J/m, incoming-age traction error Pa',collocated,incoming)


if __name__ == '__main__':
    verify()
