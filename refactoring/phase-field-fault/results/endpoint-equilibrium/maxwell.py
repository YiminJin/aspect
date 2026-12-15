"""Uniform plane-strain patch at fixed walls, with an exact two-mode solution."""
from pathlib import Path
import sys
import numpy as np

from endpoint import check, save
from evolution import G, L, gamma, alpha, b, impedance

# z=2Z:P, U=L a. Zxx and Zyy have the same relaxation rate. Zzz=−Zxx−Zyy.
H = 24*.2*1.2/.8**2
F = H/(1+H)
z0 = .0004
normal = np.array([.0002,-.00007,-.00013])


def test(method, omega, n, balanced):
    h = 1/n
    m = G/impedance
    k = m*(1+1/H)/L
    # z' = -omega z, U' = V-omega U, V=(G/impedance)(z - U/(L F)).
    operator = np.array([[-omega,0.],[m,-omega-k]])
    exact = L*F*z0
    start = np.array([z0,exact*(1 if balanced else .75)])
    def solution(t):
        return np.exp(-omega*t)*np.array([z0,exact+(start[1]-exact)*np.exp(-k*t)])
    def fields(y):
        z,U = y
        a = U/L
        t = G*(z-a)
        force = t-G*a/H
        V = force/impedance
        check(a,F*(z-force/G))
        check((operator@y)[1]+omega*U,V)
        # Include all three normal stresses, the third from plane-strain deviatoricity.
        B = L*(t*t/(2*G)+G*(normal@normal)*(z/z0)**2)
        S = G*U*U/(2*H*L)
        return B,S,V
    y = start.copy()
    bulk = spring = friction = moment = peak = 0.
    travel = integrated = 0.
    for i in range(n):
        if method=="M":
            mid = np.linalg.solve(np.eye(2)-h*.5*operator,y)
            end = y+h*(operator@mid)
            stages = [(1.,mid)]
        else:
            system = np.eye(2)-alpha*h*operator
            stage = np.linalg.solve(system,y+alpha*h*(operator@y))
            end = np.linalg.solve(system,y+b*h*(operator@(y+stage)))
            stages = [(b,y),(b,stage),(alpha,end)]
        increment = end[1]-y[1]
        projected = 0.
        for weight, state in stages:
            B,S,V = fields(state)
            increment += h*weight*omega*state[1]
            projected += h*weight*V
            travel += h*weight*abs(V)
            bulk += h*weight*2*omega*B
            spring += h*weight*2*omega*S
            friction += h*weight*impedance*V*V
        moment = max(moment,abs(increment-projected))
        integrated += increment
        y = end
        peak = max(peak,max(abs(y-solution((i+1)*h))))
    z = -h*omega
    amplification = (1+z/2)/(1-z/2) if method=="M" else (1+(1-2*alpha)*z)/(1-alpha*z)**2
    check(y[0]/z0, amplification**n)
    if balanced:
        check([travel,integrated],0.,1.e-14)
    change = np.subtract(fields(y)[:2],fields(start)[:2])
    defect = -sum(change)-bulk-spring-friction
    if method=="M":
        check(defect,0.)
    assert moment < 1.e-14
    return dict(method=method, balanced=int(balanced), omega=omega, n=n, factor=amplification,
                exact=np.exp(z), peak=peak, final=max(abs(y-solution(1.))), velocity=fields(y)[2],
                bulk_change=change[0],spring_change=change[1],bulk_loss=bulk,spring_loss=spring,
                fric=friction,defect=defect,travel=travel,integrated=integrated,
                increment=y[1]-start[1],moment=moment)


if __name__=="__main__":
    assert F > 0
    # First right derivative at intact, including the energy release term.
    d = 1.e-8
    def fraction(x):
        return 24*x*(1+x)/((1-x)**2+24*x*(1+x))
    check(fraction(0),0.)
    check((4*fraction(d)-fraction(2*d))/(2*d),24.)
    # Uniform intact loading switches between a binding and free row at c.
    # Differentiate the constrained row from both sides and the drive from d>0.
    def drive(d,trial):
        Hprime = 24*(1+3*d)/(1-d)**3
        return Hprime*(trial*(1-fraction(d)))**2/(2*G)

    def projected(trial):
        return -np.clip(drive(0.,trial)/12.-1.,0.,1.)

    check(drive(0.,1000.),12.)
    check((3*drive(0.,1000.)-4*drive(d,1000.)+drive(2*d,1000.))/(2*d),504.,1.e-6)
    for h in (.1,.01,.001):
        check(projected(1000.-h)/(-h),0.)
        check((4*projected(1000.+h)-projected(1000.+2*h))/(2*h),-.002)
    for x in (.01,1.,100.):
        factor = (1+(1-2*alpha)*1j*x)/(1-alpha*1j*x)**2
        check(abs(factor)**2,(1+2*(alpha*x)**2)/(1+(alpha*x)**2)**2)
        assert abs(factor)<1
    save(Path(sys.argv[1]),"maxwell",[test(m,w,n,flag) for flag in (True,False)
        for m in ("M","TR") for w,counts in ((1,(4,16,64,256)),(100,(1,16,256,1024))) for n in counts])
