"""Directional entry. Stress and energy density in Pa, unit transverse measure."""
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize, brentq

from front import check, save, law, damping, Kf, speed, scale, compression, direct

G,c = 80.e9/3,85.e6
m = 2*G*Kf/c**2
shear_scale = m*c/G
# Equal-volume pieces. The two singleton directions live on the same grid as their sum.
panels = {
    "opposite": ([100,-100],[1,1]),
    "first": ([100,-100],[1,0]),
    "second": ([100,-100],[0,1]),
    "equal": ([95,95],[1,1]),
    "reverse": ([-95,-95],[1,1]),
    "same_sign": ([55,130],[1,1]),
    "unequal": ([100,-100],[1,.25]),
    "inside": ([20,-10],[.5,1]),
    "stick_edge": ([42,42],[1,1]),
    "threshold": ([127,127],[1,1]),
    "zero": ([0,0],[1,1]),
    "three": ([130,-65,95],[1,.5,.2]),
    "shrinking": ([100,-100],[1.e-6,1.e-6])}


def primal(traction,direction,bound,epsilon,dt):
    # Scale beta by m c / G and the mean direction to condition tiny directions.
    use = direction>0
    count = len(direction)
    mean = np.mean(direction)
    weights = direction[use]/mean
    stress = traction[use]/c
    d = epsilon*direction[use]
    # Exact finite increment at fixed total strain: the spring and host terms
    # contribute epsilon*(1/H+1). Use the continuous expression at epsilon=0.
    diagonal = (1-d)**2/((1+d)*weights) + epsilon*m*mean
    penalty = damping*epsilon*shear_scale*mean/(dt*c)

    def objective(x):
        z,absolute = x[:-1],x[-1]
        net = sum(z)/count
        return (diagonal@(z*z)-2*(stress@z))/count+2*bound/c*absolute+penalty*net**2

    def gradient(x):
        z = x[:-1]
        return 2*np.r_[(diagonal*z-stress+penalty*sum(z)/count)/count,bound/c]

    C = np.ones((2,len(stress)+1))
    C[0,:-1] = 1/count
    C[1,:-1] = -1/count
    result = minimize(objective,np.zeros(C.shape[1]),jac=gradient,method="SLSQP",
                      constraints={"type":"ineq","fun":lambda x:C@x,"jac":lambda x:C},
                      options={"ftol":1.e-14,"maxiter":100})
    assert result.success and min(C@result.x)>-1.e-12
    z = np.zeros_like(direction)
    z[use] = result.x[:-1]*mean
    return -objective(result.x),shear_scale*z


def directions():
    rows = []
    for name,(stress,mode) in panels.items():
        t,w = np.array(stress)*1.e6,np.array(mode,float)
        mean = np.average(t,weights=w)
        variance = np.average((t-mean)**2,weights=w)
        for F in (0.,42.e6):
            predicted = (variance+max(abs(mean)-F,0.)**2)/c**2
            separate = np.average(np.maximum(abs(t)-F,0)**2,weights=w)/c**2
            for eps in (0.,1.e-2,1.e-5,1.e-8):
                for dt in (1.,.01,.0001):
                    drive,beta = primal(t,w,F,eps,dt)
                    if eps==0:
                        check(drive,predicted)
                    assert np.all(beta[w==0]==0.)
                    rows.append(dict(case=name,F=F,epsilon=eps,dt=dt,drive=drive,
                        predicted=predicted,individual=separate,error=drive-predicted,
                        signed=beta.mean(),local=abs(beta).mean(),
                        first_variation=Kf*w.mean()*(1-drive)))
    return rows


def potential(rate,F):
    """Integral of the complete positive sliding curve from zero to rate."""
    A = compression*direct
    def smooth(v):
        return A*v*(np.arcsinh(v/scale)-v/(np.hypot(v,scale)+scale))
    cross = min(rate,scale*np.sinh(F/A))
    return F*cross+smooth(rate)-smooth(cross)+.5*damping*rate**2


def mobility():
    # Equal positive t. q is the thickness-integrated velocity. Test the full
    # fixed-age regularized law, including the very small linear interval near rest.
    rows = []
    for trial in (30.e6,95.e6):
        for eps in (0.,1.e-3,1.e-10,1.e-20,1.e-28,1.e-34,1.e-40):
            H = m*eps*(1+eps)/(1-eps)**2
            for dt in (.001,1.):
                mobility = H/(1+H)/G/dt
                for label,F in (("A",0.),("B",42.e6)):
                    if mobility==0:
                        # At V=0 the B graph gives an interval. Do not choose
                        # a reaction for a massless section by dividing by H.
                        v = 0.
                        lo,hi = -F,F
                    elif trial<=F:
                        v = 0.
                        lo = hi = trial
                    else:
                        def reaction(v):
                            return max(F,law(v)-damping*v)+damping*v
                        v = brentq(lambda q:q/mobility+reaction(q)-trial,0.,trial*mobility,xtol=1.e-100)
                        lo = hi = reaction(v)
                        check(v/mobility+hi,trial)
                    limit = (max(0.,trial-F)/c)**2
                    gain = (dt*(trial*v-.5*v*v/mobility-potential(v,F))/(Kf*eps)
                            if eps else None)
                    if eps==1.e-40:
                        check(gain,limit)
                    rows.append(dict(law=label,gain=gain,limit=limit,trial=trial,epsilon=eps,dt=dt,mobility=mobility,
                                     V=v,low=lo,high=hi,min_drive=(max(trial-hi,lo-trial,0.)/c)**2,
                                     max_drive=((trial-lo)/c)**2))
    return rows


if __name__=="__main__":
    out = Path(sys.argv[1])
    save(out,"primal",directions())
    save(out,"mobility",mobility())
    # An intact piece with zero compliance shares the reaction solved on
    # a mobile neighbour. Choose its host load to give a known signed rate.
    fresh = []
    for target in (-speed,speed):
        mobility = .5/G
        load = target/mobility+law(target)
        solved = brentq(lambda v:v/mobility+law(v)-load,-2*speed,2*speed,xtol=1.e-24)
        f = law(solved)
        check(f,law(target))
        fresh.append(dict(trial=load,V=solved,f=f,drive=((95.e6-f)/c)**2))
    save(out,"sliding",fresh)
