"""Independent fixed-wall and homogeneous controls, in SI."""
from pathlib import Path
import sys

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.optimize import brentq

from equilibrium import G, toughness, strength, precision, compliance, slope, check, save
from paths import read

Lc = G*toughness/strength**2


def walls(folder):
    # Reconstruct from full gradients in the damaged slab and the extra intact host.
    s,loads,fields = read(folder,"base-2048")
    rows = []
    for length in (.5,2.):
        ratio = length/Lc
        for u,D in zip(loads,fields):
            state = s.evaluate(D,u)
            traction = state["t"]
            a = compliance(s.P@D,s.m)*traction/G
            wall = s.weights@(traction/G+a)+(length-8*s.ell)*traction/G
            v = strength*wall/toughness
            check(v,u+ratio*traction/strength)
            rows.append(dict(length=length,u=u,r=traction/strength,v=v))
    save(folder,"walls",rows)


def perturb(length,order,epsilon):
    """Minimize the elastic energy at prescribed displacement, including both intact flanks."""
    ell = precision(1/32)
    Kf = 3*toughness/(8*ell)
    m = 2*G*Kf/strength**2
    b = np.pi/np.sqrt(3.)
    xi,w = leggauss(order)
    z,weight = b*ell*xi,b*ell*w
    d = epsilon*(1+np.cos(np.sqrt(3.)*z/ell))/2
    gradient = -epsilon*np.sqrt(3.)/(2*ell)*np.sin(np.sqrt(3.)*z/ell)
    surface = Kf*(weight@(d+ell**2*gradient**2))
    delta = length*strength/G
    H = compliance(d,m)
    traction = G*delta/(length+weight@H)
    a = H*traction/G
    check(length*traction/G+weight@a,delta)
    # Difference of squares for the elastic host. The intact spring is absent.
    change = (traction-strength)*(traction+strength)*length/(2*G)
    spring = weight@(G*a*a/(2*H))
    check(change+spring,(traction-strength)*delta/2)
    return (surface+change+spring)/(epsilon**2*toughness)


def stability(folder):
    rows = []
    b = np.pi/np.sqrt(3.)
    for length in (.5,2.):
        target = 9*b/16*(b/2*Lc/length-1)
        for order in (16,32,64):
            for size in (.01,.001,.0001,.00005,.000025):
                epsilon = precision(size)
                first = perturb(length,order,epsilon)
                half = perturb(length,order,epsilon/2)
                estimate = 2*half-first
                rows.append(dict(length=length,order=order,epsilon=size,coefficient=first,
                                 half=half,limit=estimate,target=target,error=estimate-target))
            assert abs(estimate-target)<1.e-5
    save(folder,"wall_bump",rows)


def uniform(d,T,m,G=G,c=strength):
    """Local shear balance at imposed engineering strain and fixed damage."""
    d,m,T = map(precision,(d,m,T))
    Kf = m*c*c/(2*G)
    H = compliance(d,m)
    gamma = c*T/G
    a = G*gamma/(G+G/H)
    check(G*(gamma-a),G*a/H)
    # Minimized energy minus the intact energy divided by Kf.
    change = d+G*(a*(a-2*gamma)+a*a/H)/(2*Kf)
    derivative = 1-G*(a/H)**2*slope(d,m)/(2*Kf)
    return change,derivative


def contact(m,samples):
    # For each d solve energy equality by elastic quadratic scaling.
    # Seek stationarity there. No critical phase or strain enters the search.
    def strain(d):
        change,_ = uniform(d,1.,m)
        return np.sqrt(d/(d-change))

    def variation(d):
        return uniform(d,strain(d),m)[1]

    grid = np.linspace(1.e-5,.99999,samples)
    signs = np.sign([variation(d) for d in grid])
    brackets = np.where(signs[:-1]*signs[1:]<0)[0]
    if not len(brackets):
        assert np.all(signs>0.)
        return np.nan,np.nan
    assert len(brackets)==1
    j = brackets[0]
    d = brentq(variation,grid[j],grid[j+1],xtol=1.e-14)
    T = strain(d)
    check(uniform(d,T,m),0.)
    for sign in (-1,1):
        assert uniform(d+sign*.0001,T,m)[0]>0
    return d,T


def homogeneous(folder):
    results,expansion = [],[]
    for m in (.4429065744,1.,2.,3.,6.,12.):
        ell = .75*Lc/m
        d,T = contact(m,64)
        fine_d,fine_T = contact(m,257)
        if m<3:
            check([fine_d,fine_T],[d,T])
            check([d,T],[2/np.sqrt(1+m)-1,np.sqrt(4*np.sqrt(1+m)-4-m)],1.e-8,0.)
        else:
            assert np.isnan(d) and np.isnan(fine_d)
        results.append(dict(m=m,ell=ell,d=d,T=T,refined_d=fine_d,refined_T=fine_T,
                            intact_at_tie=1-T*T,quadratic=m-3))
        for trial in ([T] if m<3 else [])+[.99,1.,1.01]:
            for step in (.001,.0001,.00001):
                full = uniform(step,trial,m)[0]
                half = uniform(step/2,trial,m)[0]
                variation = (4*half-full)/step
                power = 3 if m==3 else 2
                leading = ((2*half*2**power-full)/step**power if trial==1 else np.nan)
                expansion.append(dict(m=m,T=trial,step=step,variation=variation,
                                      target=1-trial**2,power=power,leading=leading))
            check(variation,1-trial**2,1.e-7,0.)
            if trial==1:
                check(leading,4 if m==3 else m-3,1.e-6,0.)
    save(folder,"homogeneous",results)
    save(folder,"variation",expansion)
    modulus,Kf,ell,m = 26666666667.,60000.,.0625,results[0]["m"]
    c = np.sqrt(2*modulus*Kf/m)
    d,T = contact(m,257)
    check(uniform(d,T,m,modulus,c),0.)
    save(folder,"historical",[dict(toughness=8*ell*Kf/3,strength=c,d=d,stress=c*T)])


if __name__=="__main__":
    folder = Path(sys.argv[1])
    walls(folder)
    stability(folder)
    homogeneous(folder)
