"""Verify the unmerged endpoint moments as well as the periodic projection."""
import sys
from pathlib import Path
import numpy as np
from numpy.polynomial.legendre import leggauss

from common import check, save, kappa, density
from harmonic import speed


def read(file):
    sets = {}
    for line in file.read_text().splitlines():
        kind,*data = line.split()
        if kind=="mode":
            key = float(data[0]),float(data[1]),int(data[2])
            n = key[2]+1
            nodes = np.zeros((3,n))
            matrices = np.zeros((2,n,n))
            sets[key] = nodes,matrices,np.array(data[3:],float)
        elif kind=="moment":
            nodes[:,int(data[0])] = data[1:]
        else:
            assert kind=="matrix"
            matrices[:,int(data[0]),int(data[1])] = data[2:]
    return sets


def test(inputs,key,replays):
    s,sign,n = key
    force,points = inputs[s]
    z,w,_,_,_,gradient,_,_,_ = points.T
    H = density(z/s)/s
    fraction = H/(1+H)
    free = w@(fraction*gradient)
    mobile = w@fraction/kappa
    check(free-mobile*force,speed,1.e-14,0.)
    # Independent physical line integrals with more quadrature points.
    h = 2*np.pi/n
    xi,W = leggauss(14)
    pos = ((np.arange(n)[:,None]+(xi+1)/2)*h).ravel()
    area = np.tile(h*W/2,n)
    shapes = np.maximum(1-abs(pos[:,None]/h-np.arange(n+1)),0.)
    mass = shapes.T@(area[:,None]*shapes)
    load = (area*sign*np.cos(pos))@shapes
    transform = np.vstack([np.eye(n),np.eye(n)[0]])
    M = transform.T@mass@transform
    coeff = np.linalg.solve(M,transform.T@load)
    projected = transform@coeff
    nodes = [r[key][0] for r in replays]
    f,_,b = nodes[0]
    rate = sum(a[1] for a in nodes)
    actual_mass,K = replays[0][key][1]
    for a,m,_ in (r[key] for r in replays):
        check(a[0],f,1.e-13)
        check(a[2],b,1.e-15)
        check(m,[actual_mass,K],1.e-15)
    check(f,projected*force,1.e-10,1.e-10)
    check(actual_mass,mass,1.e-13,0.)
    check(b,load*free,1.e-15)
    check(K,mass*mobile,1.e-18)
    check(rate,load*speed,1.e-15)
    check(b-K@f,rate,1.e-15)
    # Solve the operative rate row with actual matrices and the supplied f.
    periodic_mass = transform.T@actual_mass@transform
    velocity = np.linalg.solve(periodic_mass,transform.T@(b-K@f))
    check(velocity,coeff*speed,1.e-13,0.)
    work = f[:-1]@periodic_mass@velocity
    power,interp,rate_change = sum(r[key][2][5:] for r in replays)
    check(work,power,1.e-10,1.e-9)
    check(work,force*speed*(coeff@M@coeff))
    negative = max(abs(transform.T@(b+K@f)-periodic_mass@velocity))
    assert negative>1.e-8 and work<0
    amplitude = -(velocity@periodic_mass@f[:-1])/(kappa*(velocity@periodic_mass@velocity))
    check(amplitude,-force/(kappa*speed))
    errors = np.max([r[key][2][:4] for r in replays],axis=0)
    check(errors,0.,1.e-10,0.)
    smallest = min(r[key][2][4] for r in replays)
    assert smallest>0.
    # The error integrals from C++ cover thickness 4s.
    e = shapes@projected-sign*np.cos(pos)
    check(interp,4*s*force**2*(area@e**2),1.e-10,1.e-9)
    check(rate_change,(w@fraction**2)*(force/kappa)**2*(area@e**2),1.e-17,1.e-9)
    return dict(s=s,sign=sign,n=n,ranks=len(replays),C=amplitude,
                stress_Pa=errors[0],q_error=errors[1],a_error=errors[2],foot=errors[3],
                min_rank_abs=smallest,mass_error=max(abs(actual_mass-mass).flat),
                mobility_error=max(abs(K-mobile*mass).flat),free_error=max(abs(b-free*load)),
                residual=max(abs(periodic_mass@velocity-transform.T@rate)),wrong_sign=negative,
                work_W_m=work,work_error=work-power,work_projection=power-np.pi*speed*force,
                f_rms_Pa=np.sqrt(interp/(8*np.pi*s)),q_rms=np.sqrt(rate_change/(8*np.pi*s)),
                V_rms=np.sqrt(area@(shapes@transform@velocity-sign*speed*np.cos(pos))**2/(2*np.pi)))


def main(root,folder):
    inputs = {}
    with (root/"harmonics.txt").open() as stream:
        for header in stream:
            s,count,force = header.split()
            inputs[float(s)] = float(force),np.loadtxt(stream,max_rows=int(count))
    results = []
    for ranks in (1,2):
        sets = [read(root/f"harmonics-{ranks}/output/thin-{rank}.txt") for rank in range(ranks)]
        assert len(sets[0])==12
        for key in sets[0]:
            results.append(test(inputs,key,sets))
    save(folder,"line",results)


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
