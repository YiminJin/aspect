"""Recompute the ambiguous signed loads using 80-decimal geometry and Q2 fields.
Independently integrate by parts along the cut to expose cancellation.
"""
from functools import lru_cache
from pathlib import Path
import csv
import sys

import mpmath as mp
from scalar_check import G, m, real, save
from cut_reference import reference

root=Path(sys.argv[1])
half=real(".125")


@lru_cache(None)
def nodes(n):
    return list(zip(*mp.gauss_quadrature(n,"legendre")))


def clip(x):
    return max(0,min(1,x))


def shape(x):
    return [(1-x)*(1-2*x),4*x*(1-x),x*(2*x-1)],[4*x-3,4-8*x,4*x-1]


def integrate(n,angle,offset,s,order):
    t=mp.matrix([mp.cospi(real(angle)/180),mp.sinpi(real(angle)/180)])
    normal=mp.matrix([-t[1],t[0]])
    pitch=real(2)/n
    center=(s-real(".5"))*t-pitch*mp.matrix([offset,-real(".7")*offset])
    ends=[-real(".4"),real(".4")]
    for k in range(2):
        for i in range(-n//2,n//2):
            z=(i*pitch-center[k])/normal[k]
            if abs(z)<real(".4"):
                ends.append(z)
    ends.sort()
    b=absolute=capacity=parts=real(0)
    for left,right in zip(ends,ends[1:]):
        midpoint=(left+right)/2
        origin=mp.matrix([pitch*mp.floor(v/pitch) for v in center+midpoint*normal])
        d,u={},{}
        for i in range(3):
            for j in range(3):
                node=origin+pitch*mp.matrix([i,j])/2
                along=s+mp.fdot(node-center,t)
                z=mp.fdot(node-center,normal)
                r=clip((along-real(".371"))/real(".18"))
                assert along<real(".61") or z<=0 or s>real(".36")
                u[i,j]=58_000_000*max(z,0)*(3-2*r)*r*r
                if i!=1 and j!=1:
                    d[i//2,j//2]=clip((z-real(".05"))/real(".1"))/real(4)

        def values(z):
            x,y=(center+normal*z-origin)/pitch
            X,dX=shape(x)
            Y,dY=shape(y)
            value=grad=phase=dp=real(0)
            for (i,j),v in u.items():
                value+=X[i]*Y[j]*v
                grad+=v*(dX[i]*Y[j]*normal[0]+X[i]*dY[j]*normal[1])/pitch
            for (i,j),v in d.items():
                a,b=(x if i else 1-x),(y if j else 1-y)
                phase+=v*a*b
                dp+=v*((2*i-1)*b*normal[0]+(2*j-1)*a*normal[1])/pitch
            H=m*phase*(1+phase)/(1-phase)**2
            mu=H/((1+H)*G*half)
            derivative=m*(1+3*phase)*dp/((1-phase)**3*(1+H)**2*G*half)
            return mu*grad,mu,value*mu,value*derivative

        parts+=values(right)[2]-values(left)[2]
        for x,w in nodes(order):
            q,mu,_,delta=values(midpoint+x*(right-left)/2)
            dz=w*(right-left)/2
            absolute+=dz*abs(q)
            b+=dz*q
            capacity+=dz*mu
            parts-=dz*delta
    return b,capacity,absolute,parts


results=[]
for row in csv.DictReader((root/"measure/tiny.csv").open()):
    # The two histories share all nodal values in these cells.
    if float(row["amplitude"])==2.:
        continue
    n,angle=int(row["n"]),int(row["angle"])
    shift,s=map(float,(row["shift"],row["s"]))
    coarse=integrate(n,angle,real(shift),real(s),8)
    b,C,absolute,parts=integrate(n,angle,real(shift),real(s),20)
    assert abs(b-parts)<real("1.e-42")
    f=reference(float(b),float(C),s)[1]
    results.append(dict(n=n,angle=angle,shift=shift,s=s,load=float(row["load"]),exact_Q8=float(coarse[0]),
                        Q20=float(b),absolute=float(absolute),by_parts=float(parts),
                        C=float(C),actual_f=float(row["force"]),physical_f=0.,dense_f=f))
    print(n,angle,s,*[mp.nstr(v,5) for v in (coarse[0],b,absolute,parts)],flush=True)
save(root/"measure/precision.csv",results)
