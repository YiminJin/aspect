"""Projection, its work adjoint and physical phase tests. SI except for reported drives."""
from functools import lru_cache
from pathlib import Path
import csv
import sys

import numpy as np
from numpy.polynomial.legendre import leggauss

speed = 1.e-6
compression = 70.e6
direct = .0137
damping = 4203173.4
scale = 2*speed*np.exp(-.75/direct)
Kf = 6.e4


def save(folder,name,rows):
    with (folder/(name+".csv")).open("w") as stream:
        writer = csv.DictWriter(stream,fieldnames=rows[0],lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def check(x,y,atol=1.e-10,rtol=1.e-9):
    np.testing.assert_allclose(x,y,atol=atol,rtol=rtol)


def law(v):
    return compression*direct*np.arcsinh(v/scale)+damping*v


def tangent(v):
    return compression*direct/np.hypot(v,scale)+damping


@lru_cache(None)
def rule(n):
    t,w = leggauss(n)
    return (t+1)/2,w/2


def stations(v0,v1,order):
    # Avoid subtracting two almost equal inverse hyperbolic sines.
    if order and v0*v1>0 and min(abs(v0),abs(v1))>.1*max(abs(v0),abs(v1)):
        t,w = rule(order)
        return t,w,(1-t)*v0+t*v1
    if not order or v0==v1:
        t,w = rule(8)
        t = ((np.arange(4)[:,None]+t)/4).ravel()
        return t,np.tile(w/4,4),v0*(1-t)+v1*t
    # Resolve a zero crossing on either side on the physical velocity scale.
    # Avoid forming the small v by subtracting almost equal nodal values.
    lo,hi = np.arcsinh(np.array([v0,v1])/scale)
    u,w = rule(order)
    z = lo+(hi-lo)*u
    v = scale*np.sinh(z)
    x = (v-v0)/(v1-v0)
    return x,w*(hi-lo)*scale*np.cosh(z)/(v1-v0),v


def mass(nodes):
    h = np.diff(nodes)
    M = np.diag((np.r_[h,0]+np.r_[0,h])/3)
    return M+np.diag(h/6,1)+np.diag(h/6,-1)


def project(nodes,v,order=0):
    M = mass(nodes)
    load = np.zeros_like(v)
    jac = np.zeros_like(M)
    power = np.zeros(2)
    for i,h in enumerate(np.diff(nodes)):
        x,w,values = stations(v[i],v[i+1],order)
        N = np.array([1-x,x])
        load[i:i+2] += N@(w*h*law(values))
        jac[i:i+2,i:i+2] += (N*(w*h*tangent(values)))@N.T
        power[int(nodes[i]>=1)] += h*(w@(values*law(values)))
    f = np.linalg.solve(M,load)
    check(v@M@f,sum(power))
    return f,np.linalg.solve(M,jac),power


def traces(kind,n):
    lo,hi = dict(full=(0,2),edge=(1,2),left=(0,1),right=(1,2))[kind]
    return np.linspace(lo,hi,(hi-lo)*n+1)


def sites(cells):
    t,w = rule(8)
    dx = 2.25/cells
    return (dx*(np.arange(cells)[:,None]+t)-.125).ravel(),np.tile(w*dx,cells)


def forward(nodes,field,cells=0):
    if field=="ramp":
        return speed*np.maximum(0.,nodes-1)
    if cells:
        x,w = sites(cells)
        q = speed*np.where((x>1)|(field=="constant"),1.,0.)
        active = (x>=nodes[0]) & (x<=nodes[-1])
        j = np.clip(np.searchsorted(nodes,x)-1,0,len(nodes)-2)
        s = (x-nodes[j])/(nodes[j+1]-nodes[j])
        rhs = sum(np.bincount(j+i,w*q*active*b,minlength=len(nodes))
                  for i,b in enumerate((1-s,s)))
    else:
        element = np.diff(nodes)*speed*((nodes[:-1]>=1)|(field=="constant"))
        rhs = (np.r_[element,0]+np.r_[0,element])/2
    return np.linalg.solve(mass(nodes),rhs)*(-1 if field=="reverse" else 1)


def test(nodes,f,df,a,b):
    # Exact panel integration even when several line knots traverse one phase test.
    bounds = np.r_[a,nodes[(nodes>a)&(nodes<b)],b]
    t,w = rule(4)
    x = (bounds[:-1,None]+np.diff(bounds)[:,None]*t).ravel()
    s = (x-a)/(b-a)
    weights = (np.diff(bounds)[:,None]*w).ravel()*6*s*(1-s)/(b-a)
    y = (95.e6-np.interp(x,nodes,f,left=0.,right=0.))/85.e6
    dy = -np.interp(x,nodes,df,left=0.,right=0.)/85.e6
    return weights@(y*y),2*weights@(y*dy)


def leakage(x,y):
    a,b = y[:-1],y[1:]
    width = np.diff(x)
    change = a*b<0
    area = width*(abs(a)+abs(b))/2
    area[change] = width[change]*(a[change]**2+b[change]**2)/(2*abs(a[change]-b[change]))
    return sum(area[x[:-1]<1])


def local_power(nodes,v,f,field):
    # Split linear products at their roots for a signed local work audit.
    results = []
    for i,h in enumerate(np.diff(nodes)):
        t,w = rule(3)
        bounds = [0.,1.]
        for y in (v,f):
            if y[i]*y[i+1]<0:
                bounds.append(y[i]/(y[i]-y[i+1]))
        bounds = np.unique(bounds)
        x = (bounds[:-1,None]+np.diff(bounds)[:,None]*t).ravel()
        weight = h*(np.diff(bounds)[:,None]*w).ravel()
        V = v[i]*(1-x)+v[i+1]*x
        F = f[i]*(1-x)+f[i+1]*x
        q = V if field=="ramp" else speed*(1 if nodes[i]>=1 or field=="constant" else 0)
        if field=="reverse":
            q = -q
        results.append([weight@(V*F),weight@np.minimum(V*F,0.),weight@(q*F)])
    parts = np.array(results)
    return parts[nodes[:-1]<1].sum(axis=0),parts[nodes[:-1]>=1].sum(axis=0)


def study(out):
    front,phase,profiles,actions = [],[],[],[]
    for n in (1,2,4,8,16,32,64,128):
        h = 1/n
        for kind in ("full","edge","left","right"):
            x = traces(kind,n)
            for field in ("ramp","jump","constant","reverse"):
                if kind!="full" and field in ("constant","reverse"):
                    continue
                v = forward(x,field)
                f,A,power = project(x,v)
                refined,_,fine = project(x,v,96)
                # Endpoint cancellation in the transformed rule for nearly constant V
                # is checked independently below.
                finer,_,exact = project(x,v,160)
                left,right = local_power(x,v,f,field)
                check(left[2]+right[2],sum(power))
                fixed,df = test(x,f,A@v,.625,.875)
                near,_ = test(x,f,A@v,1-3*h/8,1-h/8)
                actual,_ = test(x,finer,A@v,.625,.875)
                front.append(dict(n=n,geometry=kind,field=field,v0=v[0],v1=v[1],vlast=v[-1],
                   f0=f[0],f1=f[1],flast=f[-1],fine0=finer[0],fine1=finer[1],fine_last=finer[-1],
                   fixed=fixed,near=near,refined=actual,derivative=df,
                   maximum=max(abs(f[x<=1]),default=0.) if kind in ("full","left") else 0.,
                   leakage=leakage(x,f),speed_leak=leakage(x,v),station_left=power[0],
                   station_right=power[1],projected_left=left[0],projected_right=right[0],
                   bulk_left=left[2],bulk_right=right[2],negative=left[1]+right[1],
                   power=sum(power),ref_power=sum(exact),quadrature=max(abs(finer-refined))))
                if kind!="full" or field not in ("ramp","jump"):
                    continue
                if n<=16:
                    profiles.extend(dict(n=n,field=field,x=j,V=k,f=l) for j,k,l in zip(x,v,f))
                if field=="ramp":
                    for m in (1,2,4,8,16,32):
                        a,b = 1-3/(8*m),1-1/(8*m)
                        d,_ = test(x,f,A@v,a,b)
                        phase.append(dict(n=n,m=m,a=a,b=b,drive=d,raw=Kf*(b-a)/3*(1-d),
                                          opens=int(d>1)))
                if n<=8:
                    # A direction proportional to v stays at rest on zero intervals.
                    # The second action resolves the actual derivative at zero.
                    for label,direction in (("scale",v),("rest",scale*(x<=1))):
                        if label=="rest" and field!="ramp":
                            continue
                        true = A@direction
                        for eps in (.01,.002,.001):
                            def value(z):
                                perturbed = v+z*direction
                                forces = project(x,perturbed)[0]
                                drive,_ = test(x,forces,true,.625,.875)
                                return np.r_[forces,drive]
                            for side in (-1,1):
                                step = side*eps
                                delta = [value(j*step)-np.r_[f,fixed] for j in range(1,5)]
                                fd = np.array([48,-36,16,-3])@delta/(12*step)
                                derivative = test(x,f,true,.625,.875)[1]
                                error = max(abs(fd[:-1]-true))
                                phase_error = abs(fd[-1]-derivative)
                                if eps==.002:
                                    check(fd[-1],derivative)
                                    assert error<1.e-10+1.e-9*max(abs(true))
                                actions.append(dict(n=n,field=field,direction=label,side=side,eps=eps,
                                               error=error,relative=error/max(abs(true)),phase=phase_error))
    # Test the unilateral switch on a uniform intact section with t=c.
    # Residual is min(0,1-drive) in a neighborhood of this lower obstacle.
    x = traces("full",1)
    v = forward(x,"constant")*scale/speed
    for side in (-1,1):
        expected = min(0.,2*side*tangent(0.)*scale/85.e6)
        def projected(h):
            f = project(x,side*h*v)[0]
            return min(0.,1-(1-f[0]/85.e6)**2)
        eps = .002
        fd = sum(a*projected(j*eps) for j,a in enumerate((0,48,-36,16,-3)))/(12*eps)
        check(fd,expected)
        actions.append(dict(n=1,field="constant",direction="lower",side=side,eps=eps,
                            error="",relative="",phase=abs(fd-expected)))
    for name,data in (("front",front),("phase",phase),("profiles",profiles),("actions",actions)):
        save(out,name,data)


if __name__=="__main__":
    study(Path(sys.argv[1]))
