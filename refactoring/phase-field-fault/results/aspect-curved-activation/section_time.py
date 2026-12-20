"""Separate scalar method study. SI units, work per unit section area. No ASPECT changes."""
import csv
from pathlib import Path
import os
from mpmath import mp

mp.dps = 65
M = mp.mpf
T = M("7.8125e-9")
sigma,a,b = M(6e6),M(".0137"),M(".0156")
Dc,V0,eta = M("1e-6"),M("1e-6"),M("4203173.4")
direct = sigma*a
ratio = mp.exp(M(".75")/a)/(2*V0)
K = direct*ratio+eta
gamma = 2-mp.sqrt(2)
B = 1/(gamma*(2-gamma))
beta = (1-gamma)/(2-gamma)
capacity = M("2.393e-51")


def law(v,theta):
    return direct*mp.asinh(ratio*v*theta**(b/a))+eta*v


def slope(v,theta):
    factor = ratio*theta**(b/a)
    return eta+direct*factor/mp.hypot(1,factor*v)


def speed(f,theta):
    # Damping and undamped inverses give independent upper bounds.
    # Check the physical traction residual, including large diagnostics.
    sign,target = mp.sign(f),abs(f)
    lo = mp.zero
    hi = min(target/eta,mp.sinh(target/direct)/(ratio*theta**(b/a)))
    v = hi
    for _ in range(250):
        residual = law(v,theta)-target
        if abs(residual)<M("1e-52"):
            return sign*v
        if residual>0:
            hi = v
        else:
            lo = v
        trial = v-residual/slope(v,theta)
        v = trial if lo<trial<hi else (hi+lo)/2
    raise ArithmeticError("inverse")


def affine():
    # Frozen tangent on a fixed positive profile. The constant-particular
    # solution transports a linear D. Add a known homogeneous perturbation.
    rows = []
    for n in (1,2,4,8,16,32,64):
        z = T/(n*capacity*K)
        mid = (1-z/2)/(1+z/2)
        tr = (1-gamma*z/2)/(1+gamma*z/2)
        damped = (B*tr+1-B)/(1+beta*z)
        rows.append(dict(n=n,tau=capacity*K,mid=mid,damped=damped,
                         exact=mp.exp(-z),remaining=abs(mid)**n,
                         tr_remaining=abs(damped)**n))
    return rows


def update_age(theta,v,dt):
    r = abs(v)/Dc
    return theta+dt if not r else theta*mp.exp(-dt*r)-mp.expm1(-dt*r)/r


class PathData:
    """Manufacture a solution by prescribing U and differentiating it, then forming D."""
    def __init__(self,growing):
        self.growing = growing
        self.ceiling = capacity if growing else M("3e-44")
        self.corner = M(".65") if growing else mp.one

    def fields(self,x):
        r = min(x/self.corner,mp.one)
        c = self.ceiling*(r*r*(3-2*r) if self.growing else 1)
        cx = self.ceiling*6*r*(1-r)/self.corner if self.growing else mp.zero
        p = M("58.2e6")+M("1e5")*(x if self.growing else x+x**3)
        px = M("1e5")*(1 if self.growing else 1+3*x*x)
        return c,c*p,(cx*p+c*px)/T,cx

    def exact(self,x):
        c,u,v,cx = self.fields(x)
        # Integrate the exact age formula using its integrating factor.
        # U/Dc < 2e−30. Two terms in exp(U/Dc) give age to better than
        # 1e−65 s. The remaining integrands are piecewise polynomials.
        u0 = self.fields(mp.zero)[1]
        integral = mp.zero
        for left,right in ((mp.zero,min(self.corner,x)),(self.corner,x)):
            if left<right:
                integral += sum(w*self.fields((left+right+q*(right-left))/2)[1]
                                for q,w in nodes)*(right-left)/2
        theta = mp.exp(-u/Dc)*(mp.exp(u0/Dc)+T*(x+integral/Dc))
        f = law(v,theta)
        return c,u,v,theta,f,u+c*f,cx


nodes = list(zip(*mp.gauss_quadrature(8,"legendre")))


def reference(data,n):
    # Direct Gauss integration of exact positive slip, signed friction and radiation.
    heat = radiation = mp.zero
    for left,right in ((mp.zero,data.corner),(data.corner,mp.one)):
        if left==right:
            continue
        for q,w in zip(*mp.gauss_quadrature(n,"legendre")):
            c,u,v,theta,f,D,cx = data.exact((left+right+q*(right-left))/2)
            weight = T*(right-left)*w/2
            heat += weight*(f-eta*v)*v
            radiation += weight*eta*v*v
    c0,u0,v0,theta0,f0,_,_ = data.exact(mp.zero)
    c,u,v,theta,f,_,_ = data.exact(mp.one)
    storage = (c*f*f-c0*f0*f0)/2
    return heat+radiation+storage,heat,radiation,storage,u-u0


def implicit(C,D,base_u,base_theta,h,mid=False,tolerance=M("1e-73")):
    # Solve D = U_base + h V + C f(V,theta) in arbitrary precision.
    target = (D-base_u)/h
    v = target/(1+C*K/h)
    for _ in range(40):
        theta = (update_age(base_theta,v,h) if mid else
                 (base_theta+h)/(1+h*abs(v)/Dc))
        f = law(v,theta)
        correction = (v-target+C*f/h)/(1+C*slope(v,theta)/h)
        if abs(correction)<tolerance:
            return v,f,theta
        v -= correction
    raise ArithmeticError("implicit stage")


def run(data,method,n,ref):
    c,u,v,theta,f,D,_ = data.exact(mp.zero)
    # The growing test has a regular right limit V(0)=0. No old force enters.
    storage0 = c*f*f/2
    work = heat = radiation = travel = variation = mp.zero
    peak = late = peak_v = mp.zero
    dt = T/n
    for j in range(n):
        x0,x = M(j)/n,M(j+1)/n
        ce,ue,ve,the,fe,De,cx = data.exact(x)
        if method=="midpoint":
            cm,_,_,_,_,Dm,_ = data.exact((x0+x)/2)
            vm,fm,_ = implicit(cm,Dm,u,theta,dt/2,True)
            theta = update_age(theta,vm,dt)
            u += dt*vm
            travel += dt*abs(vm)
            work += fm*(De-D)-fm*fm*(ce-c)/2
            heat += dt*(fm-eta*vm)*vm
            radiation += dt*eta*vm*vm
            f = (De-u)/ce
            v = speed(f,theta)
        else:
            # Apply TR-BDF2 to U and theta and integrate work using the
            # same stage differences in D and C and the same RK weights.
            cg,_,_,_,_,Dg,_ = data.exact(x0+gamma/n)
            h = gamma*dt/2
            vg,fg,tg = implicit(cg,Dg,u+h*v,theta+h*(1-theta*abs(v)/Dc),h)
            ug = u+h*(v+vg)
            base_u = B*ug+(1-B)*u
            base_theta = B*tg+(1-B)*theta
            vn,fn,theta = implicit(ce,De,base_u,base_theta,beta*dt)
            u = base_u+beta*dt*vn
            work += B*((f+fg)*(Dg-D)/2-(f*f+fg*fg)*(cg-c)/4)
            work += fn*(De-B*Dg-(1-B)*D)-fn*fn*(ce-B*cg-(1-B)*c)/2
            for vel,force,weight in ((v,f,B*h),(vg,fg,B*h),(vn,fn,beta*dt)):
                heat += weight*(force-eta*vel)*vel
                radiation += weight*eta*vel*vel
                travel += weight*abs(vel)
            f,v = fn,vn
        peak = max(peak,abs(f-fe))
        peak_v = max(peak_v,abs(v-ve))
        if x0>data.corner:
            late = max(late,abs(f-fe))
        variation = max(variation,abs(ue-u))
        c,D = ce,De
    storage = c*f*f/2-storage0
    return dict(case="growing" if data.growing else "fixed",method=method,n=n,peak_f=peak,late=late,
                peak_V=peak_v,peak_U=variation,end_f=abs(f-fe),end_V=abs(v-ve),end_U=abs(u-ue),
                age=abs(theta-the),travel=abs(travel-ref[4]),work=work,work_error=abs(work-ref[0]),
                heat=heat,heat_error=abs(heat-ref[1]),radiation=radiation,storage=storage,
                defect=work-heat-radiation-storage)


def write(name,rows):
    with (Path(os.environ["t"])/(name+".csv")).open("w") as stream:
        w = csv.DictWriter(stream,list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows({k:mp.nstr(v,24) if isinstance(v,mp.mpf) else v for k,v in r.items()} for r in rows)


if __name__=="__main__":
    write("affine",affine())
    records = []
    for test in (False,True):
        data = PathData(test)
        ref = reference(data,16)
        second = reference(data,24)
        print("exact",test,*map(float,ref),"integration difference",float(abs(ref[0]-second[0])),flush=True)
        for method in ("midpoint","trbdf2"):
            for n in (4,8,16,32,64,128,256,512,1024):
                row = run(data,method,n,ref)
                records.append(row)
                print(row["case"],method,n,*(float(row[k]) for k in ("end_f","peak_f","age","work_error","defect")),flush=True)
                write("section",records)
