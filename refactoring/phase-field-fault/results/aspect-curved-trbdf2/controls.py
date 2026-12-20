"""Scalar controls independent of the FE assembly. SI, energies per unit area."""
from functools import lru_cache

import numpy as np
from scipy.integrate import solve_ivp

from stages import here, root, table, alpha, weight, resistance, invert, ageing, wide
import section_time as scalar
from section_time import M, mp, T, Dc, gamma, beta, B

folder = root/"controls"


def manufactured(key,capacity):
    data = scalar.PathData(True)
    data.ceiling = M(str(float(capacity)))
    ref = scalar.reference(data,48)
    assert abs(ref[1]-scalar.reference(data,24)[1])<M("1e-4")*ref[1]
    exact = lru_cache(None)(data.exact)
    for n in (8,16,32,64,128):
        for name in ("equal","shift","split","early","late","near","extra"):
            count = n+int(name=="extra")
            nodes = [(j+M(".5"))/n for j in range(n)] if name=="shift" else [M(j)/count for j in range(1,count)]
            if name in ("split","early","late","near"):
                offset = {"split":0,"early":M("-.1"),"late":M(".1"),"near":M(".01")}[name]
                nodes.append(data.corner+offset/n)
            grid = [mp.zero]+sorted(set(nodes))+[mp.one]
            c,u,v,theta,f,D,_ = exact(mp.zero)
            peak = internal = error = travel = loss = work = stage_rate = mp.zero
            for left,right in zip(grid,grid[1:]):
                dt = T*(right-left)
                g = exact(left+gamma*(right-left))
                e = exact(right)
                h = beta*dt
                r = 1-theta*abs(v)/Dc
                vg,fg,tg = scalar.implicit(g[0],g[5],u+h*v,theta+h*r,h)
                ug = u+h*(v+vg)
                ve,fe,te = scalar.implicit(e[0],e[5],B*ug+(1-B)*u,B*tg+(1-B)*theta,h)
                work += B*((f+fg)*(g[5]-D)/2-(f*f+fg*fg)*(g[0]-c)/4)
                work += fe*(e[5]-B*g[5]-(1-B)*D)-fe*fe*(e[0]-B*g[0]-(1-B)*c)/2
                for w,q,F in ((B*h,v,f),(B*h,vg,fg),(h,ve,fe)):
                    assert F*q>=0
                    travel += w*abs(q)
                    loss += w*F*q
                u = B*ug+(1-B)*u+h*ve
                v,f,theta,c,D = ve,fe,te,e[0],e[5]
                internal = max(internal,abs(fg-g[4]))
                peak = max(peak,abs(fe-e[4]))
                stage_rate = max(stage_rate,abs(vg-g[2]))
                error = max(error,abs(ve-e[2]))
            yield dict(key=key,n=n,schedule=name,steps=len(grid)-1,C=capacity,internal=float(internal),
                       endpoint=float(peak),final=float(abs(fe-e[4])),rate=float(error),stage_rate=float(stage_rate),
                       age=float(abs(theta-e[3])),travel=float(abs(travel-ref[4])),work=float(abs(work-ref[0])),
                       loss=float(abs(loss-ref[1]-ref[2])),defect=float(work-loss-c*f*f/2))


def holds():
    # Integrate force instead of slip for the independent monotone hold.
    C = wide("3e-44")
    duration = wide("7.8125e-9")
    for start in (0.,1.e5,-1.e5):
        def rhs(x,y):
            force,age = y[0],1+y[1]
            rate = 2.e-6*np.exp(-(.75+.0156*np.log(age))/.0137)*np.sinh(force/82200.)
            # The radiation term here is <1e-22 Pa. Reinsert by Newton.
            for _ in range(2):
                val,tangent = resistance(rate,age,0.)
                rate -= (val-force)/tangent
            return -float(duration/C)*rate,float(duration)*ageing(age,rate)
        ref = solve_ivp(rhs,(0,1),[start,0.],method="DOP853",rtol=2.e-13,atol=[1.e-12,1.e-23],dense_output=True)
        assert ref.success
        for n in (8,16,32,64,128):
            dt = duration/n
            u,theta,f = wide(0),wide(1),wide(start)
            v = wide(scalar.speed(M(start),mp.one).__str__())
            travel = loss = peak = internal = wide(0)
            for j in range(n):
                h = alpha*dt
                def solve(base,age):
                    rate,force,_ = invert(np.array([age]),h,np.array([C]),np.array([C*start-base]))
                    return rate[0],force[0],(age+h)/(1+h*abs(rate[0])/1.e-6)
                vg,fg,tg = solve(u+h*v,theta+h*ageing(theta,v))
                base = u+dt*weight*(v+vg)
                vn,fn,tn = solve(base,theta+dt*weight*(ageing(theta,v)+ageing(tg,vg)))
                for w,q,F in ((weight,v,f),(weight,vg,fg),(alpha,vn,fn)):
                    travel += w*dt*abs(q)
                    loss += w*dt*q*F
                internal = max(internal,abs(fg-ref.sol(float((j+2*alpha)/n))[0]))
                peak = max(peak,abs(fn-ref.sol((j+1)/n)[0]))
                u,v,theta,f = base+h*vn,vn,tn,fn
            fe = ref.y[0,-1]
            yield dict(start=start,n=n,internal=internal,peak=peak,age=abs(theta-1-ref.y[1,-1]),
                       slip=u,travel=travel,travel_error=abs(travel-C*abs(start-fe)),loss=loss,
                       loss_error=abs(loss-C*(start**2-fe**2)/2),defect=C*(start**2-f**2)/2-loss)


if __name__=="__main__":
    table(folder/"rest.csv",list(holds()))
    archive = np.load(here.parent/"aspect-curved-activation/data/traces/as-e16.npz")
    results = []
    for k in (1304,1229,1228,1223,1222,1218):
        results.extend(manufactured(k,archive["trace"][-1,0,list(archive["keys"]).index(k)]))
        table(folder/"profiles.csv",results)
        print(k,len(results),flush=True)
