"""Challenge the tiny capacities and signed rates with independent 65-digit section solves."""
from functools import lru_cache
from pathlib import Path
import argparse

import numpy as np

from hold_fe import root, trace, write
from precise_rays import Chart, mp
from fields import decode
from phase_samples import phases
from paths import schedules


def value(x):
    n,d = x.as_integer_ratio()
    return mp.mpf(n)/d


G = mp.mpf(80_000_000_000)/3
factor = 2*G*60_000/85_000_000**2
alpha = 1-1/mp.sqrt(2)
beta = 1/(2*mp.sqrt(2))
Dc = mp.mpf("1.e-6")
a = mp.mpf(".0137")
b = mp.mpf(".0156")


def one_dim(t,width):
    # Endpoint and centre nodal basis for the correction. Bernstein for damage.
    return ([(2*t-1)*(t-1),4*t*(1-t),t*(2*t-1)],
            [(4*t-3)/width,(4-8*t)/width,(4*t-1)/width],
            [(1-t)**2,2*t*(1-t),t*t])


@lru_cache(None)
def samples(key,order):
    result = []
    for cell,_,u,_,v,_,hx,hy,c,s,w,R,_,_ in chart.samples(key,order=order):
        i,j = cell%36,cell//36
        X,Xp,Bx = one_dim(u,hx)
        Y,Yp,By = one_dim(v,hy)
        shape = []
        for y in range(3):
            for x in range(3):
                col,row = 2*i+x,2*j+y
                free = 0<col<72 and 0<row<48
                node = (row-1)*71+col-1 if free else None
                dx,dy = Xp[x]*Y[y],X[x]*Yp[y]
                shape.append((node,c*dy-s*dx,c*dx+s*dy,Bx[x]*By[y]))
        result.append((cell,shape,c,w,R))
    return result


def section(u,d,key,order):
    """Build the projected Cartesian shear without using the assembled B or transfer."""
    active = np.flatnonzero(d.reshape(-1,9).any(axis=1))
    cap,drive = mp.zero,mp.zero
    for cell,shape,cosine,line,R in samples(key,order):
        if cell not in active:
            continue
        strain = 82_000_000*cosine/G
        damage = mp.zero
        for j,(node,x,y,N) in enumerate(shape):
            if node is not None:
                strain += value(u[node])*x+value(u[node+71*47])*y
            damage += N*value(d[9*cell+j])
        H = factor*damage*(1+damage)/(1-damage)**2
        weight = line*H/(1+H)
        cap += weight*R/G
        drive += weight*strain
    return cap,drive


def solve(cap,drive,base,step):
    """Bracket directly in m/s on the admissible excursion, without inversion in asinh."""
    U,theta = base
    def fields(v):
        end = (theta+step)/(1+step*abs(v)/Dc)
        f = mp.mpf("4203173.4")*v+6_000_000*a*mp.asinh(
            v*mp.exp(mp.mpf(".75")/a)*end**(b/a)/(2*Dc))
        return U+step*v+cap*f-drive,f,end
    assert cap>0 and theta>0
    hi = mp.mpf(".43")*Dc/step
    lo = -hi
    assert fields(lo)[0]<0<fields(hi)[0]
    for j in range(190):
        mid = (lo+hi)/2
        if fields(mid)[0]<0:
            lo = mid
        else:
            hi = mid
    v = (lo+hi)/2
    residual,f,end = fields(v)
    return v,f,end,residual,hi-lo


def examine(folder, keys):
    h = trace(folder)
    with np.load(folder/"fields.npz") as z:
        mixed = decode(z["u"])
    with np.load(folder/"start.npz") as z:
        before = {k:z["e"+k] for k in ("time","slip","V","theta")}
    for j,d in enumerate(phases(folder)):
        for key in keys:
            i = np.searchsorted(h["keys"],key)
            assert h["keys"][i]==key
            C,D = section(mixed[j],d,key,6)
            cf,df = section(mixed[j],d,key,12)
            last = j-1 if j%2==0 else j-2
            def parent(k):
                return value(h[k][last,i]) if last>=0 else value(before[k][key])
            time = value(h["time"][j])
            dt = value(h["time"][j+1-j%2])-(
                value(h["time"][last]) if last>=0 else value(float(before["time"])))
            U,T,V = map(parent,("slip","theta","V"))
            if not j%2:
                base = U+alpha*dt*V,T+alpha*dt*(1-abs(V)*T/Dc)
            else:
                v,t = value(h["V"][j-1,i]),value(h["theta"][j-1,i])
                base = U+beta*dt*(V+v),T+beta*dt*(2-(abs(V)*T+abs(v)*t)/Dc)
            speed,force,age,residual,width = solve(C,D,base,alpha*dt)
            v12,f12,_,_,_ = solve(cf,df,base,alpha*dt)
            v,f,theta,cap,drive = (value(h[k][j,i]) for k in ("V","f","theta","C","D"))
            def relative(x,y):
                return abs(x-y)/max(abs(x),abs(y)) if x or y else mp.zero
            assert mp.sign(speed)==mp.sign(D-base[0])
            values = dict(C=C,D=D,base_U=base[0],base_theta=base[1],driving=D-base[0],
                          h_step=alpha*dt,velocity=speed,force=force,gap_C=relative(C,cap),gap_D=relative(D,drive),
                          delta_V=abs(speed-v),delta_f=abs(force-f),relative_V=relative(speed,v),
                          delta_theta=abs(age-theta),width=width,residual=residual,
                          quadrature_C=relative(C,cf),quadrature_D=relative(D,df),
                          quadrature_V=abs(speed-v12),quadrature_f=abs(force-f12))
            yield dict(path=str(folder.relative_to(location)),time=float(time),stage=j%2,key=key,
                       sign_changed=int(mp.sign(speed)!=mp.sign(v)),higher_order_sign=int(mp.sign(v12)!=mp.sign(v)),
                       **{k:mp.nstr(x,25) for k,x in values.items()})


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data",type=Path,default=root)
    p.add_argument("--adjacent",action="store_true",help="Also investigate the largest shifted force gaps on 288 and 289 and their mirrors")
    a0 = p.parse_args()
    location = a0.data
    chart = Chart()
    keys = (288,289,2082,2083) if a0.adjacent else (287,2084)
    name = "adjacent" if a0.adjacent else "local_return"
    rows = []
    for path in ("guard/even2",*("guarded/"+name for name in schedules),"incoming/even2","incoming/shift1"):
        batch = list(examine(location/path,keys))
        rows.extend(batch)
        write(root/(name+".csv"),rows)
        print(path,len(batch),"signs different",sum(r["sign_changed"] for r in batch),
              "relative C,D,velocity, absolute force and change at order 12 (Pa)",
              *(max(abs(float(r[k])) for r in batch)
                for k in ("gap_C","gap_D","relative_V","delta_f","quadrature_f")),flush=True)
