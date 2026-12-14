"""Check the actual unmodified 2D rows against independent 1D integrals."""
import sys
from pathlib import Path
import numpy as np

from slab import energy,Slab,beta
from common import check,save,G,compliance
from onset import families


def read(file):
    cases = {}
    rows = []
    for line in file.read_text().splitlines():
        kind,*fields = line.split()
        if kind=="row":
            rows.append(fields)
        else:
            assert kind=="case"
            cases[fields[0]] = np.array(fields[1:],float),np.array(rows,float)
            rows = []
    return cases


def trials(file,n):
    with file.open() as stream:
        for line in stream:
            name,ell,h,order = line.split()
            h,order = float(h),int(order)
            data = np.loadtxt(stream,max_rows=(8+2*order)*n)
            old,mid,grad,tn,an = np.split(data,[3*n,6*n,8*n,(8+order)*n])
            yield name,Slab(n,float(ell),order),old,mid,grad,tn,an,h


def replay(data,results):
    name,s,old,mid,gradient,t,a,h = data
    n,w = s.n,s.w
    d = s.P@mid
    H = compliance(d,s.ell)
    B = 1/(1+h)
    k = G*B*h
    g = s.A@gradient
    force = B*(t+G*a)+k*g
    free = H/(1+H)*force/k-a/h
    V = (w@free)/(1+beta/k*(w@(H/(1+H))))
    Y = (24/s.ell)*(1+3*d)/(1-d)**3*((force-beta*V)/(1+H))**2/(2*G)
    surface = s.mass+s.K@mid
    r = surface-s.P.T@(w*Y/s.Kf)
    projected = mid-np.clip(mid-r/s.mass,old,(1+old)/2)
    stats = np.array([rank[name][0] for rank in results])
    rows = np.vstack([rank[name][1] for rank in results])
    j = rows[:,0].astype(int)
    assert np.all(np.bincount(j)==6*n)
    mass = rows[:,1]
    check(mass,np.full_like(mass,1/(9*n*n)),1.e-15,0.)
    surface_error = max(abs(rows[:,2]/mass-surface[j]/s.mass[j]))
    row_error = max(abs(rows[:,3]/mass-r[j]/s.mass[j]))
    pg_error = max(abs(rows[:,4]-projected[j]))
    check([surface_error,row_error,pg_error],0.)
    min_surface = min(rows[:,2]/mass)
    if name in families:
        assert min_surface>0
    else:
        assert max(stats[:,6])<1.e-8
    check(stats[:,:2],V,1.e-13,0.)
    ep,change,work,power = stats[:,2:6].sum(axis=0)/2
    target = energy(2*mid-old,s.ell)
    check([ep,change,work,power],[target,target-energy(old,s.ell),s.Kf*r@(2*(mid-old)),beta*V*V])
    assert min(stats[:,5])>0. and max(stats[:,7])<1.e-14
    check(stats[:,8].sum(),2.)
    probe = 3*int((.5+1.5*s.ell)*n)+1
    at = j==probe
    flat = np.mean(rows[at,3]/mass[at])
    if name in families:
        assert np.all(d[(s.z>=1.5*s.ell)&(s.z<1.5*s.ell+1/n)]==0.)
        g0,g1 = gradient[2*(probe//3):][:2]
        flat_exact = 1-((160+k*g0-beta*V)**2+(k*g1)**2/5)/5.e5
        check(flat,flat_exact)
    return dict(ell=s.ell,n=n,case=name,ranks=len(results),V=V,min_surface=min_surface,
                min_row=min(rows[:,3]/mass),flat=flat,max_projected=max(stats[:,6]),
                surface_error=surface_error,row_error=row_error,projected_error=pg_error,
                endpoint_error=ep-target,work=work,power_error=power-beta*V*V,
                min_rank_power=min(stats[:,5]),foot_error=max(stats[:,7]))


def main(root,folder,mode):
    rows = []
    keys = [(.25,32),(.25,64),(.125,32),(.125,64)] if mode=="slab" else [(.25,32),(.25,64)]
    for ell,n in keys:
        name = f"{mode}-{ell}-{n}"
        for ranks in (1,2):
            results = [read(root/f"{name}-{ranks}/output/thin-{j}.txt") for j in range(ranks)]
            for data in trials(root/(name+".txt"),n):
                rows.append(replay(data,results))
    save(folder,mode+"_replay",rows)


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
