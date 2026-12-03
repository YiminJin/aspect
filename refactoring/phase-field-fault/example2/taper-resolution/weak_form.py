"""Independent volume and face integration on a nonconstant physical taper cell."""
import sys
import numpy as np
from margins import ROOT, WORK, table
from archive import directory
from backfill import phase
sys.path.insert(0,str(ROOT/'benchmarks/granite_fault_growth'))
from check_fracture_rows import Cell

def reference(folder,h=.03125):
    old,new=phase(folder,0),phase(folder,1)
    alpha=2*.0625**2
    kf=60000.
    def state(x,y):
        key=(x,y,h,h)
        cell=Cell('',np.array([x,y]),np.array([x+h,y+h]),np.arange(9),0)
        return cell,.5*(old[key]+new[key])
    c,b=state(1.0625,.34375)
    q,w=np.polynomial.legendre.leggauss(7)
    q,w=(1+q)/2,w/2
    points=c.lo+h*np.array(np.meshgrid(q,q)).reshape(2,-1).T
    _,grads=c.shape(points)
    volume=sum(g.T@(np.outer(w,w).ravel()*(g@b)) for g in grads)*alpha*h*h
    face=np.zeros(9)
    for d in range(2):
        for sign in (-1,1):
            pos=c.lo.copy()
            pos[d]+=sign*h
            other,e=state(*pos)
            points=np.tile(c.lo,(len(q),1))
            points[:,d]+=h*(sign>0)
            points[:,1-d]+=h*q
            v,g=c.shape(points)
            u,f=other.shape(points)
            jump=v@b-u@e
            flux=.5*alpha*sign*(g[d]@b+f[d]@e)
            penalty=10.*9*alpha/h
            face+=h*(v.T@(w*(penalty*jump-flux))-.5*alpha*sign*g[d].T@(w*jump))
    return kf*volume,kf*face

def check(folder=WORK/'history-early/output',h=.03125):
    volume,face=reference(folder,h)
    raw=[r for f in folder.glob('margin-1-r*.csv') for r in table(f)
         if float(r['x0'])==1.0625 and float(r['y0'])==.34375]
    raw.sort(key=lambda r:int(r['j']))
    assert len(raw)==9
    v=max(abs(volume-np.array([float(r['volume']) for r in raw])))
    f=max(abs(face-np.array([float(r['faces']) for r in raw])))
    assert max(v,f)<5e-11 and min(max(abs(volume)),max(abs(face)))>1.
    return dict(max_volume_J_m=max(abs(volume)),max_face_J_m=max(abs(face)),
                max_volume_error_J_m=v,max_face_error_J_m=f)

if __name__=='__main__':
    print(check() if (WORK/'history-early/output/margin-1-r0.csv').is_file() else reference(directory(1)))
