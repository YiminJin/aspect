"""Two independent constructions on [0,1] x [0,ny/N], in metres."""
from dataclasses import dataclass
from functools import lru_cache
import numpy as np

L, B = .375, .0625


@lru_cache(None)
def gauss(order):
    x, w = np.polynomial.legendre.leggauss(order)
    return (x+1)/2, w/2


@dataclass(frozen=True)
class Band:
    n: int
    angle: float
    shift: int = 0
    rectangle: bool = False

    @property
    def ny(self):
        return self.n//2 if self.rectangle else self.n

    @property
    def origin(self):
        return np.array([.5, .5*self.ny/self.n])+np.array([.37,-.259])*self.shift/self.n

    @property
    def frame(self):
        a = np.deg2rad(self.angle)
        return np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])

    @property
    def name(self):
        return f"N{self.n}-a{self.angle:.9g}-s{self.shift}" + ("-box" if self.rectangle else "")


def polygons(band):
    """Clip the original Cartesian squares to four physical half planes."""
    n = band.n
    T, N = band.frame
    center = band.origin
    for j in range(band.ny):
        for i in range(n):
            poly = np.array([[i,j],[i+1,j],[i+1,j+1],[i,j+1]])/n
            for axis, bound in [(N,B),(-N,B),(T,L),(-T,L)]:
                d = (poly-center)@axis-bound
                d[abs(d)<5.e-15] = 0.
                if d.min()>=0:
                    poly = []
                    break
                if d.max()<=0:
                    continue
                result = []
                for k,p in enumerate(poly):
                    if d[k-1]*d[k]<0:
                        result.append((d[k-1]*p-d[k]*poly[k-1])/(d[k-1]-d[k]))
                    if d[k]<=0:
                        result.append(p)
                poly = np.array(result)
            if len(poly)>=3:
                yield j*n+i,poly


def triangles(band, order):
    cells, vertices = [], []
    for cell, poly in polygons(band):
        for k in range(2,len(poly)):
            vertices.append(poly[[0,k-1,k]])
            cells.append(cell)
    a,b,c = np.moveaxis(np.asarray(vertices),1,0)
    u,v = b-a,c-a
    determinant = u[:,0]*v[:,1]-u[:,1]*v[:,0]
    assert np.all(determinant>0.)
    g,w = gauss(order)
    r,t = np.meshgrid(g,g)
    x = a[:,None,:] + r.reshape(-1,1)*u[:,None,:] + ((1-r)*t).reshape(-1,1)*v[:,None,:]
    area = determinant[:,None]*(np.outer(w,w)*(1-r)).ravel()
    return np.repeat(cells,order**2),x.reshape(-1,2),area.ravel()


def events(band):
    """Direct projections of grid vertices and intersections with long sides."""
    T,N = band.frame
    n = band.n
    grid = np.arange(n+1)/n
    xy = np.stack(np.meshgrid(grid,np.arange(band.ny+1)/n),axis=-1).reshape(-1,2)
    s,r = ((xy-band.origin)@band.frame.T).T
    projection = [s[abs(r)<=B+1.e-14]]
    for d in range(2):
        if abs(T[d])>1.e-15:
            for side in (-B,B):
                projection.append((grid-band.origin[d]-side*N[d])/T[d])
    z = np.sort(np.concatenate(projection))
    z = z[(z>-L+1.e-14)&(z<L-1.e-14)]
    return np.r_[-L,z[np.r_[True,np.diff(z)>1.e-14]],L]


def panels(breaks, order):
    x,w = gauss(order)
    width = np.diff(breaks)[:,None]
    return (breaks[:-1,None]+x*width).ravel(), (w*width).ravel()


def normal(band, s, order=4):
    """Split each normal at grid faces, discarding only coincident endpoints."""
    T,N = band.frame
    z = band.origin+s[:,None]*T
    grid = np.arange(1,band.n)/band.n
    r = [(grid-z[:,k,None])/N[k] for k in range(2) if abs(N[k])>1.e-15]
    edges = np.sort(np.column_stack([np.full(len(s),-B),*r,np.full(len(s),B)]),axis=1)
    edges = np.clip(edges,-B,B)
    lengths = np.diff(edges,axis=1)
    ray,col = np.where(lengths>1.e-14)
    a,b = edges[ray,col],lengths[ray,col]
    x,w = gauss(order)
    r = (a[:,None]+b[:,None]*x).ravel()
    dr = (b[:,None]*w).ravel()
    ray = np.repeat(ray,order)
    xy = z[ray]+r[:,None]*N
    cell = np.floor(xy*band.n).astype(int)@np.array([1,band.n])
    return ray,cell,xy,dr


def basis(x):
    return np.stack(((1-x)*(1-2*x),4*x*(1-x),x*(2*x-1)),axis=1),np.stack(
        (4*x-3,4-8*x,4*x-1),axis=1)


def nodes(band):
    x,y = np.meshgrid(np.arange(2*band.n+1),np.arange(2*band.ny+1))
    return np.column_stack([x.ravel(),y.ravel()])/(2*band.n)


def indices(band,cell):
    # Two Cartesian components, each with local order x fastest.
    n = band.n
    i,j = np.meshgrid(np.arange(3),np.arange(3))
    p = 2*(cell%n+(cell//n)*(2*n+1))
    return p[:,None]+(i+(2*n+1)*j).ravel()


def gradients(band,cell,xy):
    local = xy*band.n-np.column_stack([cell%band.n,cell//band.n])
    assert local.min()>-1.e-11 and local.max()<1+1.e-11
    X,dX = basis(local[:,0])
    Y,dY = basis(local[:,1])
    return tuple((a[:,:,None]*b[:,None,:]*band.n).reshape(-1,9) for a,b in [(Y,dX),(dY,X)])


def gamma(band,cell,xy):
    # Equivalent trigonometric form, independent of tensor contractions.
    gx,gy = gradients(band,cell,xy)
    a = 2*np.deg2rad(band.angle)
    return np.column_stack([np.cos(a)*gy-np.sin(a)*gx,np.cos(a)*gx+np.sin(a)*gy])


def scatter(band,local):
    ids = indices(band,np.arange(len(local)))
    return np.stack([np.bincount(ids.ravel(),part.ravel()) for part in np.hsplit(local,2)],axis=1)


def rows(band,cell,columns,weights):
    return np.stack([np.bincount(cell,weights*v,minlength=band.n*band.ny)
                     for v in columns.T],axis=1)


def patch(band,cell,xy,area):
    s = (xy-band.origin)@band.frame[0]/L
    action = gamma(band,cell,xy)
    ids = indices(band,cell)
    x,y = nodes(band).T
    values = np.array([np.sin(5*x+2*y)+x*y,np.cos(8*y-3*x)-x*x])
    strain = np.sum(action*np.concatenate([v[ids] for v in values],axis=1),axis=1)
    G = 80.e9/3
    H = 2*G*6.e4/(85.e6)**2*.25*1.25/.75**2
    return np.stack([rows(band,cell,action,area*load) for load in
                     (1+.5*s-.2*s**2,H/(1+H)*strain)])


def operator_check(band):
    reference = patch(band,*triangles(band,6))
    exact = np.array([scatter(band,f) for f in reference])
    knots = events(band)
    for mode in (3*band.n//4,len(knots)-1,0):
        s,ds = panels(knots if not mode else np.linspace(-L,L,mode+1),4)
        k,cell,xy,dr = normal(band,s)
        loads = patch(band,cell,xy,ds[k]*dr)
        norm = [np.linalg.norm(scatter(band,b)-a)/np.linalg.norm(a) for a,b in zip(exact,loads)]
        print(band,len(s),len(k),*norm,flush=True)
        if not mode:
            assert max(norm)<1.e-11


if __name__=="__main__":
    for b in (Band(16,30),Band(16,0,1),Band(64,30),Band(64,0)):
        operator_check(b)
