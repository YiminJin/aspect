"""Independent Q2 gradient matrices, material returns and constrained Q2/Q1 rows."""
from pathlib import Path
import sys
import numpy as np
from scipy.sparse import coo_matrix
from geometry import L,B,nodes,gamma,indices,panels,events,normal,gauss,gradients

sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"nonuniform-normal-cuts"))
from reference import signed,advance,G,H,prestress,fraction as F

C = F*(2*B)/G
path = np.array([0,.00145,.00199,.00212,.00222,.00226,.00221,.0011,-.0002,
                 -.0017,-.00212,-.00221,-.00216])


def profile(s,field):
    if field=="smooth":
        return .82+.16*np.cos(12*s)+.09*np.sin(9*s)
    if field=="front":
        return (.55+.45*np.tanh((s-.001)/.025))*(.96+.06*np.cos(12*s))
    return np.ones_like(s)


def trial_fields(band,field):
    xy = nodes(band)
    s,r = ((xy-band.origin)@band.frame.T).T
    z = np.outer(r*profile(s,field),band.frame[0]).ravel()
    x,y = np.meshgrid(np.arange(band.n+1),np.arange(band.ny+1))
    trial = np.r_[z,.04*(x+2*y).ravel()/band.n]
    direction = np.sin(1+.73*np.arange(len(trial)))*np.r_[np.full(len(z),.0001),np.full(x.size,.0003)]
    fixed = np.zeros(len(trial),dtype=bool)
    fixed[:len(z)] = np.any((xy==0.)|(xy==[1.,band.ny/band.n]),axis=1).repeat(2)
    fixed[len(z)] = True
    trial[fixed] = direction[fixed] = 0.
    return trial,direction,fixed


def intact(band,field):
    """Complete-cell bilinear forms in Cartesian coordinates, lifted by explicit indices."""
    trial,direction,fixed = trial_fields(band,field)
    n,ny = band.n,band.ny
    x,w = gauss(4)
    X,Y = np.meshgrid(x,x)
    gx,gy = gradients(band,np.zeros(X.size,int),np.column_stack([X.ravel(),Y.ravel()])/n)
    press = np.column_stack([(1-X.ravel())*(1-Y.ravel()),X.ravel()*(1-Y.ravel()),
                             (1-X.ravel())*Y.ravel(),X.ravel()*Y.ravel()])
    null = np.zeros_like(gx)
    xx,yy = np.c_[gx,null],np.c_[null,gy]
    shear,div = np.c_[gy,gx],xx+yy
    area = np.outer(w,w).ravel()/n**2
    mass = lambda a,b:a.T@(area[:,None]*b)
    stiffness = 2*(mass(xx,xx)+mass(yy,yy)-mass(div,div)/3)+mass(shear,shear)
    pv = -mass(press,div)
    cells = np.arange(n*ny)
    v = indices(band,cells)
    ids = np.column_stack([2*v,2*v+1])
    pressure = (cells%n+cells//n*(n+1))[:,None]+[0,1,n+1,n+2]+2*len(nodes(band))

    def assemble(u):
        z = u[ids]
        ztest = z@stiffness.T
        ptest = u[pressure]@pv
        vtest = z@pv.T
        def accumulate(id,val):
            out = np.bincount(id.ravel(),val.ravel(),minlength=len(u))
            out[fixed] = 0.
            return out
        return accumulate(ids,ztest),accumulate(ids,ptest)+accumulate(pressure,vtest)
    # Constant prestress integrates to zero on free rows.
    elastic, mixed = assemble(trial)
    a,b = assemble(direction)
    return elastic,mixed,a+b


class Integration:
    """Normal integral A and bilinear actions from independently generated physical points."""
    def __init__(self,band,field,s,ds):
        self.s,self.ds = s,ds
        ray,cell,xy,dr = normal(band,s)
        self.ray,self.dr = ray,dr
        shape,direction,fixed = trial_fields(band,field)
        self.columns = len(shape)
        # Sparse Q2 evaluation avoids a dense point by DoF array.
        def evaluate():
            for block in np.array_split(np.arange(len(cell)),(len(cell)+19999)//20000):
                c = cell[block]
                ids = indices(band,c)
                dofs = np.c_[2*ids,2*ids+1]
                values = gamma(band,c,xy[block])
                yield coo_matrix((values.ravel(),(np.repeat(np.arange(len(block)),18),dofs.ravel())),
                                 shape=(len(block),len(shape))).tocsr()
        from scipy.sparse import vstack
        test = vstack(list(evaluate()),format="csr")
        self.local = test@shape
        self.integral = coo_matrix((dr,(ray,np.arange(len(ray)))),shape=(len(s),len(ray))).tocsr()
        self.g = F*(self.integral@self.local)
        self.direction = F*(self.integral@(test@direction))
        a = (self.integral@test).tocsr()
        self.transpose = a.T.tocsr()
        self.transpose.data *= np.repeat(~fixed,np.diff(self.transpose.indptr))
        self.bilinear = []
        for u in (shape,direction):
            value = test.T@(ds[ray]*dr*F*(test@u))
            value[fixed] = 0.
            self.bilinear.append(value)
        self.first = ds@self.g/F
        self.second = (ds[ray]*dr)@(self.local**2)

    def force(self,f):
        return F/G*(self.transpose@(f*self.ds))

    def energy(self,lam,end_force):
        # Expand the two squares after eliminating the native shear.
        initial = prestress**2*(1+H)/(2*G)*4*L*B
        return (initial+prestress*lam*self.first+G/2*(1-F)*lam**2*self.second
                +C/2*(self.ds@end_force**2))


def build(band,field,count,order,limit=0):
    bounds = np.linspace(-L,L,count+1) if count else events(band)
    if limit:
        widths = np.ceil(np.diff(bounds)/limit).astype(int)
        parts = [np.linspace(a,b,k,endpoint=False) for a,b,k in zip(bounds,bounds[1:],widths)]
        bounds = np.concatenate([*parts,bounds[-1:]])
    return Integration(band,field,*panels(bounds,order))


def material(s,g,variation,sub,driver=None):
    """Local passive or active histories. The only possible input from a
    separate station set is its interpolated midpoint age and variation.
    Use monotone log-speed bisection from the independent Stage 12 reference.
    """
    h = .0025/sub
    theta = 1+.4*np.sin(10*np.pi*(s+L)/(2*L))
    d = np.zeros_like(s)
    slip,travel = np.zeros_like(s),np.zeros_like(s)
    for left,right in zip(path,path[1:]):
        stage = (right-left)/(2*sub)
        for j in range(sub):
            start = d
            b = (start+stage*g)/h
            if driver is None:
                v,f = signed(b,theta,h,C/h)
                T = advance(v,theta,h)
            else:
                old = next(driver)
                T = np.interp(s,old["s"],old["T"])
                v,f = signed(b,T,0.,C/h)
            scale = 2.e-6*np.exp(-(.75+.01*np.log(T))/.0137)
            norm = np.hypot(scale,v)
            rv = 959000/norm+4203173.4
            rt = 700000*v/norm/T
            if driver is None:
                x = h*abs(v)*1.e6
                # v A_v, avoiding a difference quotient across a reversal.
                change = (theta*(1-x)+h)*np.exp(-x)-T
                av = np.divide(change,v,out=np.zeros_like(v),where=v!=0)
                dv = variation/(h+C*(rv+rt*av))
                dT = av*dv
            else:
                dT = np.interp(s,old["s"],old["dT"])
                dv = (variation-C*rt*dT)/(h+C*rv)
            df = rv*dv+rt*dT
            d = start+2*(stage*g-h*v)
            slip = slip+2*h*v
            travel = travel+2*h*abs(v)
            theta = advance(v,theta,2*h)
            yield dict(s=s,T=T,dT=dT,v=v,f=f,d=d,dv=dv,df=df,slip=slip,travel=travel,theta=theta,
                       half=stage,lam=left+(2*j+1)*stage,save=(j+1==sub))


def histories(integration,sub,stations=None):
    driver = None if stations is None else material(stations.s,stations.g,stations.direction,sub)
    m = integration
    h = .0025/sub
    work = 0.
    absolute = np.zeros_like(m.local)
    previous = 0.
    records = []
    for a in material(m.s,m.g,m.direction,sub,driver):
        work += 2*h*(m.ds@(a["f"]*a["v"]))
        increment = (a["d"]-previous)/C
        absolute += abs(F*(2*a["half"]*m.local-increment[m.ray]/G))
        previous = a["d"]
        if a["save"]:
            column = m.force(a["f"])
            records.append(dict(column=column,load=column-a["lam"]*m.bilinear[0],
                                tangent=m.force(a["df"])-m.bilinear[1],
                                native_abs=m.integral@absolute,
                                stored=m.energy(a["lam"]+a["half"],a["d"]/C),work=work,
                                **{k:a[k] for k in ("f","v","T","dv","df","d","theta","slip","travel")}))
    return {k:np.array([r[k] for r in records]) for k in records[0]}
