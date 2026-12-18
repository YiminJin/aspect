"""Paired instantaneous drive and weak phase balance at native material feet."""
import sys
from pathlib import Path
import numpy as np

from archive import History, archived, save
from chart import G, ell, magnitude, density, peak
from moments import cells, values, panels, interfaces, frame
from sections19 import station
from physical import recover

markers = (2.,2.25,2.4,2.5)
times = (34,36,38,40,42,44)
offsets = (.25,.50,.75,1.25,1.75)


def shape(t,h):
    return (np.array([(1-t)*(1-2*t),4*t*(1-t),t*(2*t-1)]).T,
            np.array([4*t-3,4-8*t,4*t-1]).T/h)


class Points:
    """Independent tensor Q2 gradients at (station, z), without interpolating f."""
    def __init__(self,o,label,z,xi=None,trace=0):
        self.o,self.label = o,label
        if xi is None:
            xi = o.x.x[label]
        Y,p,g,k = frame(o,xi)
        rho = o.chart.ordinate(xi,Y+z/g)
        self.m = o.chart.at(xi,rho)
        assert max(abs(self.m.z-z))<1.e-14
        # On a horizontal DG face select matched limits. Change only
        # the element index, never the evaluation coordinate.
        i,j = cells(o.y,rho+np.sign(z)*trace*1.e-14),cells(o.x,xi)
        self.i,self.j = i,j
        a,b = (rho-o.y.edges[i])/o.y.h,(xi-o.x.edges[j])/o.x.h
        self.normal,self.strike = values(a).T,values(b).T
        self.r,self.dr = shape(a,o.y.h)
        self.s,self.ds = shape(b,o.x.h)

    def phase(self,d):
        cells = np.asarray(d,float).reshape(self.o.shape)[self.i,self.j]
        return np.einsum("ij,ijk,ik->i",self.normal,cells,self.strike)

    def evaluate(self,state,resistance=None):
        o,m = self.o,self.m
        u = np.pad(np.asarray(state.u[:o.nu],float).reshape(2,2*o.ny-1,2*o.nx-1),
                   ((0,0),(1,1),(1,1)))
        indices = np.arange(3)
        local = u[:,2*self.i[:,None,None]+indices[:,None],2*self.j[:,None,None]+indices]
        du = np.einsum("ij,cijk,ik->ci",self.r,local,self.ds)
        dv = np.einsum("ij,cijk,ik->ci",self.dr,local,self.s)/m.yr
        dx = (du-m.yx*dv)/m.base
        dy = dv+m.p*dx
        shear = m.cos2*(dy[0]+dx[1]+state.shear/G)
        normal = m.sin2*(dy[1]-dx[0])
        d = self.phase(state.d)
        H = magnitude*d*(1+d)/(1-d)**2
        W = magnitude*(1+3*d)/(2*G*(1-d)**3*(1+H)**2)
        R = m.J**-2
        if resistance is None:
            resistance = state.f[self.label]
        E = G*(shear+normal)-R*resistance
        return dict(shear=shear,normal=normal,d=d,W=W,E=E,R=R,drive=W*E**2/density,
                    A=H/(1+H)*E/G)


def product(f,l,u):
    def difference(key):
        return l[key]-u[key]
    total = difference("drive")
    parts = dict(W=(l["E"]**2+u["E"]**2)*difference("W")/(2*density))
    common = (l["W"]+u["W"])*(l["E"]+u["E"])/(2*density)
    for k in ("shear","normal"):
        parts[k] = common*G*difference(k)
    parts["resistance"] = -common*f*difference("R")
    assert peak(sum(parts.values())-total)<5.e-13
    return dict(lower=l["drive"],upper=u["drive"],delta=total,**parts)


def rows(o,s,previous):
    """Uncontracted SIP action. Keep the two consistency terms distinct."""
    d = s.d
    fields = recover(o,s)
    factor = 2*density*ell**2
    terms = dict(mass=o.mass,gradient=factor*sum(D.T@(o.w*(D@d)) for D in o.grad))
    for axis,(jump,flux,w,penalty) in zip(("xi","rho"),o.faces):
        terms[axis+"_flux"] = -factor*(jump.T@(w*(flux@d)))
        terms[axis+"_adjoint"] = -factor*(flux.T@(w*(jump@d)))
        terms[axis+"_penalty"] = factor*(jump.T@(w*(penalty*(jump@d))))
    phi = o.N@d
    # Reconstruct the driving field directly using E, separately from tau.
    H = magnitude*phi*(1+phi)/(1-phi)**2
    E = G*fields["Z"].astype(np.longdouble)-s.f[o.station]*o.R
    W = magnitude*(1+3*phi)/(2*G*(1-phi)**3*(1+H)**2)
    terms["driving"] = -(o.N.T@(o.w*W*E**2))
    result = sum(terms.values())
    ratio = o.violation(d,previous.d,result)
    error = peak((result-fields["phase"])/o.tol)
    assert ratio<1 and error<.001,(ratio,error)
    return terms,result,ratio,error,fields


def paired(o,label,order):
    """Panel averages and explicit point probes at the same distances."""
    xi = o.x.x[label]
    probe = ell*np.array(offsets)
    z = np.sort(np.r_[abs(interfaces(o,xi)),0.,probe])
    row,a,w = panels(z[z<=probe[-1]][None,:],order)
    a = np.r_[a,probe,probe]
    trace = np.r_[np.zeros(len(w)),-np.ones(len(probe)),np.ones(len(probe))]
    return a,w,[Points(o,np.full(len(a),label),sign*a,trace=trace) for sign in (-1,1)]


def audit(h,order=12):
    o = h.o
    feet = [(side,x,station(o,side,x)) for side in (1,-1) for x in markers]
    rules = {label:paired(o,label,order) for side,x,label in feet}
    records,weak,selected = [],[],[]
    # Check off-grid gradients at actual quadrature points too.
    indices = np.flatnonzero(np.isin(o.station,list(rules)))
    check = Points(o,o.station[indices],o.metric.z[indices])
    for us in times:
        i,_,end = h.sample("t"+str(us))
        mid = h.read(i)[0]
        previous = h.read(i-1)[1]
        for stage,s in (("m",mid),("e",end)):
            terms,residual,ratio,error,fields = rows(o,s,previous)
            trial = check.evaluate(s)
            err_Z = peak(trial["shear"]+trial["normal"]-fields["Z"][indices])
            err_A = peak(trial["A"]-fields["A"][indices])
            assert max(err_Z,err_A)<1.e-14
            key = dict(name=h.name,end_us=us,stage=stage,time_us=s.time*1.e6)
            moving = s.d>previous.d
            weak.append(dict(**key,ratio=ratio,row_error_tol=error,err_Z=err_Z,err_A=err_A,
                free=moving.sum(),bound=(~moving&o.allowed).sum(),
                free_ratio=peak((residual/o.tol)[moving]),
                min_bound=min((residual/o.tol)[~moving&o.allowed])))
            for side,x,label in feet:
                z,w,points = rules[label]
                l,u = [p.evaluate(s) for p in points]
                f = s.f[label]
                split = product(f,l,u)
                identity = dict(**key,side=side,x=x,xi=o.x.x[label]/ell,f_MPa=f/1.e6)
                for suffix,p,field in zip(("l","u"),points,(l,u)):
                    split["d_"+suffix] = field["d"]
                    split["dd_"+suffix] = p.phase(s.d-previous.d)
                    split["E_"+suffix] = field["E"]/1.e6
                    split["A_"+suffix] = field["A"]
                    split["live_"+suffix] = (field["d"]>0).astype(float)
                    split["moving_"+suffix] = (split["dd_"+suffix]>0).astype(float)
                for j,dist in enumerate(offsets):
                    subset = z[:len(w)]<dist*ell
                    def mean(v):
                        return w[subset]@v[:len(w)][subset]/(dist*ell)
                    inside,outside = j-2*len(offsets),j-len(offsets)
                    modes = [("mean",None),("point",inside)]
                    if any(p.i[inside]!=p.i[outside] for p in points):
                        modes.append(("outer",outside))
                    for mode,index in modes:
                        records.append(dict(**identity,z=dist,mode=mode,
                            **{k:mean(v) if mode=="mean" else v[index] for k,v in split.items()}))
                    # A point involves nine tests. Retain all of them for the
                    # representative middle foot, both halves, both sides of z.
                    if x==2.25 and dist in (.5,1.75) and (us in (34,40,44)):
                        for sign,p in zip((-1,1),points):
                            cell = (p.i[inside]*o.nx+p.j[inside])*9
                            for r in range(cell,cell+9):
                                selected.append(dict(**identity,z=sign*dist,row=r,
                                    d=s.d[r],dd=s.d[r]-previous.d[r],moving=int(moving[r]),
                                    **{k:v[r] for k,v in terms.items()},residual=residual[r],tol=o.tol[r]))
            previous = s
    if h.name=="3_p_0":
        r, = [r for r in records if r["side"]==1 and r["x"]==2.25 and r["end_us"]==40
              and r["stage"]=="e" and r["mode"]=="mean" and r["z"]==.5]
        for k,v in dict(xi=2.2542554,lower=.914075,upper=.897809,delta=.016266,
                        W=.001714,shear=.002496,normal=-.004172,resistance=.016227).items():
            assert abs(r[k]-v)<5.1e-7,(k,r[k])
        print(r,flush=True)
    return records,weak,selected


if __name__=="__main__":
    root = Path(sys.argv[1])
    for n in sys.argv[2:]:
        for name in archived if n=="archive" else [n]:
            for label,records in zip(("drive","balance","rows"),audit(History(root,name))):
                save(root/"data"/(label+"-"+name+".csv"),records)
            print(name,flush=True)
