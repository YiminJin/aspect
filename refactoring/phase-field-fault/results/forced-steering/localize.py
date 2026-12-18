"""Reintegrate accepted shear variations on native feet with refined normal rules."""
from collections import defaultdict
from pathlib import Path
import sys
import numpy as np
from scipy.sparse import csr_matrix
from history19c import History
from chart import G, ell, magnitude, save, table, peak, guide
from steering import projection
from calibrate import evaluate
from fronts import times
from moments import grids, support, limit, limits, panels, interfaces
from slices import marker, traces
from drive import Points
from sections19 import station


class Samples:
    """Preassemble physical Q2 gradients once for the repeated history integral."""
    def __init__(self,h,order):
        self.h = h
        o = h.o
        labels,z,w,self.groups = [],[],[],{}
        for side in (-1,1):
            for window in (False,True):
                xi = side*o.x.x/ell
                keep = np.flatnonzero((xi>1.50)&(xi<3.05))
                lo,hi = (-limit,limit)
                if window:
                    a,b = limits(o,o.x.x[keep],side)
                    keep,lo,hi = keep[b>a],a[b>a,None],b[b>a,None]
                edges = interfaces(o,o.x.x[keep])
                row,depth,weight = panels(np.clip(edges,lo,hi),order)
                self.groups[side,window] = slice(len(w),len(w)+len(weight))
                labels.extend(keep[row])
                z.extend(depth)
                w.extend(weight)
        self.w,self.z = np.array(w),np.array(z)
        p = self.points = Points(o,np.array(labels),self.z)
        m = p.m
        shape = np.arange(3)
        def matrix(row,col,test,stride,width,size):
            indices = ((row[:,None,None]*stride+shape[:,None])*width+col[:,None,None]*stride+shape)
            return csr_matrix((test.ravel(),indices.ravel(),9*np.arange(len(row)+1)),
                              shape=(len(row),size))
        # Phase DOFs are contiguous within each DG cell, unlike Q2 nodes.
        indices = 9*(p.i*o.nx+p.j)[:,None]+np.arange(9)
        N = p.normal[:,:,None]*p.strike[:,None,:]
        self.phase = csr_matrix((N.ravel(),indices.ravel(),9*np.arange(len(labels)+1)),
                                shape=(len(labels),len(o.base)))
        r = p.dr[:,:,None]*p.s[:,None,:]/m.yr[:,None,None]
        x = (p.r[:,:,None]*p.ds[:,None,:]-r*m.yx[:,None,None])/m.base[:,None,None]
        y = r+m.p[:,None,None]*x
        def gradient(test):
            return matrix(p.i,p.j,test,2,2*o.nx+1,o.full_nodes)[:,o.free]
        self.u = gradient(m.cos2[:,None,None]*y-m.sin2[:,None,None]*x)
        self.v = gradient(m.cos2[:,None,None]*x+m.sin2[:,None,None]*y)
        self.mode = projection(m)
        self.prepared = self.d(o.base)
        self.start = self.d(h.start.d)
        self.A = self.reconstruct(h.start)
        self.local = np.zeros_like(self.A)

    def d(self,d):
        return self.phase@np.asarray(d,float)

    def reconstruct(self,s):
        u,v = np.split(np.asarray(s.u[:self.h.o.nu],float),2)
        m = self.points.m
        Z = s.shear/G*m.cos2+self.h.spec.amplitude(s.time)/G*self.mode+self.u@u+self.v@v
        d = self.d(s.d)
        H = float(magnitude)*d*(1+d)/(1-d)**2
        return H/(1+H)*(Z-np.asarray(s.f,float)[self.points.label]/(G*m.J**2))

    def advance(self,mid,end):
        a,b,c = self.A,self.reconstruct(mid),self.reconstruct(end)
        self.first,self.second = abs(b-a),abs(c-b)
        self.local += self.first+self.second
        self.net = abs(c-a)
        self.A = c

    def observe(self,s,us,front):
        o,p = self.h.o,self.points
        phase = self.d(s.d)
        independent = evaluate(p,s,self.h.spec.amplitude(s.time))
        assert peak(independent["d"]-phase)<1.e-13
        assert peak(independent["A"]-self.A)<1.e-14
        step = self.first+self.second
        assert not np.any((phase==0)&((self.A!=0)|(self.local!=0)))
        for side in (-1,1):
            moving = side*(front[side,us]-.25)*ell
            markers = [(str(x),station(o,side,x)) for x in (2.,2.25,2.4,2.5)]
            markers.append(("moving",int(np.argmin(abs(o.x.x-moving)))))
            for window in (False,True):
                q = self.groups[side,window]
                label = p.label[q]
                xi = side*o.x.x/ell
                include = np.ones(o.ns,bool) if window else ((xi>=2)&(xi<=2.5))
                ds = o.ds*include
                z,y,J = self.z[q],p.m.y[q],p.m.J[q]
                def integral(v):
                    return np.bincount(label,weights=np.asarray(v,float),minlength=o.ns)
                station_data = {}
                if not window:
                    for k,j in markers:
                        bounds = marker(o,s,self.h.o.base,o.x.x[j],o.x.cell[j])
                        station_data[k] = (j,bounds["width"] or np.nan,bounds["center"],bounds["components"])
                recovered = integral(self.A[q]*self.w[q]/J)
                slip_error = np.nan if window else peak((recovered-s.slip)[include])
                for measure,factor in (("equal",1.),("area",J),("slip",1/J)):
                    w = self.w[q]*factor
                    def center(a,b):
                        return a*1.e3/b if b>0 else np.nan
                    fields = dict(prepared=phase-self.prepared,since28=phase-self.start,
                                  A=abs(self.A),cumulative=self.local,first=self.first,
                                  second=self.second,step=step,net=self.net)
                    for field,values in fields.items():
                        v = w*np.maximum(0.,values[q])
                        mass = integral(v)
                        normal,cart = integral(z*v),integral(y*v)
                        total = ds@mass
                        case = dict(side=side,us=us,domain="B" if window else "section",
                                    measure=measure,field=field)
                        yield "band",dict(**case,amount_mm2=1.e6*total,
                                  z_mm=center(ds@normal,total),y_mm=center(ds@cart,total),
                                  slip_error_m=slip_error)
                        if window or measure!="equal":
                            continue
                        inside = integral(v*(phase[q]>=.020))
                        for k,(j,width,C,count) in station_data.items():
                            offset = center(normal[j],mass[j])
                            active = mass[j]>0
                            yield "stations",dict(**case,marker=k,xi=o.x.x[j]/ell,
                                      requested=moving/ell if k=="moving" else side*float(k),
                                      guide_mm=guide(o.x.x[j],o.chart.alpha)[0]*1.e3,
                                      birth_us=s.birth[j]*1.e6,age_s=s.theta[j],slip_um=s.slip[j]*1.e6,
                                      amount_mm=1.e3*mass[j],z_mm=offset,y_mm=center(cart[j],mass[j]),
                                      components=count,center=C,width=width,relative=offset/width,
                                      inside=inside[j]/mass[j] if active else np.nan)


def phase_moments(h,order):
    o = h.o
    states = {t:h.sample(t) for t in times if t<=h.times[-1]+1.e-9}
    for side in (-1,1):
        window,section = list(grids(o,side,order))
        for us,s in states.items():
            for field,baseline in (("prepared",o.base),("since28",h.start.d)):
                if us==28 and field=="since28":
                    continue
                D = s.d-baseline
                if not D.any():
                    continue
                peak_z = support(o,D.reshape(o.shape),side)
                area = window.evaluate(D)
                both = section.evaluate(D)
                if not area.max()>0 or not both.max()>0:
                    continue
                parts = window.split(area,window.evaluate(D,True))
                whole = section.whole(both)
                yield dict(side=side,us=us,field=field,support=peak_z,**parts,**whole)


def measure(h):
    results = defaultdict(list)
    front = {(int(r["side"]),int(r["us"])):float(r["s020"])
             for r in table(h.root/"data"/f"trace-{h.tag}.csv")}
    rules = [Samples(h,order) for order in (8,16)]
    for i in range(1,len(h.paths)):
        mid,end = h.read(i)
        for rule in rules:
            rule.advance(mid,end)
        us = round(float(end.time*1.e6))
        if us not in times or abs(end.time*1.e6-us)>1.e-9:
            continue
        for (k,a),(label,b) in zip(*(r.observe(end,us,front) for r in rules),strict=True):
            assert k==label and a["field"]==b["field"]
            results[k].append(dict(name=h.tag,**b,err_y=abs(a["y_mm"]-b["y_mm"]),
                                   err_z=abs(a["z_mm"]-b["z_mm"])))
        for side in (-1,1):
            xi = side*(front[side,us]-.25)*ell
            for x in (2.,2.25,2.4,2.5,"moving"):
                foot = xi if x=="moving" else side*x*ell
                guide_y,p,_ = guide(foot,h.o.chart.alpha)
                for j in traces(h.o,foot):
                    for field,baseline in (("prepared",h.o.base),("since28",h.start.d)):
                        row = marker(h.o,end,baseline,foot,j)
                        height = 1000*guide_y+row["normal"]/np.hypot(1,p) if row["normal"]!="" else ""
                        results["feet"].append(dict(name=h.tag,side=side,us=us,marker=x,xi=foot/ell,
                                               field=field,y_mm=height,**row))
    for a,b in zip(phase_moments(h,6),phase_moments(h,12),strict=True):
        results["moments"].append(dict(name=h.tag,**b,error=max(abs(b[k]-a[k]) for k in
                                               ("normal","y_mm","physical_y","equal_y"))))
    for k,rows in results.items():
        save(h.root/"data"/f"{k}-{h.tag}.csv",rows)
    print(h.tag,len(results["band"]),len(results["stations"]),flush=True)


if __name__=="__main__":
    measure(History(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3])))
