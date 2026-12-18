"""Run split integration on native histories and prescribed even controls."""
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import brentq

from archive import fields, History, archived, save, table, previous, case
from chart import ell,guide
from moments import grids, support, frame, values, cells

tags = ("t40","t44","u70","t34","t36","t38","t42")


def calculate(h):
    o = h.o
    samples = {tag:h.sample(tag) for tag in tags}
    old = {(r["tag"],int(r["side"])):r for r in table(previous/"data/centroid.csv")
           if r["name"]==h.name and r["order"]=="12"}
    rows = []
    for side in (1,-1):
        coarse = {}
        for order in (6,12):
            q,b = grids(o,side,order)
            for tag,(i,f,state) in samples.items():
                field = (state.d-h.prepared).reshape(o.shape)
                D = q.evaluate(field)
                r = dict(name=h.name,side=side,tag=tag,step=i,fraction=f,us=state.time*1.e6,
                         **q.split(D,q.evaluate(field,True)),**b.whole(b.evaluate(field)),
                         support_bound_mm=support(o,field,side)*1000)
                if order==6:
                    coarse[tag] = r
                    continue
                for key in ("y_mm","normal","even_y","window","odd","curvature","physical_y"):
                    r["err_"+key] = abs(r[key]-coarse[tag][key])
                if (tag,side) in old:
                    ref = old[tag,side]
                    assert abs(r["y_mm"]-float(ref["mm"]))<1.e-5
                    assert abs(r["mass_mm2"]-float(ref["mass"])*1.e6)<1.e-6
                assert r["err_y_mm"]<1.e-5 and r["err_normal"]<1.e-5
                rows.append(r)
            del q,b
    if h.name=="3_p_0":
        r = rows[0]
        assert r["step"]==369
        for key,value in dict(mass_mm2=109.726029,y_mm=-4.155286,guide=.928717,
            window=-1.906057,curvature=-1.711521,odd=-1.466426,even_y=-2.680145,
            raw_even=-2.664518,raw_odd=-1.490768,equal_y=-.556640,equal_guide=.935287,
            offset=-1.491927).items():
            assert abs(r[key]-value)<5.1e-7,(key,r[key])
    return rows


def projected_slice(o,field,x,n=16384):
    """Cartesian profile of the even control. Invert x at each sampled y."""
    y = np.linspace(-3*ell,3*ell,n+1)
    xi = np.full_like(y,x)
    for _ in range(8):
        Y,p,g,k = frame(o,xi)
        xi -= (xi-p*(y-Y)-x)/(g*g*(1-k*g*(y-Y)))
    Y,p,g,k = frame(o,xi)
    assert max(abs(xi-p*(y-Y)-x))<1.e-14
    z = g*(y-Y)
    i,j = cells(o.y,z),cells(o.x,xi)
    f = np.einsum("ij,ijk,ik->i",values((z-o.y.edges[i])/o.y.h).T,field[i,j],
                  values((xi-o.x.edges[j])/o.x.h).T)
    return y,xi,z,f


def control_interval(o,field,side):
    # Each crossing is bracketed independently. Limit a jump by bisection.
    x = side*2.25*ell
    y,_,_,f = projected_slice(o,field,x)
    indices = np.flatnonzero(np.diff(f>=.020))
    assert len(indices)==2
    def residual(t):
        xi = o.chart.foot(x,t)
        Y,p,g,k = frame(o,xi)
        z = g*(t-Y)
        i,j = cells(o.y,z),cells(o.x,xi)
        return values((z-o.y.edges[i])/o.y.h)@field[i,j]@values((xi-o.x.edges[j])/o.x.h)-.020
    return [1000*brentq(residual,y[i],y[i+1],xtol=1.e-15) for i in indices]


def project(data,key):
    d = np.asarray(data[key+"_40"]-data[key+"_0"],float)
    d = np.concatenate((d[:,::-1,:,::-1],d),axis=1)
    return np.concatenate((d[::-1,:,::-1],d),axis=0)


def controls():
    data = np.load(fields)
    keys = [k[:-3] for k in data.files if k.endswith("_40") and "-6-4-0" in k]
    assert len(keys)==6
    rows = []
    for grid in ("3","4","4s"):
        chosen = [k for k in keys if k.startswith(grid[0]+("-2-" if grid=="4s" else "-0-"))]
        for bend in ("p","m","f"):
            o = case(grid+"_"+bend+"_0").plane()
            for side in (1,-1):
                coarse = {}
                for order in (6,12):
                    q,b = grids(o,side,order,True)
                    for key in chosen+(["uniform"] if grid=="3" else []):
                        if key=="uniform":
                            def profile(z):
                                return .08*np.maximum(0.,1-(z/(1.5*ell))**2)**4
                            D,R,T = profile(q.z),profile(-q.z),profile(b.z)
                            low,high = "",""
                        else:
                            d = project(data,key)
                            assert d.shape==o.shape
                            support(o,d,side,True)
                            D,R,T = q.evaluate(d),q.evaluate(d,True),b.evaluate(d)
                            low,high = control_interval(o,d,side) if order==12 else ("","")
                        r = dict(source=key,bend=bend,side=side,**q.split(D,R),**b.whole(T),
                                 low_mm=low,high_mm=high)
                        assert max(abs(r[k]) for k in ("odd","normal","raw_odd"))<1.e-10
                        if bend=="f":
                            assert abs(r["y_mm"])<1.e-10
                        if order==6:
                            coarse[key] = r
                            continue
                        r["error"] = max(abs(r[k]-coarse[key][k]) for k in
                                         ("y_mm","guide","window","curvature","physical_y","normal"))
                        assert r["error"]<1.e-5
                        rows.append(r)
                    del q,b
    r, = [r for r in rows if r["source"]=="3-0-6-82-64-6-4-0" and r["side"]==1 and r["bend"]=="p"]
    for k,v in dict(equal_y=.94976,physical_y=-.77708,y_mm=-2.48178,guide=.94651,
                    window=-1.71777,curvature=-1.71052,low_mm=-48.6023,high_mm=43.1315).items():
        assert abs(r[k]-v)<(5.1e-5 if k.endswith("_mm") and k!="y_mm" else 5.1e-6),(k,r[k])
    return rows


if __name__=="__main__":
    root = Path(sys.argv[1])
    for n in sys.argv[2:]:
        if n=="controls":
            save(root/"data/controls.csv",controls())
            continue
        for name in archived if n=="archive" else [n]:
            rows = calculate(History(root,name))
            save(root/"data"/("parts-"+name+".csv"),rows)
            print(name,rows[0]["y_mm"],rows[0]["normal"],flush=True)
