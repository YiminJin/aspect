"""Independent quadratures and stress partition at native endpoints, before blending."""
import sys

import numpy as np
from numpy.polynomial.legendre import leggauss

from archives import loading, ell, keys, original, root, inputs, table
from gauges import Gauges, G, spacings, sites
from wall import displacement
from contrast import write


def traces(n, size, a, b):
    """Yield both closed-cell traces at a point or each positive-length overlap."""
    for i in range(n):
        l,r = max(a/size-i,0.),min(b/size-i,1.)
        if r > l or (a == b and r >= l-1.e-13):
            yield i,np.clip(l,0.,1.),np.clip(r,0.,1.)


def nodal(t):
    z = 2*t-1
    return np.array([z*(z-1)/2,1-z*z,z*(z+1)/2])


def independent_rows(o):
    """Split five-point strike means, one-sided values and integrated normal derivatives."""
    z,w = leggauss(5)
    strike = []
    other = []
    for a,b in sites.values():
        rows = []
        for i,l,r in traces(o.nx,o.x.h,a*ell,b*ell):
            row = np.zeros(2*o.nx+1)
            if b > a:
                scale = .5*(r-l)*o.x.h/((b-a)*ell)
                values = scale*(nodal(.5*(l+r+(r-l)*z))@w)
            else:
                values = nodal(l)
            row[2*i:2*i+3] = values
            rows.append(row)
        strike.append(sum(rows) if b > a else rows[0])
        other.append(sum(rows) if b > a else rows[-1])

    normal = []
    opposite = []
    derivative = []
    for h in spacings:
        upper = h*ell
        rows = []
        for i,l,r in traces(o.ny,o.y.h,upper,upper):
            row = np.zeros(2*o.ny+1)
            row[2*i:2*i+3] = nodal(l)
            rows.append(row)
        normal.append(rows[0])
        opposite.append(rows[-1])
        row = np.zeros_like(rows[0])
        for i,l,r in traces(o.ny,o.y.h,0.,upper):
            # z_local in [-1,1]. The physical derivative cancels the panel Jacobian.
            local = l+r+(r-l)*z-1
            row[2*i:2*i+3] += (r-l)*np.array([local-.5,-2*local,local+.5])@w
        derivative.append(row)
    return tuple(map(np.array,(strike,other,normal,opposite,derivative)))


def unit(o, gauges):
    zero = np.zeros(o.K.shape[0])
    assert not gauges.jumps(zero,0.,translation=.042).any()
    shear = -2.3e-3
    error = np.max(abs(gauges.jumps(zero,G*shear)-2*gauges.h[:,None]*shear))
    assert error < 1.e-17
    # Even strike, odd extension in r. Zero at exterior walls. Fill other blocks
    # with nonzero sentinels to expose wrong strides or pressure contamination.
    L,H = o.nx*o.x.h,o.ny*o.y.h
    s = np.linspace(0,L,2*o.nx+1)
    r = np.linspace(0,H,2*o.ny+1)
    u = np.full_like(zero,37.)
    x = (1-(s/L)**2)[None,:]
    y = (r*(1-r/H))[:,None]
    packed = (x*y)[1:-1,:-1].ravel()
    u[:packed.size] = packed
    measured = gauges.jumps(u,0.,translation=.004)
    means = np.array([1-(a*a+a*b+b*b)*(ell/L)**2/3 for a,b in sites.values()])
    exact = 2*np.outer(gauges.h*(1-gauges.h/H),means)
    error = np.max(abs(measured-exact))
    assert error < 1.e-15 and np.max(abs(measured+exact)) > .1
    return error


def phase_range(o, d, h, site):
    """Extrema over clipped DGQ2 line traces. Never interpolate between DG cells."""
    def bern(t):
        return np.array([(1-t)**2,2*t*(1-t),t*t])
    a,b = sites[site]
    values = []
    for i,y,_ in traces(o.ny,o.y.h,h*ell,h*ell):
        for j,l,r in traces(o.nx,o.x.h,a*ell,b*ell):
            c = bern(y)@d.reshape(o.shape)[i,j]
            values.extend([c@bern(l),c@bern(r)])
            quadratic = c[0]-2*c[1]+c[2]
            if quadratic:
                t = (c[0]-c[1])/quadratic
                if l < t < r:
                    values.append(c@bern(t))
    return min(values),max(values)


def endpoint(o, gauges, rows, state):
    along,normal = displacement(o,state)
    x,X,y,Y,integral = rows
    jump = gauges.jumps(state.u,state.shear)
    affine = 2*gauges.h[:,None]*(state.shear/G)
    direct = 2*y@along@x.T+affine
    via_gradient = 2*integral@(along+np.arange(len(along))[:,None]*o.y.h*.5*state.shear/G)@x.T
    defect = dict(quadrature=np.max(abs(jump-direct)),gradient=np.max(abs(jump-via_gradient)),
                  adjacent=max(np.max(abs(2*r@along@s.T+affine-direct)) for r in (y,Y) for s in (x,X)))

    # At native stations compare every complete normal panel with the original
    # stress and shear inventory. Keep the sign of the cross term in the sum.
    fields = loading.reconstruct(o,state)
    cross = (o.y.u@normal)@o.x.d.T
    grad = (o.y.d@along)@o.x.u.T+state.shear/G
    assert np.max(abs(grad+cross-fields["Z"].reshape(grad.shape))) < 1.e-15
    result = {}
    for h,row in zip(spacings,y):
        count = h*ell/o.y.h
        if abs(count-round(count)) > 1.e-12:
            continue
        n = 4*round(count)
        def through(v):
            return 2*o.dr[:n]@v.reshape(-1,o.ns)[:n]
        A = through(fields["A"])
        elastic = through(fields["t"])/G
        rotation = -through(cross)
        J = 2*(o.x.u@(row@along)+h*ell*state.shear/G)
        closure = np.max(abs(J-A-elastic-rotation))
        defect["partition"] = max(defect.get("partition",0.),closure)
        result[h] = dict(slip=state.slip,excluded=state.slip-A,inside=A,
                         elastic=elastic,cross=rotation,jump=J)
        if h == 4:
            defect["inventory"] = np.max(abs(state.slip-A))
    assert max(defect.values()) < 1.e-15, defect
    return defect,result


def verify(grid,model,markers,records):
    spec,path,_ = inputs(grid,model)
    o = spec.plane()
    gauges = Gauges(o)
    rows = independent_rows(o)
    meta = dict(grid=grid,model=model)
    errors = dict(manufactured=unit(o,gauges))
    cache = {}
    for trigger in ("internal","axis"):
        levels = [r for r in markers if r["model"] == model and r["trigger"] == trigger]
        assert [r["level"] for r in levels] == ["lo","hi"]
        samples = []
        for gate in levels:
            pair = []
            for j,clock in enumerate(("left","right")):
                step = int(gate["step"])+j
                if step not in cache:
                    state = loading.read(path/f"step{step:04d}.npz")[1]
                    defect,result = endpoint(o,gauges,rows,state)
                    for k,v in defect.items():
                        errors[k] = max(errors.get(k,0.),v)
                    cache[step] = state,result
                state,result = cache[step]
                assert state.time == float(gate[clock])
                pair.append((state.d,result))
            alpha = float(gate["alpha"])
            (d0,left),(d1,right) = pair
            samples.append({h:{k:v+alpha*(right[h][k]-v) for k,v in a.items()}
                            for h,a in left.items()})
            if trigger == "axis":
                d = d0+alpha*(d1-d0)
                for h in spacings:
                    for site in sites:
                        lo,hi = phase_range(o,d,h,site)
                        records["phase"].append(dict(**meta,level=gate["level"],h=h,site=site,
                                                      minimum=lo,maximum=hi))
        # Show individual nearby material stations, without moving the physical gauges.
        for h,values in samples[0].items():
            for x in (0.,1.5,2.25):
                i = int(np.searchsorted(o.s,x*ell))
                for j in range(max(0,i-1),i+1):
                    parts = {k:(samples[1][h][k][j]-v[j])*1.e6 for k,v in values.items()}
                    records["terms"].append(dict(**meta,trigger=trigger,h=h,site=x,j=j,
                                                 coordinate=o.s[j]/ell,**parts))
    records["checks"].append(dict(**meta,endpoints=len(cache),**errors))


if __name__ == "__main__":
    for grid in sys.argv[3:] or keys:
        markers = table(root/f"gates-{grid}.csv")
        records = {k:[] for k in ("phase","terms","checks")}
        for g,model in original:
            if g == grid:
                verify(grid,model,markers,records)
        for name,rows in records.items():
            write(root/f"{name}-{grid}.csv",rows)
        print(grid,records["checks"][0],flush=True)
