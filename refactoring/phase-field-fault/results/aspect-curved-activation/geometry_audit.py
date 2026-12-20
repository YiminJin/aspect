"""Independent full-state moment checks, including geometry rounding substitutions."""
import csv
import gzip
from functools import lru_cache
from pathlib import Path
from mpmath import mp
import numpy as np

from precise_rays import Chart, bits, selected, suspect, ray_grid, here
from activation_plane import ActivationPlane, moments, section_error
from windows import seed, root, prior, entry, read, Plane
from check_entry import table
from plane import G, magnitude, peak

# Native dump uses extended precision. Extract its exact integer ratio for MP.
def exact(x):
    a,b = x.as_integer_ratio()
    return mp.mpf(a)/b


def factors(a,b,h):
    return [b*b,2*a*b,a*a],[b*(b-a),4*a*b,a*(a-b)],[(a-3*b)/h,4*(b-a)/h,(3*a-b)/h]


class Oracle:
    def __init__(self,chart):
        self.chart = chart

    @lru_cache(None)
    def operator(self,key,mode=""):
        points = []
        for cell,span,u,U,v,V,hx,hy,co,si,w,R,lo,hi in self.chart.samples(key,mode):
            Px,Nx,dx = factors(u,U,hx)
            Py,Ny,dy = factors(v,V,hy)
            phase,du,dv = [],[],[]
            for j in range(3):
                for i in range(3):
                    phase.append(Py[j]*Px[i])
                    du.append(co*dy[j]*Nx[i]-si*Ny[j]*dx[i])
                    dv.append(co*Ny[j]*dx[i]+si*dy[j]*Nx[i])
            points.append((cell,phase,du,dv,co,w,R))
        return points

    def contract(self,key,coefficients,shear,mode=""):
        c,d = mp.zero,mp.zero
        m = exact(np.longdouble(magnitude))
        for cell,basis,du,dv,co,w,R in self.operator(key,mode):
            if cell not in coefficients:   # all nine coefficients exactly zero
                continue
            damage,x,y = coefficients[cell]
            phi = mp.fdot(basis,damage)
            H = m*phi*(1+phi)/(1-phi)**2
            Z = co*shear/mp.mpf(float(G))+mp.fdot(du,x)+mp.fdot(dv,y)
            weight = w*H/(1+H)
            c += weight*R
            d += weight*Z
        return c/mp.mpf(float(G)),d


def coefficients(o,s):
    full = np.zeros((2,o.full_nodes),dtype=np.longdouble)
    full[:,o.free] = s.u[:o.nu].reshape(2,-1)
    out = {}
    for cell in np.flatnonzero(s.d.reshape(-1,9).any(1)):
        iy,ix = divmod(cell,36)
        j = np.arange(9)
        nodes = (2*iy+j//3)*73+2*ix+j%3
        out[cell] = [list(map(exact,values)) for values in (s.d[cell*9:cell*9+9],*full[:,nodes])]
    return out


def geometry(chart,original):
    observed = root/"observe"
    a,h,q,n,x,y,joins = bits(observed/"inputs.hex")
    assert (a,h,q,n)==(.08,.0625,6,6)
    assert np.array_equal(joins,np.array([-4,-1.5,1.5,4])*h)
    r = ray_grid(chart)
    raw = np.fromfile(observed/"samples.bin").reshape(-1,8)
    stations = np.array([[float.fromhex(x) for x in line.split()]
                         for line in (observed/"sections.hex").read_text().splitlines()])
    assert len(stations)==len(chart.stations)==2372
    assert len(raw)==len(r.k)==350904
    for i,(left,right,node,_,_,_) in enumerate(chart.stations):
        assert abs(left-stations[i,0])<1.e-15 and abs(right-stations[i,1])<1.e-15
        assert node==stations[i,2]
    assert np.array_equal(raw[:,0],r.cell) and np.array_equal(raw[:,1],r.span)
    assert np.array_equal(original.cell,r.cell) and np.array_equal(original.station,r.k)
    assert (observed/"stage/geometry0.txt").read_bytes()==(seed/"geometry0.txt").read_bytes()
    print("bitwise input match. Differences to linspace",sum(x!=np.linspace(-.375,.375,37)),
          sum(y!=np.linspace(-.25,.25,25)))
    records = []
    for name,foot,ds,u,v,line,j in (
            ("native",stations[:,3],stations[:,4],raw[:,4],raw[:,5],raw[:,7]/raw[:,6],raw[:,6]),
            ("legacy",original.rays.foot*h,original.ds,3*(original.rays.x+6)-r.ix,
             3*(original.rays.y+4)-r.iy,original.rays.line,original.rays.J)):
        for key in [-1]+selected:
            part = slice(None) if key==-1 else slice(r.first[key],r.first[key+1])
            f = slice(None) if key==-1 else key
            records.append(dict(case=name,key=key,foot=np.max(abs(foot[f]-r.foot[f])),
                                ds=np.max(abs(ds[f]-r.ds[f])),u=peak(u[part]-r.u[part]),
                                v=peak(v[part]-r.v[part]),J=peak(j[part]-r.J[part]),
                                line=peak(line[part]/r.line[part]-1)))
    print(records[0],records[len(selected)+1])
    table(root/"geometry.csv",records)
    for key in selected:
        start,stop = r.first[key:key+2]
        check = np.array([[float(z) for z in pt] for pt in chart.samples(key)])
        np.testing.assert_array_equal(check[:,:2],raw[start:stop,:2])
        for index,data in ((2,r.u),(3,r.U),(4,r.v),(5,r.V),(10,r.line),(11,r.R),(12,r.lo),(13,r.hi)):
            assert peak(check[:,index]-data[start:stop])<2.e-15
        assert peak(check[:,12:14]-raw[start:stop,2:4])<1.e-12


def checks():
    chart = Chart()
    original = Plane()
    geometry(chart,original)
    o = ActivationPlane()
    oracle,ideal = Oracle(chart),Oracle(Chart(ideal=True))
    summary,controls,substitutions = [],[],[]
    output = root/"moments.csv.gz"
    with gzip.open(entry/"data/accepted.csv.gz","rt") as file:
        stages = list(csv.DictReader(file))
    with gzip.open(output,"wt") as file:
        write = csv.writer(file,lineterminator="\n")
        write.writerow("run step stage key C D Cf U equation native legacy legacy_eq".split())
        for i,stage in enumerate(stages):
            name,j,k = stage["run"],int(stage["step"]),int(stage["stage"])
            if k==0:
                pair = read(prior/name/"stage"/f"step{j:04}.bin",o)
            side = (pair.mid,pair.end)[k]
            s,keys = side.s,side.keys
            C,D = moments(o,s)
            c,d = moments(original,s)
            err = section_error(C,D,s.f,s.slip)
            old = section_error(c,d,s.f,s.slip)
            assert np.array_equal(C>0,side.C>0) and np.array_equal(C>0,c>0)
            assert not np.any(D[C==0]) and not np.any(s.slip[C==0]) and not np.any(s.f[C==0])
            relative = abs(side.C[keys]/C[keys]-1)
            legacy = abs(side.C[keys]/c[keys]-1)
            assert max(relative)<1.e-11 and max(err)<1.e-11
            summary.append(dict(run=name,step=j,stage=k,live=len(keys),zero=o.ns-len(keys),mask_error=0,
                                capacity=max(relative),equation=max(err),failed_legacy=sum(legacy>=1.e-11),
                                failed_eq=sum(old>=1.e-11)))
            for a,b,index in zip(relative,legacy,keys):
                write.writerow((name,j,k,index,C[index],D[index],C[index]*s.f[index],s.slip[index],err[index],a,b,old[index]))
            fields = coefficients(o,s)
            load = exact(np.longdouble(s.shear))
            for key in selected:
                ref,drive = oracle.contract(key,fields,load)
                assert bool(ref)==bool(C[key])
                if not ref:
                    continue
                native = exact(side.C[key])
                force = exact(s.f[key])
                slip = exact(s.slip[key])
                denom = abs(drive)+abs(ref*force)+abs(slip)
                result = dict(run=name,step=j,stage=k,key=key,native=float(abs(native/ref-1)),
                              corrected=float(abs(exact(C[key])/ref-1)),legacy=float(abs(exact(c[key])/ref-1)),
                              drive=float(abs(exact(D[key])-drive)/denom),
                              equation=float(abs(drive-ref*force-slip)/denom))
                controls.append(result)
                assert max(result[x] for x in ("native","corrected","drive","equation"))<1.e-11,result
                if name in ("rising","two") and j==(103 if name=="rising" else 104) and k==0:
                    case = dict(result,C=float(ref),D=float(drive),U=float(slip),f=float(force),
                                ideal=float(abs(ideal.contract(key,fields,load)[0]/ref-1)))
                    for mode in ("foot","span","basis","weight"):
                        case[mode] = float(abs(oracle.contract(key,fields,load,mode)[0]/ref-1))
                    substitutions.append(case)
            if i%40==0:
                print(i,name,j,flush=True)
    assert sum(r["live"] for r in summary)==22096
    assert sum(r["failed_legacy"] for r in summary)==78 and sum(r["failed_eq"] for r in summary)==64
    for name,records in (("reclip",summary),("precise",controls),("rounding",substitutions)):
        table(root/(name+".csv"),records)
    print(len(controls),max(r["capacity"] for r in summary),max(r["equation"] for r in summary))


if __name__=="__main__":
    checks()
