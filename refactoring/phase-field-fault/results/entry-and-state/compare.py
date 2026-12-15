"""Compare actual owned data with independent moments on the same and exact measures."""
from pathlib import Path
import sys

import numpy as np
from front import traces, forward, project, sites, Kf, check, save, scale, tangent, damping, speed


def gather(directory):
    result = {}
    for line in directory.read_text().splitlines():
        kind,n,field,reader,*values = line.split()
        result[kind,int(n),field,int(reader)] = np.array(values,float)
    return result


def audit(root,cells,ranks):
    folder = root/f"replay-{cells}-{ranks}/output"
    pieces = [gather(folder/f"entry-{rank}.txt") for rank in range(ranks)]
    x,w = sites(cells)
    for kind,n,field,reader in pieces[0]:
        if reader:
            continue
        key = (kind,n,field)
        parts = np.vstack([r[key+(0,)] for r in pieces])
        admitted = np.vstack([r[key+(1,)] for r in pieces])
        check(admitted[:,:-1],parts[:,:-1])
        difference = np.max(abs(admitted[:,:-1]-parts[:,:-1]))
        area,mass,active,raw,slope,frozen,growth,bulk = parts[:,:8].sum(axis=0)
        line,pair,*nodes = parts[0,8:]
        for r in parts[1:]:
            check(r[8:],parts[0,8:])
        mesh = traces(kind,n)
        mask = (x>=mesh[0])&(x<=mesh[-1])
        check(area,w@mask)
        check(mass,1/12)
        v = forward(mesh,field,cells)
        exact = forward(mesh,field)
        f,A,power = project(mesh,v)
        df = A@v
        indices = [0,1,-1]
        check(nodes[:3],v[indices])
        check(nodes[3:6],f[indices])
        check(nodes[6:9],df[indices])
        check(nodes[9],tangent(0.))
        check([line,pair],sum(power))
        traction = np.interp(x,mesh,f,left=0.,right=0.)
        action = np.interp(x,mesh,df,left=0.,right=0.)
        y = (95.e6-traction)/85.e6
        xi = (x-.625)/.25
        test = np.where((xi>0)&(xi<1),2*xi*(1-xi),0.)
        check(active,w@(test*mask))
        expected = Kf*(w@(test*(1-y*y)))
        check(raw,expected)
        check(slope,Kf*(w@(test*2*y*action/85.e6)))
        check(frozen,0.)
        check(bulk,w@(traction*np.interp(x,mesh,v,left=0.,right=0.)))
        # On a cut cell the native bulk quadrature need not give M_line.
        if field!="ramp":
            check(nodes[10],line)
        for b,response in ((.0156,nodes[11]),(.0100,admitted[0,-1])):
            age = .5*(1.+np.exp(-.2))
            check(response,959000*np.arcsinh(2.*speed/scale*age**(b/.0137))+2.*speed*damping)
        assert abs(nodes[11]-admitted[0,-1])>1.e4
        if kind=="full" and n==1 and field=="ramp":
            assert raw>0 and growth==0 and min(parts[:,0])>0.
        if n==1 and field=="ramp" and kind in ("edge","left"):
            check(active,mass if kind=="left" else 0.)
            assert raw<0 and growth<0
        yield dict(cells=cells,ranks=ranks,geometry=kind,n=n,field=field,
                   min_owned=min(parts[:,0]),area=area,mass=mass,active=active,
                   raw=raw,drive=1-raw/(mass*Kf),frozen=frozen,growth=growth,
                   power=line,work_error=abs(line-pair),native_gap=bulk-line,
                   v_error=max(abs(nodes[:3]-v[indices])),quadrature=max(abs(v-exact)),
                   f_error=max(abs(nodes[3:6]-f[indices])),slope_error=max(abs(nodes[6:9]-df[indices])),
                   raw_error=abs(raw-expected),matched=difference,derivative=nodes[9],
                   load_work=nodes[10],weakening=nodes[11],strengthening=admitted[0,-1])


if __name__=="__main__":
    root,out = map(Path,sys.argv[1:3])
    records = []
    for m in (9,18,72):
        for r in (1,2):
            for row in audit(root,m,r):
                records.append(row)
    save(out,"operators",records)
