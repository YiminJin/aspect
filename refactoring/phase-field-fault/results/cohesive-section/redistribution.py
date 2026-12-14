"""Locate two peaks by additional fixed-slip solves and measure signed shear change."""
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import brentq

from equilibrium import G, strength, toughness, check, save, Section
from paths import read, guess, virgin
from newton import solve
from measure import peak, observe, shear, phase, partial_slip


def locate(s,loads,fields,target):
    j = np.searchsorted([peak(s,D)[0] for D in fields],target)
    u0,u1 = loads[j-1:j+1]
    lower,upper = fields[j-1:j+1]
    trials = {}

    def error(u):
        initial = lower+(upper-lower)*(u-u0)/(u1-u0)
        state,trace = solve(s,u,lower,initial)
        assert state is not None,trace[-1]
        trials[u] = (state,trace)
        return peak(s,state["D"])[0]-target

    u = brentq(error,u0,u1,xtol=1.e-13)
    state,trace = trials[u]
    row = observe(s,state,lower,trace)
    check(row["D"],target)
    return state,dict(target=target,previous=u0,attempts=len(trials),**row)


def changes(s,start,end):
    """Integrate on the positive half, splitting cells at sign changes."""
    def change(x):
        return shear(s,end,x)-shear(s,start,x)

    def integral(lo,hi):
        return 2*strength/toughness*(partial_slip(s,end,lo,hi)-partial_slip(s,start,lo,hi))

    assert np.all(end["D"]>=start["D"])
    edges = np.r_[0.,s.nodes[s.nodes>0]]
    samples = edges[:-1,None]+np.diff(edges)[:,None]*np.linspace(1.e-8,1-1.e-8,17)
    signs = np.sign(change(samples))
    pieces = []
    for i,(lo,hi) in enumerate(zip(edges[:-1],edges[1:])):
        if not signs[i].any():
            continue
        roots = [brentq(change,samples[i,j],samples[i,j+1])
                 for j in np.where(signs[i,1:]*signs[i,:-1]<0)[0]]
        for left,right in zip([lo]+roots,roots+[hi]):
            pieces.append((left,integral(left,right)))
    first_loss = next(j for j,(_,v) in enumerate(pieces) if v<0.)
    crossing = pieces[first_loss][0]
    inner = sum(v for _,v in pieces[:first_loss])
    outer = sum(v for _,v in pieces[first_loss:])
    tail = sum(max(0.,v) for _,v in pieces[first_loss:])
    return dict(crossing=crossing,inner=inner,outer=outer,tail_gain=tail,
                net=inner+outer,defect=inner+outer-(end["u"]-start["u"]),
                minimum_phase_increment=np.min(end["D"]-start["D"]))


def compare(folder,names):
    states,redistribution,profile = [],[],[]
    for name in names:
        s,loads,fields = read(folder,name)
        work = np.genfromtxt(folder/(name+".csv"),delimiter=",",names=True)
        pair = []
        result = dict(name=name)
        for target in (.90,.95):
            state,row = locate(s,loads,fields,target)
            j = np.searchsorted(loads,row["previous"])
            row["work"] = work["work"][j]+.5*(work["r"][j]+row["r"])*(row["u"]-loads[j])*toughness
            pair.append(state)
            states.append(dict(name=name,**row))
            result.update({key+str(round(100*target)):row[key] for key in ("u","r","x50","total")})
        redistribution.append(dict(**result,**changes(s,*pair)))
        np.savez_compressed(folder/(name+"-peaks.npz"),coeff=[v["D"] for v in pair],
                            residual=[v["R"] for v in pair],u=[v["u"] for v in pair])
        if name=="base-2048":
            x = np.unique(np.r_[np.linspace(0,.2,101),np.linspace(.2,2.05,75),.025,.075,.125])
            a,b = [shear(s,state,x) for state in pair]
            d,e = [phase(s,state["D"],x) for state in pair]
            for i,y in enumerate(x):
                profile.append(dict(x=y,z=s.ell*y,d90=d[i],d95=e[i],a90=a[i],a95=b[i],
                                    delta=b[i]-a[i]))
    save(folder,"matched",states)
    save(folder,"redistribution",redistribution)
    save(folder,"profile",profile)


def unload(folder):
    rows = []
    for n in (512,1024,2048):
        s,loads,fields = read(folder,f"base-{n}")
        j = np.searchsorted(loads,1.8)
        lower = fields[j]
        reference = s.evaluate(lower,loads[j])
        previous = reference
        work = 0.
        for u in (1.35,.9,.45,0.,.45,.9,1.35,1.8):
            state,trace = solve(s,u,lower,lower)
            assert state is not None,trace[-1]
            row = observe(s,state,lower,trace)
            work += (state["t"]+previous["t"])*(u-previous["u"])*toughness/(2*strength)
            error = np.max(abs(state["D"]-lower))
            assert error==0.
            check(state["t"],reference["t"]*u/1.8)
            check(work,row["spring"]-reference["t"]*1.8*toughness/(2*strength))
            rows.append(dict(cells=n,work=work,phase_change=error,**row))
            previous = state
    save(folder,"cycle",rows)


def onset(folder):
    rows = []
    for n in (256,512,1024,2048):
        s = Section(n)
        for u in (.01,.005,.0025,.00125):
            lower = virgin(s)
            state,trace = solve(s,u,lower,guess(s,u,1.4))
            assert state is not None,trace[-1]
            row = observe(s,state,lower,trace)
            rows.append(dict(cells=n,secant=(row["r"]-1)/u,
                             work=.5*(1+row["r"])*u*toughness,**row))
    save(folder,"onset",rows)


if __name__=="__main__":
    output = Path(sys.argv[1])
    compare(output,[f"base-{n}" for n in (128,256,512,1024,2048,2049,4096)]
            +[key+"-2048" for key in ("coarse","fine","quad","other","wide","thin")])
    unload(output)
    onset(output)
