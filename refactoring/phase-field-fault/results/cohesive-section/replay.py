"""Send equilibrium fields to ASPECT and check each original 2D test row."""
from pathlib import Path
import sys
import numpy as np

from equilibrium import compliance, slope, G, check, save
from paths import read
from measure import energy

folder = Path(sys.argv[1])
s,loads,coeff = read(folder,"base-128")
width = .25
cases = (.05,1.,1.8,2.55,2.87,3.2)


def incoming(u):
    j = np.searchsorted(loads,u)
    assert loads[j]==u and j>0
    return coeff[j-1],s.evaluate(coeff[j],u)


def export():
    with (folder/"states.txt").open("w") as stream:
        for u in cases:
            old,state = incoming(u)
            t,D = state["t"],state["D"]
            d = s.P@D
            print(u,t,file=stream)
            for field in (old[s.ids],D[s.ids],compliance(d,s.m)*t/G,slope(d,s.m)*t*t/(2*G)):
                print(*field,file=stream)


def compare(ranks):
    samples = {u:[] for u in cases}
    for rank in range(ranks):
        rows = []
        path = folder/f"replay-{ranks}"/"output"/f"section-{rank}.txt"
        for line in path.read_text().splitlines():
            key,*values = line.split()
            if key=="row":
                rows.append(list(map(float,values)))
            else:
                assert key=="case"
                samples[float(values[0])].append((np.array(rows),np.array(values[1:],float)))
                rows = []
    for u,records in samples.items():
        assert len(records)==ranks
        lower,state = incoming(u)
        t,D = state["t"],state["D"]
        values = np.array([data for _,data in records])
        total,change,U,spring,height,support = values[:,:6].sum(axis=0)/width
        rate,stress,shear,drive,foot = values[:,6:].max(axis=0)
        surface,face,jump,_,extent = energy(s,D)
        reference = np.array([surface,surface-energy(s,lower)[0],u/1000,t*u/2000,.25,
                              2*extent*s.ell],float)
        integral_error = np.abs(values[:,:6].sum(axis=0)/width-reference)
        j,mass,unloaded,residual,p = np.vstack([data for data,_ in records]).T
        j = j.astype(int)
        assert np.all(np.bincount(j)==24)
        check(mass,width/24*s.dz/3)
        scale = width/(24*s.Kf)
        expected = state["R"][j]*scale
        grad = state["surface_row"][j]*scale
        projected = s.projected(state,lower)[j]
        result = dict(ranks=ranks,u=u,rows=len(j),support=support,face=face,jump=jump,
                      energy_error=integral_error[0],change_error=integral_error[1],
                      slip_error=integral_error[2],spring_error=integral_error[3],
                      max_integral=max(integral_error),rate=rate,stress=stress,shear=shear,
                      drive=drive,foot=foot,gradient=max(abs(unloaded-grad))/scale,
                      residual=max(abs(residual-expected))/scale,projected=max(abs(p-projected)),
                      kkt=max(abs(p)))
        yield result
        check(values[:,:6].sum(axis=0)/width,reference)
        check([rate,stress,shear,drive,foot],0.)
        check(unloaded/scale,state["surface_row"][j])
        check(residual/scale,state["R"][j])
        check(p,projected)
        assert max(abs(p))<1.e-8


if sys.argv[2]=="export":
    export()
else:
    results = []
    for count in (1,2):
        for result in compare(count):
            results.append(result)
            save(folder,"operators",results)
