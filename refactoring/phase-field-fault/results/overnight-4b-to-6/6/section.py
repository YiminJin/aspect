"""Solve a straight manufactured obstacle problem, then check a C++ replay."""
from pathlib import Path
import csv
import math
import sys

import numpy as np
from scipy.sparse.linalg import spsolve

sys.path.insert(0,str(Path("benchmarks/phase_field_surface_energy/fracture_rows").resolve()))
from check import read_rows, surface_quadrature, endpoint_energies_and_midpoint_row

root, dest = map(Path,sys.argv[1:3])
verify = len(sys.argv)>3 and sys.argv[3]=="verify"
results, derivatives, traces = [], [], []
close = np.testing.assert_allclose


def save(filename, rows):
    with (dest/filename).open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0],lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def replay(folder):
    records = {}
    for line in (folder/"replay/audit-0.txt").read_text().splitlines():
        kind, *values = line.split()
        if kind == "case":
            name, *data = values
            records[name] = list(map(float,data))
            continue
        assert kind=="derivative"
        d, shear, ratio, stored, driving, fd = map(float,values)
        H = 12*d*(1+d)/(1-d)**2
        slope = 12*(1+3*d)/(1-d)**3
        energy = .5e6*shear**2
        close([stored,driving],[energy/H,energy*slope/H**2],rtol=2.e-13,atol=0.)
        relative = abs(fd-driving)/driving if driving else abs(fd)
        if ratio==1.e-5:
            assert relative<2.e-8
        if folder.name == "seed-4":
            derivatives.append(dict(phase=d,shear=shear,delta=ratio*min(d,1-d),storage_Pa=stored,
                                    driving_Pa=driving,centered_Pa=fd,relative_error=relative))
    assert len(records)==15
    return records


def obstacle(K, mass, old, upper, load):
    # Minimize the convex AT1 quadratic on a coefficient box. A constant
    # supercritical load has its exact minimum at the upper obstacle.
    if (load>mass).all():
        return upper.copy(),0
    value = old.copy()
    for count in range(100):
        residual = K@value+mass-load
        trial = value-residual/K.diagonal()
        low = trial<=old
        high = trial>=upper
        free = ~(low|high)
        candidate = np.where(low,old,np.where(high,upper,0.))
        if free.any():
            rhs = load-mass-K@candidate
            candidate[free] = spsolve(K[free][:,free],rhs[free])
        value = np.clip(candidate,old,upper)
        projected = value-np.clip(value-(K@value+mass-load)/mass,old,upper)
        if max(abs(projected))<5.e-10:
            return value,count+1
    raise RuntimeError(f"No equilibrium after {count+1} iterations, {max(abs(projected))}")


def strip(cells, width):
    # Integrate the two exact cut planes, even inside a coarse cell.
    nodes, weights = np.polynomial.legendre.leggauss(3)
    load = np.zeros(9*len(cells))
    for c in cells:
        lo, hi = max(c.lo[1],.5-width), min(c.hi[1],.5+width)
        if hi <= lo:
            continue
        x = c.lo[0]+.5*c.size[0]*(1+nodes)
        y = lo+.5*(hi-lo)*(1+nodes)
        basis, _ = c.shape(np.array(np.meshgrid(x,y)).reshape(2,-1).T)
        load[c.dofs] = .25*c.size[0]*(hi-lo)*(np.outer(weights,weights).ravel()@basis)
    close(math.fsum(load),4*width,rtol=1.e-13)
    return load


def experiment(n):
    folder = root/f"seed-{n}"
    (ell,penalty,gc),cells,mass,K,_,_ = read_rows(folder/"assemble",0,1)
    kf = gc/((8/3)*ell)
    assert (ell,kf)==(.25,3.)
    volume,reference,_,_ = surface_quadrature(cells,ell,penalty)
    assert abs(reference-K).max()<1.e-12
    y = np.zeros(len(mass))
    for cell,(indices,basis,weights) in zip(cells,volume):
        close(mass[indices],weights@basis,rtol=1.e-13)
        y[indices] = cell.lo[1]+.5*cell.size[1]*(np.arange(9)//3)
    raw = .05+.30*np.maximum(0.,1-abs(y-.5)/.25)
    zero = np.zeros_like(raw)
    uniform = zero+.2
    center = strip(cells,.125)
    seed, _ = obstacle(K,mass,raw,zero+1,zero)
    initial_gradient = min((K@raw+mass)/mass)
    assert (initial_gradient<0.) == (max(seed-raw)>1.e-8)
    if n==16:
        assert initial_gradient< -2. and max(seed-raw)>.01
    assert min((K@seed+mass)/mass)>-1.e-8
    assert max(abs((seed-raw)*(K@seed+mass)))<1.e-11
    records = replay(folder) if verify else {}
    if not verify:
        states = (folder/"states.txt").open("x")

    def step(label, parent, load):
        upper = .5*(1.+parent)
        stage,count = obstacle(K,mass,parent,upper,load)
        endpoint = 2*stage-parent
        assert min(endpoint-parent)>=-1.e-14 and max(endpoint)<=1.+1.e-14
        start,end,row = endpoint_energies_and_midpoint_row(parent,endpoint,"AT1",kf,volume,reference)
        residual = row-load
        defect = max(abs(stage-np.clip(stage-residual/mass,parent,upper)))
        drive_work = kf*(load@(endpoint-parent))
        # At saturation the constant field lies in the exact SIPG nullspace.
        # Bound cancellation in dot products by the absolute quadratic form.
        magnitude = kf*(abs(endpoint)@(abs(reference)@abs(endpoint))+sum(mass))
        roundoff = 32*np.finfo(float).eps*magnitude
        work_defect = abs(end-start-kf*(row@(endpoint-parent)))
        assert work_defect<roundoff,(work_defect,roundoff)
        if label=="upper-full":
            assert abs(end-6.) < roundoff and abs(end-start-4.8) < roundoff
        assert end-start-drive_work < 1.e-10
        assert defect<1.e-8,(label,defect)
        if verify:
            kkt,energy,delta = records.pop(label)
            energy_defect = max(abs(energy-end),abs(delta-end+start))
            assert energy_defect < roundoff,(n,label,energy_defect,roundoff)
            assert kkt<1.e-8
        else:
            print(label,file=states)
            np.savetxt(states,np.column_stack((parent,stage,load)),fmt="%.17g")
            kkt = energy_defect = None
        results.append(dict(h_m=1/n,case=label,iterations=count,raw_min_gradient_Pa=kf*initial_gradient,
                            fixed=int(sum(upper==parent)),lower=int(sum((stage==parent)&(stage<upper))),
                            free=int(sum((stage>parent)&(stage<upper))),upper=int(sum((stage==upper)&(stage>parent))),
                            minimum=min(endpoint),peak=max(endpoint),growth=max(endpoint-parent),
                            kkt=defect,cpp_kkt=kkt,cpp_energy_error=energy_defect,work_error=work_defect,energy_J_m=end,change_J_m=end-start,
                            drive_J_m=drive_work,net_J_m=end-start-drive_work))
        return endpoint

    for name,parent,load in [("raw",raw,zero),("equilibrium",seed,zero),("sub",uniform,.8*center),
                             ("super",uniform,1.6*center),("upper",uniform,1.2*mass)]:
        one = step(name+"-full",parent,load)
        half = step(name+"-half",parent,load)
        two = step(name+"-second",half,load)
        difference = max(abs(one-two))
        results[-1]["pair_max"] = difference
        if name in ("sub","equilibrium"):
            assert max(abs(two-parent))<1.e-9
        if name == "upper":
            close(one,1.,rtol=0.,atol=2.e-15)
        if name == "super":
            assert max(one)>.25 and min(one)<.21
            if n==32:
                # Continuum strong-form integration with zero flux at the
                # contact plane gives 2*(1.6-1)*1.6*w^2/(4*ell^2) growth.
                exact_peak = .2+2*.6*1.6*.125**2/(4*ell**2)
                assert abs(max(one)-exact_peak)<.001
        print(n,name,"peak/full, max difference",max(one),difference)
        if name in ("raw","equilibrium","super"):
            for c in sorted(cells,key=lambda c:c.lo[1]):
                if c.lo[0] != 0.:
                    continue
                points = c.lo+np.column_stack((np.full(17,.5),np.linspace(0.,1.,17)))*c.size
                b,_ = c.shape(points)
                for coord,values in zip(points,b@np.column_stack((parent,one,two))[c.dofs]):
                    traces.append(dict(h_m=1/n,case=name,y_m=coord[1],initial=values[0],full=values[1],two=values[2]))
    if verify:
        assert not records
    else:
        states.close()


for n in (4,8,16,32):
    experiment(n)
if verify:
    assert len(derivatives)==54
    for row in results:
        row.setdefault("pair_max","")
    save("cases.csv",results)
    save("derivatives.csv",derivatives)
    save("sections.csv",traces)
