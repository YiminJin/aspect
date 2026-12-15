"""Unfrozen beginning of signed wall unloading. U is unknown and initially still rising."""
from pathlib import Path
import sys
from time import perf_counter
import numpy as np

from endpoint import Slab, loading, advance, accept, check, save
from evolution import G, L, State, Section, gamma, alpha, b, age_rate, strength, aging


def profile(slab, equilibrium):
    J = G*equilibrium["U"]/equilibrium["T"]
    return Section("signed",float(J),1.,1.)


def tiny_growth(slab, parent, U):
    # An interpolated static guess can misclassify rows on this short excursion.
    state,test = slab.solve(parent["D"], U, "slip", parent["D"].copy(), "initial")
    return accept(slab,parent,state,test)


def solve_stage(slab, lower, base, wall, dt, method):
    # Alternate the nonlinear station solve and the full obstacle at that U.
    # Evaluate the algebraic residual again with the NEW compliance before returning.
    section = profile(slab,lower)
    corrections = 0
    for i in range(12):
        stage,_ = section.implicit(base,wall,dt,method=="M")
        field,row = tiny_growth(slab,lower,stage.state.U)
        section = profile(slab,field)
        corrections += row["iteration"]
        error = abs(section.force(stage.state)-stage.friction)
        if error < 1.e-10:
            assert stage.state.U>=lower["U"] and stage.speed>0
            return field,stage,row,error,corrections,i+1
    raise ArithmeticError((wall,error))


def integral(slab, start, loaded, interval, n, method):
    h = interval/n
    state,field = start,loaded
    work = fric = obstacle = compatibility = kkt = local = 0.
    solves = corrections = 0
    initial_speed = profile(slab,field).endpoint(state).speed
    check(initial_speed,.0006)
    t0 = perf_counter()
    for i in range(n):
        initial = profile(slab,field).endpoint(state)
        def wall(fraction):
            return start.wall*(1-.5*(i+fraction)*h)
        if method=="M":
            middle,mid,r1,e1,c1,s1 = solve_stage(slab,field,state,wall(.5),h/2,method)
            final = State(state.U+h*mid.speed, aging(state.age,mid.speed,h), wall(1))
            end,r2 = tiny_growth(slab,middle,final.U)
            last = profile(slab,end).endpoint(final)
            c2,s2,e2 = r2["iteration"],0,0.
            quadrature = ((mid,1.),)
        else:
            def shift(stages,weight):
                return State(state.U+h*weight*sum(z.speed for z in stages),
                             state.age+h*weight*sum(age_rate("signed",z) for z in stages),state.wall)
            middle,mid,r1,e1,c1,s1 = solve_stage(slab,field,shift([initial],alpha),wall(gamma),h*alpha,method)
            end,last,r2,e2,c2,s2 = solve_stage(slab,middle,shift([initial,mid],b),wall(1),h*alpha,method)
            final = last.state
            quadrature = ((initial,b),(mid,b),(last,alpha))
        assert final.U>=middle["U"] and last.speed>0
        solves += s1+s2
        corrections += c1+c2
        compatibility = max(compatibility,e1,e2)
        kkt = max(kkt,r1["kkt"],r2["kkt"])
        for z,weight in quadrature:
            work += (wall(1)-wall(0))*weight*G*(z.state.wall-z.state.U)/L
            fric += h*weight*z.friction*z.speed
        obstacle += r1["obstacle"]+r2["obstacle"]
        local += r1["local"]+r2["local"]
        state,field = final,end
    def bulk(z,info):
        return info["bulk"]+L*((G*(z.wall-z.U)/L)**2-info["T"]**2)/(2*G)
    B = bulk(state,field)-bulk(start,loaded)
    S = field["spring"]-loaded["spring"]
    F = field["surface"]-loaded["surface"]
    return dict(cells=slab.s.cells,method=method,n=n,h=h,U=state.U,age=state.age,V=last.speed,
                J=profile(slab,field).J,travel=state.U-start.U,local=local,
                growth=max(field["D"]-loaded["D"]),kkt=kkt,balance=compatibility,
                work=work,bulk=B,spring=S,surface=F,fric=fric,obstacle=obstacle,
                defect=work-B-S-F-fric,stages=solves,corrections=corrections,seconds=perf_counter()-t0)


if __name__=="__main__":
    base,out = map(Path,sys.argv[1:3])
    results = []
    for name in ("base-1024","fine-2048"):
        slab = Slab(base,name,"Q2")
        loaded = list(loading(slab,6))[-1][1]
        age = aging(10.,.0006,1.)
        start = State(.003,age,float(loaded["wall"]+L*strength("signed",.0006,age)/G))
        if name == "base-1024":
            trial,_ = profile(slab,loaded).implicit(start,start.wall*(1-1/4096),1/2048,True)
            try:
                advance(slab,loaded,trial.state.U,grow=True)
            except ArithmeticError:
                save(out,"failed_guess",slab.failures)
        for n in (1,2,4,8,16,32):
            for method in ("M","TR"):
                row = integral(slab,start,loaded,1/1024,n,method)
                results.append(row)
                save(out,"coupled",results)
                print(name,method,n,row["travel"],row["defect"],flush=True)
