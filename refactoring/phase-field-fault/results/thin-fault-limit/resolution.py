"""Measure force differences only after solving the two weak systems."""
from pathlib import Path
import sys
import numpy as np
from numpy.polynomial.legendre import leggauss

from common import check, density, save, modes, kappa
from harmonic import solve, verify, speed
from kernel import Kernel


def compare_fields(state,law,n,s,continuum,coeff,target):
    # The same scaled sample grid for every n. Reconstruct the FE solution
    # without using the assembly matrices or quadrature.
    xi,w = leggauss(5)
    panels = 2048
    x = (np.arange(panels)[:,None]*2/panels-1+(xi+1)/panels).ravel()
    mu = density(x)*np.tile(w/panels,panels)
    cell = (1+x)*n/2
    local = cell-np.floor(cell)
    offset = 2*cell.astype(int)+(len(state["X"])-1)//2-n
    left,middle,right = [state["X"][offset+i] for i in range(3)]
    first,last = (middle-left)*2,(right-middle)*2
    derivative = (first+(last-first)*(2*local-.5))*n/(2*s)
    a,b,c = [state["Z"][offset+i] for i in range(3)]
    normal = (1-local)*(1-2*local)*a+4*local*(1-local)*b+local*(2*local-1)*c
    gamma = derivative+normal
    H = density(x)/s
    if law=="L":
        shape = (gamma-state["force"])/(1+H)
        shear = shape+state["force"]
        goal = continuum.basis(x)@coeff
        exact = goal-target["C_L"]
        projected = mu@shape-1
    else:
        shape = goal = np.ones_like(x)
        shear = gamma-H
        # Split the shear convolution at each observation point.
        y,weights = leggauss(16)
        exact = np.zeros_like(x)
        for edge in (-1.,1.):
            distance = abs(x-edge)[:,None]*(1+y)/2
            u = s*distance
            exact -= ((1-u)*np.exp(-u)*density(x[:,None]+edge*distance))@weights*abs(x-edge)/2
        projected = mu@(shear-state["force"])-1
    return dict(shape_error=np.sqrt(mu@(shape-goal)**2),shear_error=np.sqrt(mu@(shear-exact)**2),
                projection=projected)


def export(file,s,n):
    # A dev_3 plane-strain variant at the same physical quadrature.
    row,state = solve(s,n,"L",deviator=True)
    verify(row)
    with file.open("a") as stream:
        print(s,len(state["z"]),float(state["force"]*kappa*speed),file=stream)
        names = ["ex","ez","gamma","pressure","t","q"]
        columns = [state[key]*speed for key in names]
        np.savetxt(stream,np.column_stack([state["z"],state["w"],state["d"],*columns]),fmt="%.17g")


def run(root,folder):
    continuum = Kernel("smooth",20,44)
    results,pairs,uncertainty,controls,roundoff = [],[],[],[],[]
    for s in modes:
        coeff,target = continuum.solve(s,1.)
        end = 256 if s>=.03125 else (512 if s>=.005 else 2048)
        sweeps = [("mesh",2**i,{}) for i in range(3,end.bit_length())]
        sweeps += [("quadrature",end,dict(order=12)),("boundary",end,dict(cut=3)),
                   ("dev3",end,dict(deviator=True)),("precision",end,dict(corrections=3))]
        cases = {}
        for tag,n,options in sweeps:
            pair = {}
            for law in ("L","R"):
                row,state = solve(s,n,law,**options)
                verify(row)
                row.update(test=tag,error=row["C"]-target["C_"+law])
                row.update(compare_fields(state,law,n,s,continuum,coeff,target))
                pair[law] = row
                results.append(row)
            cases[tag,n] = pair
            L,R = pair["L"],pair["R"]
            gap = R["C"]-L["C"]
            pairs.append(dict(s=s,n=n,test=tag,C_L=L["C"],C_R=R["C"],gap=gap,
                              gap_error=gap-target["gap"],rms=L["rms"],rms_error=L["rms"]-target["rms"],
                              outside=int(not 1<=L["C"]<=R["C"]<=2)))
        fine = cases["mesh",end]
        for law in ("L","R"):
            a = fine[law]
            changes = dict(mesh=abs(a["C"]-cases["mesh",end//2][law]["C"]),
                           projection=abs(a["projection"]))
            for tag in ("quadrature","boundary","dev3","precision"):
                changes[tag] = abs(a["C"]-cases[tag,end][law]["C"])
            uncertainty.append(dict(s=s,n=end,law=law,C=a["C"],error=a["error"],**changes,
                                    estimate=sum(changes.values())+2.e-12))
        total = sum(r["estimate"] for r in uncertainty[-2:])
        gap = fine["R"]["C"]-fine["L"]["C"]
        print(s,end,float(gap),float(total/target["gap"]),float(gap/target["gap"]-1))
        assert 0<total<.1*target["gap"] and abs(gap-target["gap"])<.1*target["gap"]
        for law in ("L","R"):
            for it in (0,1,2):
                row,_ = solve(s,512,law,corrections=it)
                roundoff.append(dict(corrections=it,**row))
        if s in (.25,.125,.1,.03125):
            for name,options in [("fixed_m",dict(m_scale=s/.25)),("lost_cut",dict(robin=0.))]:
                row,_ = solve(s,128,"R",**options)
                controls.append(dict(test=name,s=s,I=row["I_m"],K=-row["f_Pa"]/speed,
                                     C_unit_I=-row["f_Pa"]/(speed*kappa),target=target["C_R"]))
            R = fine["R"]
            for name,value in [("R0",R["C"]-R["spring"]),("wrong_sign",-R["C"]),
                               ("missing_exterior_power",R["C"]-R["exterior"])]:
                controls.append(dict(test=name,s=s,I=R["I_m"],K=value*kappa,C_unit_I=value,
                                     target=target["C_R"]))
    save(folder,"mechanics",results)
    save(folder,"pairs",pairs)
    save(folder,"uncertainty",uncertainty)
    save(folder,"negative",controls)
    save(folder,"roundoff",roundoff)
    path = root/"harmonics.txt"
    path.write_text("")
    for s in (.1,.03125):
        export(path,s,128)


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
