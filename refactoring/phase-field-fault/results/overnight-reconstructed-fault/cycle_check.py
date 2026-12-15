"""Signed Simulator mesh refinement and finite loading sequence.

Keep per-step checks independent of global numbering. Compare the actual
Q8 returns with the wall-driven section already checked against 9D.
"""
from pathlib import Path
import re
import sys
import numpy as np
from endpoint_check import G, save
from publication import width, height, ell, dx, nodes, weights
from slab import surface

root=Path(sys.argv[1])
rows=[]


def energy(t,a,H,w):
    spring=G/2*np.divide(a*a,H,out=np.zeros_like(a),where=H>0)
    return w@(t*t)/(2*G),w@spring


def inspect(cells, mode):
    layers=cells*2
    folder=root/f"cycle-{cells}"/mode
    reference=root/f"signed-{cells}"
    expected=np.loadtxt(reference/"states").reshape(7,layers,13,3)
    targets=np.loadtxt(reference/"summary")
    trials=np.loadtxt(folder/"trial.txt")
    assert len(trials)==6
    text=(folder/"run.log").read_text()
    counts=list(map(int,re.findall(r"Growing Newton work: directions=(\d+)",text)))
    residuals=list(map(float,re.findall(r"mechanics ([^,]+), projected phase",text)))
    clocks=np.cumsum(np.add(counts,1))-1
    seconds,peak=np.loadtxt(folder/"cost")[[1,3]]
    phase=np.loadtxt(reference/"input",skiprows=1,max_rows=layers)
    r=(nodes+1)/2
    basis=np.column_stack([(1-r)**2,2*r*(1-r),r*r])
    dy=height/layers
    d=phase@basis.T
    vertical=surface(layers,ell/height)@phase.ravel()
    parent=None
    for i,trial in enumerate(trials,1):
        file=folder/f"step-{i}-0.txt"
        time,dt,left,right,accepted,slip,f,theta=np.loadtxt(file,max_rows=1)
        table=np.loadtxt(file,skiprows=1)
        k,q=table[:,:2].astype(int).T
        assert len(k)==2*64*layers and time==.25*i
        before,raw,end=np.split(table[:,3:],3,axis=1)
        # The mobile-strain transport includes reconstruction and limiting
        # even with zero displacement. Track each leg separately.
        def leg(first, last):
            np.testing.assert_array_equal(first[:,[0,2,3]],last[:,[0,2,3]])
            np.testing.assert_array_max_ulp(first[:,1],last[:,1],maxulp=1)
            return max(abs(first[:,1]-last[:,1]))
        incoming=leg(parent,before) if parent is not None else 0.
        roundtrip=leg(raw,end)
        parent=end
        w=table[:,2]/width
        H=24*d[k,q]*(1+d[k,q])/(1-d[k,q])**2
        t,a,signed,absolute=end.T
        delta=a-before[:,1]
        v=.5*(left+right)
        state=expected[i,k,q]
        previous=expected[i-1,k,q]
        target=targets[i]
        actual_age=np.loadtxt(folder/f"ages-{i}-0.txt")
        np.testing.assert_allclose([v,f,theta,trial[4],trial[5]],target[[1,2,5,7,8]],rtol=1.e-9,atol=1.e-10)
        np.testing.assert_allclose(actual_age,target[5],rtol=1.e-9,atol=1.e-10)
        np.testing.assert_allclose(t,state[:,2],rtol=1.e-9,atol=1.e-10)
        np.testing.assert_allclose(a,state[:,1],rtol=1.e-9,atol=1.e-10)
        assert trial[8]<=1.e-10+1.e-9*abs(f)
        old_bulk,old_spring=energy(before[:,0],before[:,1],H,w)
        bulk,spring=energy(t,a,H,w)
        tmid=.5*(t+before[:,0])
        work=(target[6]-targets[i-1,6])*(w@tmid/height)
        defect=bulk-old_bulk+spring-old_spring+dt*f*v-work
        # Sum the three horizontal Bernstein rows on both x cells to
        # test each original vertical coefficient with a constant x test.
        def action(stage,force):
            Y=24*(1+3*d[k,q])/(1-d[k,q])**3*(stage-force)**2/(2*G)
            integral=np.bincount(k*8+q,weights=w*Y).reshape(layers,8)
            return 12*(dy/3+height*vertical)-(integral@basis).ravel()
        residual=action(tmid,f)
        target_row=action(.5*(state[:,2]+previous[:,2]),target[2])
        np.testing.assert_allclose(residual,target_row,rtol=1.e-9,atol=1.e-10)
        weak=np.bincount(k*8+q,weights=w*(t-w@t/height)).reshape(layers,8)
        weak=max(np.max(abs(weak.sum(axis=1))),np.max(abs(weak@nodes)))/dy
        assert abs(w@delta-dt*v)<1.e-13 and abs(defect)<1.e-12 and weak<1.e-9
        rows.append(dict(cells=cells,method=mode,step=i,wall=target[6],V=v,F=f,theta=theta,end_f=trial[4],
                         instantaneous=trial[5],signed_m=w@delta,local_m=w@abs(delta),
                         trajectory_m=w@(absolute-before[:,3]),inventory=w@a,line_m=w@delta-dt*v,
                         point_Pa=max(abs(t-state[:,2])),weak_Pa=weak,incoming=incoming,roundtrip=roundtrip,row_min=residual.min(),
                         row_error=max(abs(residual-target_row)),frozen=0.,
                         bulk=bulk,spring=spring,work=work,loss=dt*v*f,defect=defect,
                         force_gap=trial[8],work_gap=dt*(trial[9]-f*v),age_error=max(abs(actual_age-target[5])),
                         newton=counts[i-1],mechanics=residuals[clocks[i-1]],seconds=seconds,peak_KiB=peak))
    print(cells,mode,{key:max(abs(x[key]) for x in rows[-6:]) for key in
                 ("point_Pa","weak_Pa","line_m","row_error","defect","age_error")})


for cells in (128,256):
    for mode in ("audit-cycle", "lift", "direct-lift", "distributed"):
        folder=root/f"cycle-{cells}"/mode
        if mode=="direct-lift" or (folder/"step-6-0.txt").exists():
            inspect(cells, mode)
save(root/"measure/cycles.csv",rows)
