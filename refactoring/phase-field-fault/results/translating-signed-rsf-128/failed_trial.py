"""Measure the available incoming fields and rigid trial after a rejected correction."""
import argparse
from pathlib import Path
import re
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[3]/"benchmarks/growing_fault/nodal_friction"))
sys.path.insert(0,str(HERE.parent/"signed-rsf-45"))
from check_finite_slip import (check_native_grid, compare_ranks, frame, knot_test, mesh_dimensions,
                               records, reference, shards, stress_errors, write)
from diagnose import diagnose
from finite_slip import bubble, moments
from run import B, G, H, KNOT
from signed_reference import integrate


def inspect(case, dest):
    log = (case/"log").read_text()
    assert "Growing Krylov failed on prescribed solve 1" in log
    assert not (case/"output/balance-0001.csv").exists()
    dimensions = mesh_dimensions(case)
    t = shards(case/"output","trial-*.csv",["cell","q"])
    src = shards(case/"output","points-0000-r*.csv",["cell","q"])
    check_native_grid(t,t["area"],dimensions)
    check_native_grid(src,src["weight"],dimensions)
    try:
        check_native_grid(t,t["area"],np.array([1/32,1/32]))
    except AssertionError:
        pass
    else:
        raise ValueError("Coarse width accepted for the fine native grid")
    for key in ("cell","q"):
        np.testing.assert_array_equal(src[key],t[key])
    for key in ("x","y"):
        np.testing.assert_allclose(src[key],t[key],atol=2e-14,rtol=0)
    force,_ = integrate(moments(12)[1])
    _,_,parent,_ = reference(t["x"],t["y"],.03,force)
    stage = .5*(t["parent_tau"]+t["returned_tau"])
    stresses = list(stress_errors("arriving",t,t["area"],.03,t["parent_tau"],parent))
    stresses.extend(stress_errors("rigid stage",t,t["area"],.03,stage,np.full(len(t),2500.)))
    write(dest/(case.name+"-stresses.csv"),stresses)
    knot = records(case/"output/knot-momentum.csv")[0]
    ix,grad = knot_test(knot,t,.03,dimensions)
    slip = G*B*H*(grad@t["rate"][ix])
    maxwell = -B*(grad@t["parent_tau"][ix])
    row = knot["residual_Pa_m"]
    np.testing.assert_allclose(slip+maxwell,row,atol=2e-8,rtol=1e-8)
    target = bubble(.03,dimensions)
    metrics = []
    def gate(name,value,ref,budget):
        metrics.append(dict(quantity=name,value=value,target=ref,abs_tolerance=budget,passed=int(abs(value-ref)<=budget)))
    for s in stresses:
        if s['region']=='domain':
            gate(s['clock']+' maximum Pa',s['max_Pa'],0.,600.)
        if s['region']=='supports':
            gate(s['clock']+' support RMS Pa',s['rms_Pa'],0.,200.)
    for name,value,ref in [('momentum',row,0.),('slip term',slip,target),('Maxwell term',maxwell,-target)]:
        gate('rigid knot '+name+' Pa m',value,ref,.02*abs(target))
    # Project the translated node coordinates at the actual trial receivers.
    s,active,_ = frame(t['x'],t['y'],.03)
    segment = np.searchsorted(KNOT,s,side='right')-1
    np.testing.assert_array_equal(t['node_left'],np.where(active,segment,-1))
    j = segment[active]
    np.testing.assert_allclose(t['xi'][active],(s[active]-KNOT[j])/np.diff(KNOT)[j],atol=3e-14,rtol=0)
    bulk = [float(v) for v in re.findall(r'Nodal momentum tangent, epsilon [^,]+, relative error (\S+)',log)]
    assert len(bulk)>=5 and sum(e<=1e-7 for e in bulk)>=2
    curve = records(case/'output/curve-tangent.csv')['relative_error']
    assert np.any((curve[1:]<=1e-6)&(curve[:-1]<=1e-6))
    write(dest/(case.name+"-metrics.csv"),metrics)
    if any(not r['passed'] for r in metrics):
        diagnose(case,dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case",type=Path)
    p.add_argument("dest",type=Path)
    p.add_argument("--compare",type=Path)
    a=p.parse_args()
    a.dest.mkdir(exist_ok=True,parents=True)
    inspect(a.case,a.dest)
    if a.compare and compare_ranks(a.compare,a.case,a.dest,trial_only=True):
        sys.exit("MPI discrepancy in pre-correction records")
