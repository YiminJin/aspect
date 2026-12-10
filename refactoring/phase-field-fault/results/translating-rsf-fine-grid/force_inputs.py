"""Attribute the rigid midpoint row to its incoming histories on the saved receiver measure."""
import argparse
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "benchmarks/growing_fault/nodal_friction"))
from check import records, shards, write
from check_finite_slip import frame, knot_test, mesh_dimensions, reference, rigid_trial
from finite_slip import bubble, moments
from signed_reference import integrate
from run import B, G, H


def compare(case, dest):
    trial = shards(case/"output", "trial-*.csv", ["cell", "q"])
    knot = records(case/"output/knot-momentum.csv")[0]
    grid = mesh_dimensions(case)
    cell, grad = knot_test(knot, trial, .03, grid)
    target = bubble(.03, grid)
    _, _, shapes = frame(trial["x"], trial["y"], .03)
    force, _ = integrate(moments(12)[1])
    phi, _, tau, strain = reference(trial["x"], trial["y"], .03, force)
    rows = []
    for name, exact_tau, exact_pair in [("measured",False,False), ("exact stress",True,False),
                                       ("exact phase and strain",False,True), ("all exact",True,True)]:
        parent = tau if exact_tau else trial["parent_tau"]
        rate = rigid_trial(phi if exact_pair else trial["phi"], parent,
                           strain if exact_pair else trial["parent_a"], trial["area"], shapes, True)
        if name == "measured":
            np.testing.assert_allclose(rate, trial["rate"], rtol=1e-9, atol=1e-10)
        slip = G*B*H*(grad@rate[cell])
        maxwell = -B*(grad@parent[cell])
        stress = B*parent-G*B*H*rate
        rows.append(dict(inputs=name,slip=slip,maxwell=maxwell,total=slip+maxwell,
                         slip_error=slip-target,maxwell_error=maxwell+target,total_error=slip+maxwell,
                         peak_Pa=np.max(np.abs(stress-2500.))))
    interaction = {key: rows[3][key]-rows[2][key]-rows[1][key]+rows[0][key]
                   for key in rows[0] if key != "inputs"}
    write(dest, rows+[dict(inputs="interaction",**interaction)])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case",type=Path)
    p.add_argument("csv",type=Path)
    args = p.parse_args()
    compare(args.case,args.csv)
