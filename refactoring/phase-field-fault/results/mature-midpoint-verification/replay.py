"""Check the original fixed-fault inlet and plot the independently predicted DG pulse."""
import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT/"benchmarks/fixed_fault/bulk_stokes_patch"))
from check import advect_shear, dg_field, N, SPEED, stress_stages


def historical(directory, ranks):
    # At t=0 solve the homogeneous RSF row under the 0.02 Pa wall shear.
    # Initialization does not age the material or change its zero stress.
    scale = .002*np.exp(-(.6+.015*np.log(10*.001/.008))/.025)
    lo, hi = 0., 1.
    for _ in range(64):
        v = (lo+hi)/2
        if v+5*.025*np.arcsinh(v/scale) < 3.85-.02:
            lo = v
        else:
            hi = v
    half = .0125/2
    gradient = .02/(.5/1.05) - v
    angle = half*(gradient+v)
    # The zero arriving stress needs no incoming rotation. Equilibrium
    # fixes the stage shear; reflect about it, then apply outgoing half spin.
    shear = 2*(.02+half)
    recovered = shear*np.array([-np.sin(angle),np.sin(angle),np.cos(angle)])
    source = np.broadcast_to(recovered,(2,2,3,3,3))
    # Accepted u_y=gradient*x < 0. Use x transversely and 1-y along the flow.
    # The original top inlet supplies zero throughout both transport legs.
    field = advect_shear(source,-gradient,half,half,
                         lambda x,t: np.zeros((*x.shape,3)))
    def shape(x):
        return np.array([(1-x)*(1-2*x),4*x*(1-x),x*(2*x-1)])
    samples = []
    for rank in range(ranks):
        data = (directory/f"fault-1-{rank}.txt").read_text().splitlines()[1:]
        for row in data:
            cell, q, x, y, _, _, _, _, xx, yy, xy, _ = row.split()
            location = np.array([float(x),1-float(y)])*2
            i,j = np.floor(location).astype(int)
            expected = np.einsum("a,b,abc->c",shape(location[0]-i),shape(location[1]-j),field[i,j])
            measured = np.array([xx,yy,xy],float)
            np.testing.assert_allclose(measured,expected,rtol=1e-8,atol=1e-10)
            samples.append((cell,int(q),expected,measured))
    assert len({(cell,q) for cell,q,_,_ in samples}) == 36
    cell,q,expected,measured = min(samples,key=lambda row: row[:2])
    err = max(np.max(abs(a-b)) for _,_,a,b in samples)
    print(f"historical np={ranks}, recovered xx {recovered[0]:.16g} Pa, {cell} q={q}: "
          f"published xx {measured[0]:.16g}, reference {expected[0]:.16g}, all-sample error {err:.4g} Pa")


def plot(bulk, path):
    # Show the one-sided trace inside each leftmost cell at its three DG nodes.
    response = (dg_field(bulk/"uniform-outgoing-pulse-mature-2","endpoint",2)
                - dg_field(bulk/"uniform-mature-2","endpoint",2))[:,0,:,0,0]
    recovered = (dg_field(bulk/"uniform-outgoing-pulse-mature-2","recovered",2)
                 - dg_field(bulk/"uniform-mature-2","recovered",2))[:,0,:,0,0]
    analytic = (stress_stages("uniform",SPEED,1.)[1]-stress_stages("uniform",SPEED,0.)[1])[:,0,:,0,0]
    y = (np.arange(N)[:,None]+[0,.5,1])/N
    fig, ax = plt.subplots(figsize=(5.1,3.45),layout="constrained")
    ax.plot(y.ravel(),analytic.ravel(),color="#243b58",label="Independent DG")
    ax.plot(y.ravel(),response.ravel(),"o",ms=4,fillstyle="none",color="#b13c28",label="Published, 2 ranks")
    ax.plot(y.ravel(),recovered.ravel(),"--",color="#507850",label="Recovered, 2 ranks")
    ax.set(xlabel="Height along left inlet (m)",ylabel="Change in xx stress (Pa)",xlim=(-.02,1.02))
    ax.legend(frameon=False)
    fig.savefig(path,dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("figure", type=Path)
    args = parser.parse_args()
    for n in (1,2):
        historical(args.work/f"historical-{n}",n)
    plot(args.work/"bulk",args.figure)
