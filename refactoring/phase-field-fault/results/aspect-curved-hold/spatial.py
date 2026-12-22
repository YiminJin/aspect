"""Start from the physical seed on each grid. Keep the loading clocks independent of the mesh."""
import argparse
import numpy as np

from hold_fe import ActivationPlane, solve, state, root, targets, write, wide

# Times in ns. The 5.75 and 8 µs breaks preserve the two measurement origins.
blocks = [(750,48),(4500,30),(5500,8),(5750,16),(6250,32),(6750,32),
          (7250,32),(7750,32),(8000,16),(8050,4),(8500,18),(9000,20),
          (10000,20),(11000,20),(12000,20),(13000,20)]


def seed(o):
    # Independent radial obstacle sampled at the nine local Bernstein coefficient positions.
    x = (np.arange(o.nx)[:,None]+np.arange(3)/2-o.nx/2)*(.75/o.nx)
    y = (np.arange(o.ny)[:,None]+np.arange(3)/2-o.ny/2)*(.50/o.ny)
    radius2 = x[None,:,None,:]**2+y[:,None,:,None]**2
    core = .2*np.maximum(0,1-radius2/.078125**2)**2
    assert np.max(abs(core.ravel()-o.core))<1.e-15
    ratio = o.violation(o.base,o.core,o.direct(o.base))
    assert ratio<1 and abs(np.sum(o.w,dtype=wide)-.375)<1.e-14
    initial = o.initial_state()
    assert np.array_equal(initial.theta,o.live(o.base)) and np.all(initial.slip==0)
    return dict(nx=o.nx,ny=o.ny,stations=o.ns,points=len(o.w),active=sum(initial.theta>0),
                seed_radius=.078125,peak=max(o.core),kkt=ratio,area=np.sum(o.w,dtype=wide),
                edge=o.ds@(initial.theta>0)/2)


def trajectory(tag, n, order, first, last, refinement, nested, previous):
    o = ActivationPlane(order,order,n=n)
    path = root/tag
    path.mkdir(exist_ok=True)
    geometry = seed(o)
    print(tag,geometry,flush=True)
    if first==1:
        write(path/"seed.csv",[geometry])
        np.savez_compressed(path/"grid",x=o.rays.foot*.0625,ds=o.ds,d=o.base,core=o.core)
    else:
        with np.load(path/"grid.npz") as f:
            assert np.array_equal(f["ds"],o.ds) and np.array_equal(f["d"],o.base)
    for j in range(first,last+1):
        end,count = blocks[j-1]
        source = "initial" if j==1 else f"{tag}/{j-1:02}"
        incoming = state(o,previous if j==first and previous else source)
        left = incoming[0][1].time
        assert left==(0 if j==1 else blocks[j-2][0]/1.e9)
        times = list(targets(left,end/1.e9,count*refinement,nested))
        solve(o,f"{tag}/{j:02}",incoming,times)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("cells_per_length",type=int,choices=(3,4))
    parser.add_argument("order",type=int)
    parser.add_argument("first",type=int)
    parser.add_argument("last",type=int)
    parser.add_argument("--refine",type=int,default=1)
    parser.add_argument("--nested",action="store_true")
    parser.add_argument("--previous",help="A failed request completed with shorter initial steps.")
    a = parser.parse_args()
    trajectory(a.name,a.cells_per_length,a.order,a.first,a.last,a.refine,a.nested,a.previous)
