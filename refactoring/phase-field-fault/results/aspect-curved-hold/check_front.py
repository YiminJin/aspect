"""Independent geometry challenges, including face-only losses of connectivity."""
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np

from front import front, check, first_below, entrance
here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/"prescribed-curved-growth"))
from chart import guide, ell


def domain(nx):
    ny = nx*2//3
    def axis(n):
        return SimpleNamespace(edges=(np.arange(n+1)-n/2)*(.75/nx),h=.75/nx)
    return SimpleNamespace(nx=nx,ny=ny,x=axis(nx),y=axis(ny),shape=(ny,nx,3,3))


def manufactured(nx):
    o = domain(nx)
    assert abs(first_below([.03,-.08,.08],.02)-(.5-np.sqrt(.125)))<1.e-14
    # Missing a single incident trace must stop the component even if
    # every subsequent sample passes and the other half is unbroken.
    field = np.full(o.shape,.05)
    field[o.ny//2-1,o.nx//2+2,2,:] = 0
    assert front(field,nx,1)[0][-1]==2*o.x.h
    assert front(field,nx,-1)[0][-1]==.375
    if nx==48:
        field.fill(.05)
        field[o.ny//2-1,o.nx//2+6,2,0] = 0
        assert front(field,nx,1)[0][-1]==entrance
    # An exact piecewise affine field with a crossing strictly in the bend.
    x = abs(o.x.edges[:-1,None]+np.arange(3)*o.x.h/2)
    y = abs(o.y.edges[:-1,None]+np.arange(3)*o.y.h/2)
    location = 2.35*ell
    intercept = .020+.10*location+.12*guide(location)[0]
    field = intercept-.10*x[None,:,None,:]-.12*y[:,None,:,None]
    for side in (-1,1):
        along,_,across = front(field,nx,side)
        assert abs(along[-1]-location)<2.e-15
        assert abs(across[-1]-(intercept-.020)/.12)<2.e-15
    print(nx,"manufactured and independent bounds",check(o,field))


def compare(file):
    with np.load(file) as f:
        d = f["ed"] if "ed" in f else f["d"]
        stages = [f["md"],d] if "md" in f else [d]
    nx = {36*24*9:36,48*32*9:48}[d.size]
    o = domain(nx)
    discrepancy = max(check(o,stage) for stage in stages)
    x,s,y = front(d,nx,1)
    print(*Path(file).parts[-3:],nx,"max gap m",discrepancy,
          "positive s and y mm at .010 and .020",*(a[[0,-1]]*1000 for a in (s,y)))
    if "aspect-curved-spread" in str(file) and Path(file).parent.name=="45":
        assert abs(x[-1]-.07651)<.00001


if __name__=="__main__":
    for n in (36,48):
        manufactured(n)
    for file in sys.argv[1:]:
        compare(Path(file))
