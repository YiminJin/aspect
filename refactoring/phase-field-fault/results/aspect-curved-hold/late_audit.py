"""Independent terminal check on the nominal mesh, using only the raw end states and ledgers."""
from pathlib import Path
import csv
import gzip
import sys

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

here = Path(__file__).resolve().parent
h = .75/36
entrance = .09375
length = .15625


def height(x):
    t = np.clip((x-entrance)/length,0.,1.)
    return 1.28*length*(t**3/3-t**4/2+t**5/5)


def arc(x):
    if x<=entrance:
        return x
    def density(a):
        t = (a-entrance)/length
        return np.hypot(1,1.28*t**2*(1-t)**2)
    assert x<entrance+length
    return entrance+quad(density,entrance,x,epsabs=1.e-14)[0]


def connected(coefficients,side):
    """Scan both incident polynomials on each flat interval and bracket the first exit."""
    cells = coefficients.astype(float).reshape(24,36,3,3)
    if side<0:
        cells = np.flip(cells)
    # Convert each quadratic from Bernstein to powers before restricting.
    basis = np.array([[1.,-2,1],[0,2,-2],[0,0,1]])
    for i in range(10):
        a,b = i*h,(i+1)*h
        limits = [a,entrance,b] if a<entrance<b else [a,b]
        for left,right in zip(limits,limits[1:]):
            above = basis.T@cells[12,18+i]@basis
            below = basis.T@cells[11,18+i]@basis

            def residual(x):
                u = (x-a)/h
                v = np.polynomial.polynomial.polyval2d(height(x)/h,u,above)
                if right<=entrance:
                    other = np.polynomial.polynomial.polyval2d(np.ones_like(x),u,below)
                    v = np.minimum(v,other)
                return v-.020

            sample = np.linspace(left,right,513)
            missed = np.flatnonzero(residual(sample)<0)
            if len(missed):
                j = missed[0]
                return left if not j else brentq(residual,sample[j-1],sample[j],xtol=1.e-15)
    raise AssertionError("Front lies outside the terminal control interval")


def reduced(name,table,time,side):
    with gzip.open(here/"summary"/name/(table+".csv.gz"),"rt") as stream:
        row, = [r for r in csv.DictReader(stream) if float(r["time"])==time and
                int(r["side"])==side and r.get("birth","later")=="later"]
        return row


def confirm(name,block,folder,stations,writer):
    with np.load(folder/"end.npz") as state, np.load(folder/"ledger.npz") as ledger:
        time = float(state["etime"])
        slip,travel = state["eslip"],state["etravel"]
        birth = state["ebirth"]
        live = state["etheta"]>0
        assert np.array_equal(live,np.isfinite(birth))
        assert state["eshear"]==82.e6
        assert np.all(travel>=np.abs(slip)-1.e-15)
        for side in (-1,1):
            x = connected(state["ed"],side)
            distance = arc(x)
            outward = side*stations["x_m"]
            new = live & (birth>=8.e-6) & (outward>entrance) & (outward<=x)
            joint = new & (slip>=1.e-8) & (travel>=1.e-6)
            ds = stations["ds_m"][joint]
            area = ds.sum()
            loss = ds@ledger["areas"][0,joint]
            curve = reduced(name,"curve",time,side)
            later = reduced(name,"birth",time,side)
            assert abs(distance-float(curve["s200"]))<1.e-12
            assert len(ds)==int(later["joint_count"])
            assert abs(area-float(later["joint_length"]))<1.e-14
            assert abs(loss-float(later["joint_work"]))<1.e-12
            writer.writerow((name,block,side,time,format(distance,".15g"),len(ds),
                             format(area,".15g"),format(loss,".15g")))


if __name__=="__main__":
    stations = np.genfromtxt(here.parent/"aspect-curved-replay/data/sections.csv",names=True,delimiter=",")
    assert np.array_equal(stations["key"],np.arange(len(stations)))
    x = stations["x_m"]
    assert np.max(abs(np.sign(x)*height(abs(x))-stations["y_m"]))<1.e-14
    writer = csv.writer(sys.stdout,lineterminator="\n")
    writer.writerow(("path","block","side","time_s","front_m","joint_count","joint_m","friction_J_per_m"))
    for name in ("native","coarse","fine"):
        for block in ((7,16) if name=="native" else (7,16,23)):
            tag = ("coarse" if name=="native" else "")+f"{block:02}"
            confirm(name,block,here/"data"/name/tag,stations,writer)
