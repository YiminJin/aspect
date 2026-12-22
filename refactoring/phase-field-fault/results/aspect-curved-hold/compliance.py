"""Reassemble the closest relative compliance check from a retained native state."""
from pathlib import Path

import numpy as np

from hold_fe import ActivationPlane, read, trace
from hold_witness import read_saved
from precise_rays import Chart, mp


def exact(number):
    numerator,denominator = number.as_integer_ratio()
    return mp.mpf(numerator)/denominator


def check():
    here = Path(__file__).resolve().parent
    folder = here/"data/native/coarse10"
    o = ActivationPlane()
    native = read_saved(folder/"pair14.bin.gz",o).mid
    h = trace(folder)
    assert native.s.time==h["time"][26]
    live = h["keys"][h["theta"][26]>0]
    gap = h["C"][26,h["theta"][26]>0]/native.C[live]-1
    k = np.argmax(abs(gap))
    key = live[k]
    assert key==726 and abs(gap[k])<1.e-11
    assert str(abs(gap[k]))==read(folder/"stages.csv.gz")[26]["capacity"]

    # The cut intersects just one cell with any nonzero coefficient.
    sl = slice(o.first[key],o.first[key+1])
    cells = np.unique(o.cell[sl])
    damaged = np.flatnonzero(native.s.d.reshape(-1,9).any(axis=1))
    cell, = np.intersect1d(cells,damaged)
    assert cell==335 and np.flatnonzero(native.s.d[9*cell:9*cell+9]).tolist()==[8]
    amplitude = exact(native.s.d[9*cell+8])
    table = np.loadtxt(folder/"section726.txt")
    assert np.all(table[:,1]==key) and np.array_equal(table[:,0],np.arange(sl.start,sl.stop))
    chart = Chart()
    G = mp.mpf(80_000_000_000)/3
    C = exact(native.C[key])

    def compliance(order,substitute=""):
        total = mp.zero
        for j,point in enumerate(chart.samples(key,order=order)):
            index,span,u,_,v,_,_,_,_,_,line,R,_,_ = point
            if index!=cell:
                continue
            if substitute:
                assert order==6 and table[j,2]==span
                if "x" in substitute:
                    u = exact(table[j,4])
                if "y" in substitute:
                    v = exact(table[j,5])
                if "w" in substitute:
                    line = exact(table[j,7])*R
            phase = amplitude*u*u*v*v
            H = (2*G*60_000/85_000_000**2)*phase*(1+phase)/(1-phase)**2
            total += line*R/G*H/(1+H)
        return total

    reference = compliance(20)
    assert abs(compliance(12)/reference-1)<mp.mpf("1e-35")
    assert abs(compliance(6)/reference-1)<mp.mpf("1e-22")
    assert abs(reference/C-1)<mp.mpf("1e-11")
    assert abs(compliance(6,"xyw")/C-1)<mp.mpf("1e-14")
    print("Station",key,"time",native.s.time,"coefficient",cell*9+8)
    print("C native m/Pa",mp.nstr(C,21),"independent",mp.nstr(reference,21))
    for change in ("","x","y","w","xy","xyw"):
        trial = compliance(6,change)
        print(change or "unchanged",mp.nstr(trial/C-1,12),mp.nstr(trial/reference-1,12))


if __name__=="__main__":
    check()
