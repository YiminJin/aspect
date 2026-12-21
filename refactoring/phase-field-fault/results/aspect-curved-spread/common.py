"""Shared access to the unchanged 20C.2–8 equations and checkpoint readers."""
from pathlib import Path
import sys

import numpy as np

here = Path(__file__).resolve().parent
data = here/"data"
start = data/"start"
prior = here.parent/"aspect-curved-replay"
loading = here.parent/"aspect-curved-loading"
sys.path.insert(0, str(prior))
from cases import ActivationPlane, read, write, root, peak, wide, validate, recover
from stages import Coupled, gate, save, restore, G, Dc, alpha, weight, gamma, eta, a, b, compression
from audit_tr import check_pair, energy
from experiment import same
from evolution import locate
from plane import read as native_read
from check_entry import checks, compare
from entry_limits import limits
from matched_stages import rates, as_trial

# The earlier experiments import several unqualified utility modules.
# Put this experiment and its immediate benchmark first after loading them.
sys.path[:0] = [str(here), str(prior)]
empty = np.empty(0,int)
work = ("external","friction","radiation")
first_time = 5.75e-6


def append_work(ledger, record):
    """Only an endpoint adds to the committed ledger, in J/m."""
    assert int(record["stage"])==1
    return ledger+np.array([record[k] for k in work],wide)


def permissions(o, old, low, high, proposal):
    """Apply the original low/high checks to a dynamic union of tied virgin cells."""
    live = old.theta>0
    width = (high[1].time-low[1].time)/(proposal-old.time)
    assert 0<width<2.e-6
    ties = []
    for pair in (low, high):
        assert all(np.array_equal(s.theta>0, live) for s in pair[:2])
        ties.append(gate(o,live,pair[3])[1])
    ids = np.intersect1d(*ties)
    assert ids.size
    keys = np.flatnonzero((o.meet[ids//9].sum(axis=0).A1>0)&~live)
    assert len(keys)>0
    info = dict(parent=old.time, proposal=proposal, low=low[1].time, high=high[1].time,
                width=width, ties=" ".join(map(str,ids)), keys=" ".join(map(str,keys)))
    spread = 0.
    rebuilt_ties = []
    for pair,label in ((low,"low"),(high,"high")):
        for k,(r,s,_,_,f) in enumerate(check_pair(o,old,pair,recover(o,old),restricted=True)):
            rows = pair[2+k]
            rebuilt = f["phase"]
            if k:
                rebuilt_ties.append(gate(o,live,rebuilt)[1])
            if label=="low":
                spread = max(spread, peak(((rebuilt-rows)/o.mass)[ids]))
            for suffix, residual in (("solved",rows), ("rebuilt",rebuilt)):
                value, tied = gate(o,live,residual)
                assert np.isin(ids,tied).all()
                if k==0 or label=="low":
                    assert value>=0
                else:
                    assert value<0
                if label=="low" and k==1:
                    assert spread<value<2.e-9
                info[f"{label}{k}_{suffix}"] = value
            info[f"{label}{k}_kkt"] = r["ratio"]
    assert np.array_equal(ids,np.intersect1d(*rebuilt_ties))
    info["spread"] = spread
    return keys,info


def mirror_bits(bits):
    """Reversible XOR across the two halves. No symmetry or equality is assumed."""
    half = bits.shape[1]//2
    bits[:,:half] ^= bits[:,::-1][:,:half]


def trace(path):
    """Read native NumPy arrays or their packed ten-byte extended-precision archive."""
    result = {}
    with np.load(path/"history.npz") as z:
        for name,x in z.items():
            if name.endswith("_x87") or name.endswith("_paired80"):
                assert sys.byteorder=="little" and np.finfo(wide).nmant==63
                bits = np.zeros((*x.shape[1:],16),np.uint8)
                bits[...,:10] = np.moveaxis(x,0,-1)
                if name.endswith("_paired80"):
                    mirror_bits(bits)
                result[name.rsplit("_",1)[0]] = bits.view(wide)[...,0]
            else:
                result[name] = x
    if result.pop("identical_travel",False):
        result["travel"] = result["slip"].copy()
    return result
