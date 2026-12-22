"""Read the checked stage arrays without an intermediate Newton history."""
import numpy as np

from hold_fe import G, restore, trace, wide, same, read
from phase_samples import phases
from stages import State, magnitude
from bundle import decode, equal


def normal_values(o, state, incoming):
    """Reconstruct only the accumulated point diagnostic using the recorded solution.

    Match the two original arithmetic expressions at n and at g/e. The independent
    physical check separately resolves tensor components and the uncondensed load.
    """
    d = o.N@state.d
    H = magnitude*d*(1+d)/(1-d)**2
    Z = state.shear/G*o.metric.cos2 + o.B@state.u
    pressure = o.R*state.f[o.station]
    if incoming:
        return H/(1+H)*(Z-pressure/G)
    tau = (G*Z-pressure)/(1+H)
    return H*tau/G


def states(o,folder,variation=True):
    """Recover g and e with accepted motion, solved phase reactions and material age."""
    h = trace(folder)
    keys = h["keys"]
    with np.load(folder/"fields.npz") as packed:
        mixed = decode(packed["u"])
        rows = decode(packed["rows"])
    assert len(mixed)==len(rows)==len(h["time"])
    previous = restore(folder/"start.npz",o)[0][1]
    for j,(time,d) in enumerate(zip(h["time"],phases(folder),strict=True)):
        values = {}
        for key in ("theta","V","f","slip","travel","birth"):
            a = np.full(o.ns,np.inf if key=="birth" else 0,dtype=wide)
            a[keys] = h[key][j]
            values[key] = a
        s = State(time=float(time),shear=82.e6,u=mixed[j],d=d,local=None,**values)
        if variation:
            if not j%2:
                before = normal_values(o,previous,True)
            current = normal_values(o,s,False)
            s.local = previous.local+abs(current-before)
            before = current
        assert previous.time<time and np.all(d>=previous.d)
        equal(np.packbits(d>previous.d),h["masks"][j,0])
        yield s,rows[j]
        previous = s


def pairs(o,folder):
    """An output frame is a trial only until both rows and work have passed."""
    frames = iter(states(o,folder))
    for g,rg in frames:
        e,re = next(frames)
        yield g,e,rg,re


def test_roundtrip(o,folder):
    count = int(read(folder/"cost.csv")[0]["steps"])
    for j,pair in enumerate(pairs(o,folder),1):
        original = restore(folder/f"pair{j}.npz",o)[0]
        same(pair,original)
    assert j==count
    same(pair,restore(folder/"end.npz",o)[0])
    print("Mixed variables, two reactions, phase, slip, travel, age, local variation and clocks",count)
