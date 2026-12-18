"""Identity, release, contact, queue and retry tests for the two hypotheses."""
from dataclasses import replace
import resource
import sys
import time

import numpy as np

from hypotheses import root, case, history, equal, loading, native, previous, offsets
from match import fingerprint
from native import table, save, peak
from restart import chronology
from release import replay as replay_release
sys.path.insert(0, str(native.prior))
from checks import variations


def directory(spec):
    output = root/"checks"/spec.name
    output.mkdir(exist_ok=True, parents=True)
    return output


def check_prefix(grid, spec, source):
    unit = history(case(grid,"I",1))[0]
    first = table(source/"events.csv")[0]
    assert first == table(unit/"events.csv")[0]
    step = int(first["step"])
    if source != unit:
        for j in range(1,step+1):
            file = f"step{j:04d}.npz"
            equal(source/file, unit/file, skip_case=True)
        equal(source/f"high{step}.npz", unit/f"high{step}.npz", skip_case=True)
    parent = loading.read(source/f"step{step:04d}.npz")[1]
    mid, end = loading.read(source/f"step{step+1:04d}.npz")
    new = (parent.theta == 0) & (mid.theta > 0)
    assert new.sum() == 8 and (mid.birth[new] == parent.time).all()
    summary = dict(step=step, low=parent.time, high=first["hi"], row=first["row"],
                   column=first["column"], newborn=int(new.sum()))
    for key, state in (("mid",mid), ("end",end)):
        h = state.time-parent.time
        x = abs(mid.V)*h/loading.Dc
        source_term = h*np.divide(-np.expm1(-x), x, out=np.ones_like(x), where=x != 0)
        initial = (state.theta-source_term)*np.exp(x)
        existing = parent.theta > 0
        err = max(peak(initial[new]-spec.birth_age), peak(initial[existing]-parent.theta[existing]))
        assert err < 1.e-13
        summary[key+"_initial"] = err
    return summary


def restart(spec, source, step):
    record = replay_release(spec, source, step)
    split = root/"restart"/spec.name/"forced/split0.npz"
    for other in (replace(spec, mode="I", z=0.), replace(spec,z=np.nextafter(spec.z,0.).item()),
                  spec.control):
        try:
            loading.restore(other, split)
        except ValueError:
            continue
        raise AssertionError("mixed restore")
    # Restore far into the wake, past the decay of the initial contribution.
    op = spec.plane()
    files = sorted(source.glob("step*.npz"))
    old, release, queue = loading.restore(spec, files[-2])
    solver = loading.Bordered(op, spec.pressure_MPa)
    trial = solver.trial(old,queue[0],spec.shear(queue[0]),release)
    assert all(loading.same(x,y) for x,y in zip(trial,loading.read(files[-1])))
    wake = (old.birth > 0) & (old.theta > 0) & (np.exp(-old.travel/loading.Dc) < .01*old.theta)
    assert wake.any()
    return dict(**record, other_refused=3, late_time=old.time, decayed=int(wake.sum()))


def inspect(grid, spec):
    source, written = history(spec)
    files = sorted(source.glob("step*.npz"))
    dest = directory(spec)
    start = time.process_time()
    meta = fingerprint(spec, source, written, files)
    queue = chronology(source.parent.parent, written)
    initial = loading.restore(written, source.parent.parent/"work"/written.name/"start.npz")[0]
    assert loading.same(initial, loading.State.initial(spec.plane()))
    prefix = check_prefix(grid, spec, source)
    if grid == "3" and spec.mode == "P" and spec.z == offsets()[.1]:
        record = restart(spec,source,prefix["step"])
        save(dest/"restart.csv",[record])
    cost, = table(source/"cost.csv")
    assert int(float(cost["accepted"])) == queue["steps"]
    save(dest/"paths.csv", [dict(**meta, grid=grid, mode=spec.mode, k=spec.birth_age,
                                 z=spec.z, reused=int(written != spec), **prefix, **cost,
                                 remaining=queue["remaining"], pending=queue["release"],
                                 check_cpu=time.process_time()-start)])
    return files


def probe(spec):
    """Run the prior signed row and energy tests on the unchanged native files."""
    source, written = history(spec)
    dest = directory(spec)
    start = time.process_time()
    # Archive probes read the old immutable identity and solve the same I
    # equations. No archived payload can be restored into a P hypothesis.
    if written != spec:
        assert spec.mode == "I" and not spec.z
        assert written == spec.control and spec.birth_age == 1 or written.birth_age == spec.birth_age
        class Archived:
            identity = written.identity
            plane = spec.plane
            name = spec.name
            pressure_MPa = spec.pressure_MPa
            shear = spec.shear
        observer = Archived()
    else:
        observer = spec
    rows = list(variations(source, observer))
    assert len(rows) == 2*len(table(source/"events.csv"))
    assert all(r["ties"] == 1 and r["born"] == 8 and
               abs(r["exact"]-r["raw"]) < r["tolerance"] for r in rows)
    save(dest/"brackets.csv",rows)
    save(dest/"probe_cost.csv",[dict(cpu=time.process_time()-start,
                                     peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)])
