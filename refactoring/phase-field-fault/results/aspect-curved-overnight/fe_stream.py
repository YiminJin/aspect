"""Stage observations and checkpointed TR-BDF2 loading on the fixed independent FE model."""
import csv
import gzip
from pathlib import Path
import resource
import sys
from time import perf_counter

import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "aspect-curved-timing"))
from timing_paths import root, data
from timing_audit import Observer
from stages import (ActivationPlane, Coupled, Unpredicted, gate, keys, tips, G, wide,
                    peak, save, restore, partition, gamma, alpha, Dc, eta)
from incoming_ramp import knots, refine
from experiment import Run, validate, same

base = root / "fe"
empty = np.empty(0, int)
established = np.arange(1154, 1218)
edge = [2746, 2755, 5020, 5029]
fields = ("C", "D", "slip", "theta", "travel", "force", "speed")
work = ("external", "friction", "radiation", "numerical", "obstacle", "raw")


def read(path):
    with (gzip.open(path, "rt") if path.suffix == ".gz" else path.open()) as stream:
        return list(csv.DictReader(stream))


def write(path, rows):
    with (gzip.open(path, "wt") if path.suffix == ".gz" else path.open("w")) as stream:
        writer = csv.DictWriter(stream, sorted(set().union(*rows)), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


class Meter:
    def __init__(self, solver):
        self.start = perf_counter()
        self.solver = solver
        self.audit = 0.
        self.io = 0.

    def cost(self):
        s = self.solver
        return dict(attempts=s.pairs, factors=s.corrections, evaluations=s.iterations,
                    assembly=s.assembly, factor=s.factor, backsolve=s.backsolve,
                    audit=self.audit, io=self.io, elapsed=perf_counter()-self.start,
                    KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def reaction_bins(margins):
    """Positive distant reactions as outward bounds. Close or active rows also retain values."""
    return np.floor(8*np.log2(np.maximum(np.asarray(margins, float), 1.e-30))).astype(np.int16)


def row_data(o, previous, state, reaction, metrics):
    """Keep every original sign plus extended increments and normalized reactions near activity."""
    moving = state.d > previous.d
    assert len(moving) == 7776 and np.all(state.d >= previous.d)
    held = o.allowed & ~moving
    metrics.update(held_min=reaction[held].min(), held_row=np.where(held, reaction, np.inf).argmin(),
                   signed=o.ds @ state.slip, distance=o.ds @ state.travel, local=o.w @ state.local)
    for i in edge:
        metrics[f"r{i}"] = reaction[i]
        metrics[f"inc{i}"] = state.d[i]-previous.d[i]
        metrics[f"d{i}"] = state.d[i]
    return np.packbits([moving, reaction < 0, state.d > 0], axis=1)


def observe(observer, parent, pair, f, verify=False):
    for r, x, z, y in observer.check(parent, pair, f, verify):
        k = r["stage"]
        margin = y["phase"]/observer.full.mass
        masks = row_data(observer.full, parent if k == 0 else pair[0], pair[k], margin, r)
        yield r, x, z, y, masks, margin


def load_ramp(o, name, divisions, shift=0.):
    """Publish one block per original interval. Only completed blocks enter a continuation."""
    folder = base / name
    folder.mkdir(exist_ok=True)
    obs = Observer(o)
    solver = Unpredicted(o)
    old = o.initial_state()
    f = obs.fields(old, True)
    meter = Meter(solver)
    step = 0
    for index, (left, right) in enumerate(zip(knots, knots[1:len(divisions)+1]), 1):
        count = int(divisions[index-1])
        end = folder / f"k{index:03}.npz"
        path = folder / f"log{index:03}.csv.gz"
        grid = list(refine(left, right, count, shift))
        if path.exists():
            rows = read(path)
            assert [float(r["time"]) for r in rows[1::2]] == grid
            step += len(grid)
            old = restore(end, o)[0][1]
            f = obs.fields(old, True)
            continue
        assert old.time == left
        samples, signs, damage, reactions, rows = [], [], [], [], []
        for piece, time in enumerate(grid, 1):
            try:
                pair = solver.trial(old, time, [])
                validate(o, old, pair)
                step += 1
                then = perf_counter()
                for r, x, _, y, masks, margin in observe(obs, old, pair, f, time == right and index in (1, 49, 100)):
                    s = pair[r["stage"]]
                    assert np.array_equal(np.flatnonzero(s.theta), established) and r["minimum"] > 0
                    signs.append(masks)
                    damage.append(s.d)
                    reactions.append(margin)
                    samples.append(x[:, 98:162])
                    r.update(knot=index, step=step, run=name, common=int(time == right and r["stage"]))
                    rows.append(r)
                meter.audit += perf_counter()-then
                old, f = pair[1], y
                if count >= 256 and piece % 32 == 0 and time != right:
                    then = perf_counter()
                    save(folder/f"anchor{index:03}_{piece:04}", pair, empty)
                    meter.io += perf_counter()-then
            except Exception:
                if samples:
                    save(folder/"failed", pair, empty)
                raise
        then = perf_counter()
        save(end.with_suffix(""), pair, empty)
        d, R = np.array(damage), np.array(reactions)
        keep = (d.max(axis=0) > 0) | (R.min(axis=0) < 1.e-3)
        np.savez_compressed(folder/f"obs{index:03}", x=samples, signs=signs,
                            bins=reaction_bins(R), indices=np.flatnonzero(keep), d=d[:, keep], R=R[:, keep].astype(float))
        meter.io += perf_counter()-then
        cost = meter.cost()
        rows[-1].update(cost)
        tmp = folder / "progress.csv.gz"
        write(tmp, rows)
        tmp.replace(path)
        print(name, index, step, time, peak(old.V), cost["factors"], round(cost["elapsed"], 2),
              round(cost["audit"], 2), cost["KiB"], flush=True)


if __name__ == "__main__":
    name, count, *offset = sys.argv[1:]
    load_ramp(ActivationPlane(), name, np.full(100, int(count)), float(offset[0]) if offset else 0.)
