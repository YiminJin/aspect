"""Use all 20A/B physical gates with explicit level-4 inputs and free references."""
import argparse
from pathlib import Path
import time

import numpy as np

from integrate import configuration, full_plane, loading, prior, recover, table, wide
from chart import columns, peak, G, a, b, eta, Dc
from cost import collect, discarded
from early import match
from report import locations


def rejected_pair(solver, old, pair):
    """Check both constrained equilibria, including physically inadmissible trials.

    A rejected trial can have a negative reaction on an unformed column.
    Check complementarity on the actual permitted set and report that loss
    separately. A negative value is never granted an accepted history here.
    """
    o = solver.o
    dt = pair.end.state.time-old.time
    velocity = pair.mid.state.V
    start = recover(solver, old)
    previous, before = old, start
    live = old.theta > 0
    permitted = columns(old.d, o)[np.arange(len(o.mass))//9 % o.nx]
    nodes, weights = np.polynomial.legendre.leggauss(12)
    result = []
    for side in (pair.mid, pair.end):
        s = side.state
        t = s.time-old.time
        now = recover(solver, s)
        assert np.array_equal(s.birth, old.birth) and np.array_equal(side.lower, s.d == previous.d)
        assert min(s.d-previous.d) >= 0 and max(s.d) < 1 and not s.d[~permitted | ~o.allowed].any()
        margin = now["phase"]/o.mass
        ratio = now["phase"]/o.tol
        free = ~side.lower
        violation = max(peak(ratio[free]), -min(ratio[permitted & side.lower & o.allowed]))
        projected = peak(np.minimum(s.d-previous.d, margin)[o.allowed & permitted])
        assert violation < 1 and projected < 5.e-10
        assert min(margin[~o.allowed]) > 0
        z = t*abs(velocity[live])/Dc
        theta = old.theta[live]*np.exp(-z)+t/2*(weights@np.exp(-np.outer(nodes+1, z)/2))
        assert min(s.theta[live]) > 0 and peak(theta-s.theta[live]) < 1.e-13
        law = eta*s.V[live]+solver.N*a*np.arcsinh(s.V[live]*s.theta[live]**(b/a)*np.exp(.75/a)/2.e-6)
        assert peak(law-s.f[live]) < 1.e-4
        assert peak(s.local-previous.local-abs(now["A"]-before["A"])) < 1.e-15
        assert peak(s.slip-old.slip-t*velocity) < 1.e-15
        assert peak(s.travel-old.travel-t*abs(velocity)) < 1.e-15
        assert peak(now["Q"][:, 1:]-now["Q"][:, :1])*1.e6/G < 1.e-9
        result.append(dict(ratio=violation, projection=projected, margin=min(margin[~permitted & o.allowed]),
                           age=peak(theta-s.theta[live]), law_Pa=peak(law-s.f[live])))
        previous, before = s, now

    du = dt*velocity
    wall = (s.shear-old.shear)*(now["Q"][0, 0]+start["Q"][0, 0])/(2*G)
    assert old.time < prior.T or wall == 0
    defect = wall-sum(now[k]-start[k] for k in prior.storage)-o.ds@(pair.mid.state.f*du)
    polarized = o.ds@((.5*(old.f+s.f)-pair.mid.state.f)*du)
    polarized += o.w@(start["tau"]*now["tau"]*(now["H"]-start["H"]))/(2*G)
    polarized -= now["fracture"]-start["fracture"]
    assert abs(defect-polarized) < 1.e-9
    return [dict(**r, defect=defect, identity=defect-polarized) for r in result]


def compare_native(first, second):
    counts = {}
    for kind in ("step", "high", "rejected"):
        files = sorted(p.name for p in first.glob(kind+"*.bin"))
        assert files == sorted(p.name for p in second.glob(kind+"*.bin"))
        counts[kind] = sum(match(first/name, second/name) for name in files)
    assert (first/"work.txt").read_bytes() == (second/"work.txt").read_bytes()
    print("Exact native values", counts, flush=True)
    return counts


def cumulative_errors(trajectory, expected, clocks):
    """Use the same shared endpoints as the stage comparison.

    Parsing a binary64 timestamp's short decimal spelling directly into
    long double can move a four-ulp pair across the comparison boundary.
    """
    cumulative = dict.fromkeys((*prior.external, "defect"), wide(0))
    defect = wide(0)
    ends = [r for r in clocks if int(r["step"]) and r["stage"] == "end"]
    assert len(trajectory) == len(ends) <= len(expected)
    for row, ref, clock in zip(trajectory, expected, ends):
        assert int(row["step"]) == int(ref["step"]) == int(clock["step"])
        assert float(row["time"]) == float(clock["native"])
        assert float(ref["time"]) == float(clock["independent"])
        for k in cumulative:
            cumulative[k] += wide(ref[k])
        defect += wide(row["defect"])
        if int(clock["common"]):
            diff = {k: wide(row[k])-cumulative[k] for k in prior.external}
            diff.update({k: wide(row[k])-wide(ref[k]) for k in prior.storage})
            diff["defect"] = defect-cumulative["defect"]
            yield dict(step=row["step"], time=row["time"], **diff)


class Review(prior.Review):
    def __init__(self, root, name, spec, ref=None):
        self.folder = self.base = root/name
        self.out = root/"audit"/name
        self.spec = spec
        self.solver = full_plane(spec)
        self.o = self.solver.o
        self.targets = list(spec.targets())
        self.errors, self.results, self.flags = {}, {}, []
        self.energy = prior.ledger(self.base)
        if ref:
            self.ref = ref
            self.expected = table(ref/"audit.csv")[1::2]
            self.events = table(ref/"events.csv")

    def check_stage(self, actual, expected, previous, earlier, repeat):
        s = actual.state
        ref = getattr(expected, self.stage)
        self.record("clocks", step=self.j, stage=self.stage, native=s.time, independent=ref.time,
                    common=int(prior.common(s.time, ref.time)), repeated=int(repeat is not None),
                    difference=s.time-ref.time, max_f=peak(s.f-ref.f))
        return super().check_stage(actual, expected, previous, earlier, repeat)

    def entry(self, pair):
        super().entry(pair)
        for kind in ("high", "rejected"):
            witness = prior.read(self.folder/f"{kind}{self.j:04d}.bin", self.o)
            for side, row in zip(("mid", "end"), rejected_pair(self.solver, self.old, witness)):
                self.record("restricted", step=self.j, stage=side, kind=kind, **row)
        # Independent witnesses use the same sign and tie test on recovered
        # rows. No native labels were provided to the reference integrator.
        high = loading.read(self.ref/f"high{self.j:04d}.npz")[1]
        low = self.oracle(self.j).end
        rows = []
        for s in (low, high):
            labels = np.flatnonzero(s.theta > 0)
            assert np.array_equal(labels, pair.end.labels)
            rows.append(prior.virgin(self.o, pair.end, recover(self.solver, s)["phase"]))
        a0, a1 = rows[0][0], rows[1][0]
        tied = np.intersect1d(rows[0][1], rows[1][1])
        self.record("reference", step=self.j, lo=low.time, hi=high.time, low=a0, high=a1,
                    recovered=" ".join(map(str, tied)), expected=" ".join(map(str, pair.ties)))
        if not (0 <= a0 < 2.e-9 and a1 < 0 and np.array_equal(tied, pair.ties)):
            self.flags.append(("reference witness", self.j, a0, a1))

    def totals(self):
        for row in cumulative_errors(self.results["trajectory"], self.expected, self.results["clocks"]):
            self.record("cumulative", **row)
            if max(abs(row[k]) for k in (*prior.external, *prior.storage, "defect")) > 1.e-9:
                self.flags.append(("cumulative", row["step"], row))

    def write(self):
        for rows in (list(self.errors.values()), self.results.get("differences", [])):
            # Same 36 x 24 physical indexing on all three time schedules.
            locations("A", rows)
        super().write()
        (self.out/"flags.txt").write_text("".join(str(f)+"\n" for f in self.flags))


def segments(root, name, review):
    """Account for a cold restart, excluding any records beyond the parent."""
    original = root/(name+"-sleep")
    if not original.exists():
        return [(name, None)]
    slot = int((original/"restart/last_good_checkpoint.txt").read_text())
    metadata = original/"restart"/f"{slot:02d}"/"metadata.txt"
    parent = int(metadata.read_text().split()[3])-1
    assert parent % 64+1 == slot
    restored = match(root/name/"restored.bin", original/f"step{parent:04d}.bin")
    ledger = prior.ledger(original)
    assert all(np.array_equal(ledger[j], review.energy[j]) for j in range(1, parent+1))
    review.record("recovery", step=parent, slot=slot, values=restored)
    for row in discarded(root, original.name, parent):
        step = row["step"]
        if step in ledger and row["result"] == "solved":
            file = f"step{step:04d}.bin"
            row["equal_values"] = match(original/file, root/name/file)
            assert np.array_equal(ledger[step], review.energy[step])
        review.record("discarded", **row)
    return [(original.name, parent), (name, None)]


def follow(root, name, review, external_parents):
    """Reconstruct completed prefixes while the one ASPECT process runs."""
    from checkpoints import watch
    from monitor import latest, read_work

    first = 0
    grants = {int(row["step"]) for row in review.events}
    while first <= len(review.expected):
        last = min(latest(review), len(review.expected))
        if last == len(review.expected):
            log = (root/"logs"/name).read_text()
            if "Process 0 seconds" not in log:
                time.sleep(10)
                continue
        elif last < first+15:
            time.sleep(20)
            continue
        # Never split an interval sum across a nonshared event endpoint.
        while last in grants:
            last -= 1
        if not external_parents and last >= np.searchsorted(review.targets, 36.9e-6):
            watch(root, name, available=True)
        review.energy.update({int(t[0]): t[1:] for t in read_work(review.folder, last)})
        review.run(first, last, check_comparison=False)
        review.write()
        first = last+1
    if not external_parents:
        watch(root, name, available=True)


def trajectory(root, name, last=None, archive=None, historical=None, stream=False, external_parents=False):
    spec = configuration(name)
    review = Review(root, name, spec, root/"ref"/name)
    if historical:
        review.folder = review.base = historical/name
        review.energy = prior.ledger(review.base)
        review.out = root/"audit"/("original-"+name)
    if stream:
        assert not historical and last is None
        follow(root, name, review, external_parents)
    if last is None:
        last = len(review.expected)
        assert len(list(review.folder.glob("step*.bin"))) == last+1 == len(review.energy)+1
    try:
        if not stream:
            review.run(0, last, check_comparison=False)
        review.totals()
        if archive:
            review.record("identity", **compare_native(review.folder, archive/name))
        if last == len(review.expected) and not historical:
            attempts, cost = collect(root, root, name, segments(root, name, review), 1)
            review.results.update(attempts=attempts, cost=cost)
            assert sum(r["accepted"] for r in attempts) == last
    finally:
        review.write()
    print("Exceptions", len(review.flags), review.flags[:3], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("name", choices=["A", "D"])
    parser.add_argument("--last", type=int)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--historical", type=Path)
    parser.add_argument("--stream", action="store_true")
    parser.add_argument("--external-parents", action="store_true", help="a separate watcher saves restart parents")
    trajectory(**vars(parser.parse_args()))
