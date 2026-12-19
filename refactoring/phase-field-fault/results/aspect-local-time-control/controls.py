"""Two algebraic controls and a count of the archived fixed-grant work."""
import csv
import gzip

import numpy as np

from cases import configuration, full_plane, loading, previous, prior, root, source, table


def archived(name):
    with gzip.open(previous/"data"/("independent-"+name+".csv.gz"), "rt") as stream:
        return list(csv.DictReader(stream))


def fixed_grant():
    totals, pieces = archived("totals"), archived("partitions")
    solver = full_plane(configuration("A"))
    stop = 39.25e-6
    rows = []
    for family, n in (("whole", 64), ("first", 64), ("whole", 4)):
        def include(r):
            return r["event"] == "351" and r["family"] == family and int(r["n"]) == n and float(r["end"]) <= stop
        steps = [r for r in pieces if include(r)]
        item, = [r for r in totals if include(r) and r["point"] == "s231" and float(r["end"]) == stop]
        assert float(steps[-1]["end"]) == stop and not any(int(r["grant"]) or int(r["cut"]) for r in steps)
        folder = source/"windows"/f"w351-{family}-{n}"
        costs = table(folder/"cost.csv")
        lower = [r for r in costs if float(r["time"]) <= stop][-1]
        upper = next(r for r in costs if float(r["time"]) >= stop)
        # The original timer flushes only every 25 steps. Recount the few
        # corrections from the closer boundary and check all saved fields.
        target = len(steps)
        mark = min((lower, upper), key=lambda r: abs(int(r["step"])-target))
        origin = int(mark["step"])
        before = solver.corrections
        for j in range(min(origin, target)+1, max(origin, target)+1):
            old = loading.read(folder/f"step{j-1:04d}.npz")[1]
            mid, end = loading.read(folder/f"step{j:04d}.npz")
            trial = solver.trial(old, end.time, end.shear)
            for actual, saved in zip(trial, (mid, end)):
                assert all(np.array_equal(value, getattr(saved, k)) for k, value in vars(actual).items())
        count = int(mark["corrections"])+np.sign(target-origin)*(solver.corrections-before)
        slip = float(item["slip"])
        if not rows:
            reference = slip
        rows.append(dict(family=family, n=n, start=item["start"], end=item["end"], slip=slip,
                         relative=slip/reference-1, pieces=target, stages=2*target, corrections=count,
                         wall_lower=lower["wall"], wall_upper=upper["wall"], recount=abs(target-origin)))
    return rows


def swap():
    proposals = [q for q in table(previous/"data/reactions.csv") if q["solver"] == "ASPECT"
                 and q["row"] == "3635" and float(q["time"]) == 43.75e-6]
    a, b = [next(q for q in proposals if q["branch"] == case)
            for case in ("original", "w399-incoming-1")]
    for surface in (a, b):
        for load in (a, b):
            p, c, m = float(surface["penalty"]), float(surface["consistency"]), float(load["mechanical"])
            residual = 1+p+c-m
            if surface is load:
                assert abs(residual-float(surface["residual"])) < 1.e-14
            yield dict(faces=surface["branch"], load=load["branch"], penalty=p, consistency=c,
                       mechanical=m, residual=residual)


if __name__ == "__main__":
    prior.save(root/"swaps.csv", list(swap()))
    prior.save(root/"fixed.csv", fixed_grant())
