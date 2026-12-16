"""Check rounded targets and tabulate differences on coincident cuts and times."""
import csv
from pathlib import Path
import shutil
import sys
import numpy as np
from space import ref, peak


def load(path):
    with path.open() as src:
        return list(csv.DictReader(src))


def subset(rows, **filters):
    return [r for r in rows if all(r[key] == str(value) for key, value in filters.items())]


def profile(rows, field, **filters):
    points = subset(rows, **filters)
    assert len(points) == 41
    assert peak(np.array([float(r["s"]) for r in points])-.005*np.arange(-20, 21)) < 1.e-14
    return np.array([float(r[field]) for r in points])


def rms(x):
    return np.sqrt(np.mean(x*x))


def summarize(data):
    locked = load(data/"central.csv")
    fitted = load(data/"fitted.csv")
    probes = load(data/"probes.csv")
    runs = load(data/"runs.csv")
    strong = load(data/"strengthening.csv")
    points = load(data/"strengthening_probes.csv")
    spaces = ["coarse", "interior", "edge", "uniform"]
    comparisons = []
    for n, marked in [(32, 40), (40, 50), (48, 60)]:
        for name in ("interior", "edge"):
            row, = subset(load(data/"locked.csv"), n=n, space=name)
            assert int(row["marked"]) == marked
        for field in ("locked_MPa", "intact_MPa"):
            coarse, interior, edge, uniform = [profile(locked, field, n=n, space=s) for s in spaces]
            change = rms(coarse-uniform)
            comparisons.append(dict(n=n, field=field, rms_MPa=change,
                interior_rms_MPa=rms(interior-uniform), edge_rms_MPa=rms(edge-uniform),
                interior_closed=1-rms(interior-uniform)/change, edge_closed=1-rms(edge-uniform)/change))
    ref.table(data/"gaps.csv", comparisons)

    fit = []
    for n in (32, 48, 64, 96):
        base = profile(fitted, "locked_MPa", n=n, order=8)
        for comparison in ("finer", "cartesian", "higher"):
            if comparison == "cartesian":
                other = profile(locked, "locked_MPa", n=n if n<64 else n//2,
                                space="coarse" if n<64 else "uniform")
            elif comparison == "higher":
                if n != 64:
                    continue
                other = profile(fitted, "locked_MPa", n=n, order=10)
            else:
                if n == 96:
                    continue
                other = profile(fitted, "locked_MPa", n={32:48, 48:64, 64:96}[n], order=8)
            fit.append(dict(n=n, other=comparison, mean_MPa=np.mean(other-base),
                            rms_MPa=rms(other-base), max_MPa=peak(other-base)))
    ref.table(data/"alignment.csv", fit)

    targets = [(.0137, 3.340542, 3.134849, .588863, .551636),
               (.0100, 15.082750, 14.145137, 2.797430, 2.639516),
               (.0090, 23.453427, 22.123754, 4.191870, 3.994417)]
    for a, *values in targets:
        for i, n in enumerate((16, 32)):
            key = dict(n=n, a=a, split=32, order=8)
            row, = subset(runs, **key)
            at_probe = profile(probes, "slip_um", **key)[25]
            assert abs(float(row["work"])-values[i]) < 5.e-7
            assert abs(at_probe-values[2+i]) < 5.e-7
    checks = []
    for i, name in enumerate(spaces):
        key = dict(space=name, order=4)
        low, = subset(strong, **key)
        high, = subset(strong, space=name, order=5)
        assert abs(float(low["work"])-[3.134849, 3.133858, 2.940715, 2.940090][i]) < 5.e-7
        changes = dict(work=abs(float(low["work"])-float(high["work"])))
        for field in ("slip_um", "age_s", "density_J_m2"):
            changes[field] = peak(profile(points, field, **key)-profile(points, field, space=name, order=5))
        checks.append(dict(space=name, **changes))
        assert max(changes.values()) < 1.e-7
    ref.table(data/"panels.csv", checks)

    # Retain signs for the shoulders. Compute spatial changes across all 41 sites.
    spatial = []
    for source, positions, a in [(strong, points, .0137), (runs, probes, .009)]:
        for name in spaces:
            key = dict(order=4, space=name)
            row, = subset(source, **key)
            uniform, = subset(source, order=4, space="uniform")
            change = dict(work=float(row["work"]), delta_work=float(row["work"])-float(uniform["work"]))
            for field in ("slip_um", "age_s", "density_J_m2" if a == .0137 else "density"):
                values = profile(positions, field, **key)
                diff = values-profile(positions, field, order=4, space="uniform")
                for where, index in zip(("left", "center", "right"), (15, 20, 25)):
                    change[where+"_"+field.split("_")[0]] = values[index]
                change["max_delta_"+field.split("_")[0]] = peak(diff)
            spatial.append(dict(a=a, space=name, **change))
    ref.table(data/"shoulders.csv", spatial)


def companion(root, data):
    """Optional comparison to the printed values from the supplied script."""
    locked = load(data/"locked.csv")
    central = load(data/"central.csv")
    checks = []
    for line in (root/"locked.log").read_text().splitlines():
        words = line.split()
        if words[2] != "rows":
            continue
        key = dict(n=words[0], space=words[1])
        row, = subset(locked, **key)
        assert (row["rows"], row["marked"]) == (words[3], words[5])
        diffs = [float(row["locked_MPa"])-float(words[-4]), float(row["intact_MPa"])-float(words[-1]),
                 profile(central, "locked_MPa", **key)[25]-float(words[-7])]
        assert peak(diffs) < 1.e-9
        checks.append(dict(**key, locked_MPa=diffs[0], intact_MPa=diffs[1], probe_MPa=diffs[2]))
    assert len(checks) == 12
    ref.table(data/"companion.csv", checks)
    rows = []
    for line in (root/"history.log").read_text().splitlines():
        if not line.startswith("history "):
            continue
        words = line.split()
        n, space = words[1:3]
        work, slip = float(words[4]), float(words[7])
        if n == "32":
            row, = subset(load(data/"strengthening.csv"), order=4, space=space)
            value = profile(load(data/"strengthening_probes.csv"), "slip_um", order=4, space=space)[25]
            assert abs(work-float(row["work"])) < 1.e-9 and abs(slip-value) < 1.e-9
        rows.append(dict(n=n, space=space, work=work, slip_um=slip))
    assert len(rows) == 6
    ref.table(data/"companion_history.csv", rows)


def collect(root, data):
    data.mkdir(exist_ok=True)
    for key in ("bounds", "scalar", "fitted", "fitted_cost"):
        shutil.copyfile(root/(key+".csv"), data/(key+".csv"))
    for dest, source, folders in [
            ("locked", "locked", ["l32", "l40", "l48"]),
            ("central", "central", ["l32", "l40", "l48"]),
            ("strengthening", "history", ["h32", "higher"]),
            ("strengthening_probes", "passive", ["h32", "higher"]),
            ("direct", "direct", ["r16", "r32"]),
            *((key, key, ["r16", "r32", "weak-edge"]) for key in ("runs", "phases", "probes"))]:
        rows = [row for path in folders for row in load(root/path/(source+".csv"))]
        ref.table(data/(dest+".csv"), rows)
    summarize(data)
    time = []
    for split in (16, 32):
        def trace(n):
            return np.load(root/"r16"/f"cartesian-0.009-{n}.npy")
        coarse = trace(split)
        fine = trace(2*split)[1::2]
        error = abs(coarse-fine)
        start = 9*split-1
        unload = (coarse[-1, 0]-coarse[start, 0])-(fine[-1, 0]-fine[start, 0])
        time.append(dict(split=split, final_work=error[-1, 0], unloading_work=abs(unload),
                         final_slip_um=error[-1, 1], final_age_s=error[-1, 2], max_work=peak(error[:, 0]),
                         max_rate_um_s=peak(error[:, 3]), probe_slip_um=peak(error[:, 4:45]),
                         probe_age_s=peak(error[:, 45:]), unload_rate_um_s=peak(error[start:, 3])))
    ref.table(data/"time.csv", time)


if __name__ == "__main__":
    collect(Path(sys.argv[1]), Path(sys.argv[2]))
    if "--companion" in sys.argv:
        companion(Path(sys.argv[1]), Path(sys.argv[2]))
