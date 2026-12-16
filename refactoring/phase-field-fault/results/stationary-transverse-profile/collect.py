"""Collect measured outputs and verify the full-precision comparisons."""
import csv
from pathlib import Path
import shutil
import sys
import numpy as np
from mechanics import beta4, c, central, orders, peak, previous, table
from transient import Operator, sites

grid = np.isclose(sites/.005, np.round(sites/.005))
patch = grid & (abs(sites)<=.1)
assert peak(sites[patch]-central) < 1.e-14


def read(path):
    with path.open() as file:
        return list(csv.DictReader(file))


class Run:
    def __init__(self, folder, row, pieces):
        self.key = row["run"]
        self.row = row
        self.n, self.split = int(row["n"]), int(row["split"])
        self.name = row["driving"]
        self.scale = float(row["scale_m"])
        self.a = float(row["a"])
        self.phases = {f"to{p['end_D']}D": float(p["work"]) for p in pieces if p["run"] == self.key}
        assert len(self.phases)==4 and abs(sum(self.phases.values())-float(row["work"])) < 1.e-10
        with np.load(folder/(self.key+".npz")) as values:
            self.fields, self.clocks, self.face = values["fields"], values["clocks"], values["face"]
        self.points = self.fields[:len(sites)]
        assert len(self.clocks) == 52 and int(row["exceeds"]) == (float(row["travel"])>.25)
        assert float(row["section_um"]) < 1.e-11

    def summary(self):
        # Compare a fixed set of observation points even when the active
        # quadrature labels move, e.g. between Q4 and Q8 on one mesh.
        i = np.argmax(self.points[:, 2])
        j = np.argmax(self.points[:, 4])
        return dict(**self.row, **self.phases, fixed_peak_um_s=self.points[i, 2],
                    fixed_peak_D=self.points[i, 3], fixed_s_m=sites[i],
                    fixed_midpoint_um_s=self.points[j, 4], fixed_midpoint_D=self.points[j, 5],
                    fixed_midpoint_s_m=sites[j])

    def delta(self, reference, kind):
        error = abs(self.points-reference.points)
        result = dict(test=kind, first=self.key, second=reference.key,
                      flagged=max(int(r.row["exceeds"]) for r in (self, reference)))
        for key in ("work", "unload", "endpoint_um_s", "endpoint_D", "midpoint_um_s", "midpoint_D"):
            result[key] = float(self.row[key])-float(reference.row[key])
        for i, field in enumerate(("slip_um", "age_s", "rate_um_s", "rate_D", "midpoint_um_s")):
            result["max_"+field] = peak(error[:, i])
        for j, field in enumerate(("slip_um", "age_s", "rate_um_s")):
            result["patch_"+field] = peak(error[patch, j])
            result["location_"+field] = sites[np.argmax(error[:, j])]
        history = abs(self.clocks-reference.clocks)
        for j, key in enumerate(("slip_um", "age_s", "rate_um_s")):
            result["at25_"+key] = peak(history[:, j+5])
        return result

    def traces(self):
        ids = self.face
        r = self.points[ids]
        left, averaged = np.split(self.fields[len(sites):], 2)
        result = dict(run=self.key, faces=len(ids))
        for j, field in enumerate(("slip_um", "age_s", "rate_um_s")):
            diff = abs(r[:, j]-left[:, j])
            result["jump_"+field] = peak(diff)
            result["where_"+field] = sites[ids[np.argmax(diff)]]
            result["nonlinear_"+field] = peak(averaged[:, j]-.5*(r[:, j]+left[:, j]))
        return result


def controls(folder, out, base):
    """The fixed pilot targets are checked even without the companion."""
    checks = []
    targets = dict(flat=(51.27556, 51.23276, 19.66260, 3.63590, 19.67299),
                   taper=(57.14031, 57.69598, 222.36487, 15.37295, 222.42427),
                   control=(51.09562, 50.74243, 11.46789, 2.31658, 11.52903))
    for name, values in targets.items():
        elastic, = read(folder/"matrices"/f"64-{name}-base.csv")
        row = base[64, name, .009, 128].row
        actual = [elastic["intact_MPa"], elastic["locked_MPa"], row["work"], row["slip25_um"],
                  base[96, name, .009, 128].row["work"]]
        assert peak(np.array(actual, float)-values) < .000005
    for a, target in zip((.0137, .009), (2.741605, 19.655182)):
        assert abs(float(base[64, "flat", a, 32].row["work"])-target) < .0000005
    if "--companion" not in sys.argv:
        return
    for line in (folder/"control.log").read_text().splitlines():
        if line.startswith("CONTROL "):
            words = line.split()
            name = {"constant":"flat", "quartic":"taper", "moment":"control"}[words[2]]
            data, = read(folder/"matrices"/f"{words[1]}-{name}-base.csv")
            checks.append(dict(n=words[1], profile=name, intact_MPa=float(data["intact_MPa"])-float(words[4]),
                               locked_MPa=float(data["locked_MPa"])-float(words[6])))
    assert len(checks)==6 and max(abs(r[k]) for r in checks for k in ("intact_MPa", "locked_MPa")) < 1.e-8
    table(out/"pilot_elastic.csv", checks)
    checks = []
    for name in orders:
        for line in (folder/f"pilot-{name}.log").read_text().splitlines():
            if not line.startswith("RESULT ") or line.startswith("RESULT N"):
                continue
            n, q, side, a, split, work, unload, slip, age, rate, defect, travel = map(float, line.split()[1:])
            assert q == 4 and side == 1 and defect < 1.e-11
            other = base[n, name, a, split]
            delta = dict(work=work, unload=unload, slip25_um=slip, age25_s=age,
                         endpoint_um_s=rate, travel=travel)
            diff = {key: float(other.row[key])-value for key, value in delta.items()}
            checks.append(dict(run=other.key, **diff))
            assert abs(diff["endpoint_um_s"]) < 1.e-3
            assert max(abs(value) for key, value in diff.items() if key!="endpoint_um_s") < 1.e-6
    assert len(checks) == 22
    table(out/"pilot_transient.csv", checks)


def locked_comparison(folder):
    """The two uniform controls double the archived parent resolution."""
    archive = read(previous/"data/locked.csv")
    fitted = read(previous/"data/fitted_cost.csv")
    rows = []
    for n in (32, 48, 64, 96):
        label = "uniform" if n>=64 else "coarse"
        parent = n//2 if n>=64 else n
        old, = [r for r in archive if r["space"]==label and int(r["n"])==parent]
        ref, = [r for r in fitted if int(r["n"])==n and r["order"]=="8"]
        new, = read(folder/"matrices"/f"{n}-flat-base.csv")
        assert old["rows"] == new["rows"]
        value = float(new["locked_MPa"])
        rows.append(dict(n=n, rows=new["rows"], aligned_MPa=value, cartesian_MPa=old["locked_MPa"],
                         excess_MPa=float(old["locked_MPa"])-value, fitted_delta_MPa=value-float(ref["mean_MPa"])))
    return rows


def cartesian(base):
    archive = previous.parent/"stationary-cut-qualification/data"
    sharp = read(archive/"runs.csv")
    points = read(archive/"profiles.csv")
    rows = []
    for n in (32, 48, 64):
        row, = [x for x in sharp if x["n"]==str(n) and x["clock"]=="32" and x["order"]=="4"]
        probe, = [x for x in points if x["n"]==str(n) and float(x["s"])==.025]
        rows.append((base[n, "flat", .0137, 32], float(row["work"]), float(probe["slip_um"])))
    for kind, n in (("coarse", 32), ("uniform", 64)):
        row, = [x for x in read(previous/"data/runs.csv") if x["space"]==kind]
        probe, = [x for x in read(previous/"data/probes.csv") if x["space"]==kind and float(x["s"])==.025]
        rows.append((base[n, "flat", .009, 32], float(row["work"]), float(probe["slip_um"])))
    row, = [x for x in sharp if x["n"]=="32" and x["clock"]=="64" and x["order"]=="4"]
    rows.append((base[32, "flat", .0137, 64], float(row["work"]), ""))
    return [dict(n=run.n, a=run.a, split=run.split, aligned=float(run.row["work"]), cartesian=work,
                 excess_percent=100*(work/float(run.row["work"])-1),
                 aligned25_um=float(run.row["slip25_um"]), cartesian25_um=slip) for run, work, slip in rows]


def feedback(folder):
    """Compare J and the W-induced operator norm of the inverse compliance."""
    rows = []
    for n in (64, 96):
        for name in orders:
            op = Operator(folder, n, name, name, 4, "base", .08)
            root = np.sqrt(op.ds)
            drive = op.J[:op.count]*beta4
            inverse = np.eye(op.count)/c-root[:, None]*op.Q[:op.count]/(root*c)
            assert peak(inverse-inverse.T) < 1.e-11
            if name == "flat":
                reference = inverse
                base = drive
            change = np.linalg.eigvalsh(inverse-reference)
            rows.append(dict(n=n, profile=name, J4_rms_MPa=np.sqrt((op.ds@(drive-base)**2)/.75),
                             J4_max_MPa=peak(drive-base), inverse_change_MPa_um=peak(change),
                             relative_inverse=peak(change)/peak(np.linalg.eigvalsh(reference)),
                             minimum_MPa_um=np.linalg.eigvalsh(inverse)[0]))
    return rows


def analyze(folder, out, meshes):
    out.mkdir(exist_ok=True)
    runs, base, broad = [], {}, {}
    paths = [folder/f"base{n}" for n in meshes]
    paths.extend(folder/key for key in ("cross64", "cross96", "order64", "peaks96", "peaks128",
                                        "moderate64", "moderate96", "wide64"))
    for path in paths:
        pieces = read(path/"increments.csv")
        for row in read(path/"runs.csv"):
            run = Run(path, row, pieces)
            runs.append(run)
            if run.key.startswith("base"):
                base[run.n, run.name, run.a, run.split] = run
            if run.key.startswith("moderate"):
                broad[run.n, run.name, run.scale, run.split] = run
    table(out/"runs.csv", [r.summary() for r in runs])
    table(out/"traces.csv", [r.traces() for r in runs if r.key.startswith(("base", "order", "peaks", "moderate"))])
    table(out/"locked.csv", locked_comparison(folder))
    table(out/"cartesian.csv", cartesian(base))
    table(out/"feedback.csv", feedback(folder))
    controls(folder, out, base)
    deltas = []
    for (n, name, a, split), run in base.items():
        if (n, name, a, 2*split) in base:
            deltas.append(run.delta(base[n, name, a, 2*split], "time"))
        index = meshes.index(n)
        if index+1 < len(meshes) and (meshes[index+1], name, a, split) in base:
            deltas.append(run.delta(base[meshes[index+1], name, a, split], "mesh"))
    for run in runs:
        if run.key.startswith(("order", "peaks")):
            key = "panel" if run.row["panel"]!="4" else run.row["rule"]
            deltas.append(base[run.n,run.name,run.a,128].delta(run, key))
    for (n, name, scale, split), run in broad.items():
        if split == 128:
            deltas.append(run.delta(broad[n, name, scale, 256], "time"))
        if n == 64:
            deltas.append(run.delta(broad[96, name, scale, split], "mesh"))
    table(out/"differences.csv", deltas)
    for row in read(folder/"onset.csv"):
        current, = [r for r in runs if r.n==96 and r.scale==.08 and r.name==row["driving"]
                    and r.row["feedback"]==row["feedback"] and r.a==.009 and r.split==128
                    and r.row["panel"]=="4"]
        assert abs(float(current.row["work"])-float(row["work"])) < 1.e-10

    lines, zones, history = [], [], []
    for run in runs:
        if (run.n != 96 or run.split != 128 or run.a != .009 or run.name != run.row["feedback"]
                or run.row["panel"] != "4"):
            continue
        for label, mask in dict(patch=patch, left=sites==-.025, right=sites==.025,
                                outer=grid & (abs(sites)>.1) & (abs(sites)<.325), tips=grid & (abs(sites)>=.325)).items():
            values = run.points[mask]
            zones.append(dict(run=run.key, zone=label, mean_slip_um=values[:,0].mean(),
                              mean_age_s=values[:,1].mean(), mean_density_J_m2=values[:,6].mean(),
                              max_rate_um_s=peak(values[:,2])))
        if run.scale == .08:
            for x, v in zip(sites[grid], run.points[grid]):
                lines.append(dict(profile=run.name, s_m=x, slip_um=v[0], age_s=v[1], rate_um_s=v[2],
                                  peak_D=v[3], density_J_m2=v[6]))
            for t, work, rate, slip, age, d, theta, speed, force in run.clocks:
                history.append(dict(profile=run.name, end_D=t, work=work, peak_um_s=rate,
                                    slip25_um=d, age25_s=theta, rate25_um_s=speed, f25_MPa=force))
    table(out/"locations.csv", lines)
    table(out/"zones.csv", zones)
    table(out/"history.csv", history)
    files = sorted((folder/"matrices").glob("[0-9]*.csv"))
    table(out/"matrices.csv", [row for path in files for row in read(path)])
    if 128 in meshes:
        rows = [read(folder/"matrices"/f"refinement-{name}.csv")[0] for name in orders]
        table(out/"refinement.csv", rows)
    for name in ("tangent", "projection", "native", "original", "events", "onset", "faces",
                 "profiles", "weighting", "elastic"):
        shutil.copyfile(folder/(name+".csv"), out/(name+".csv"))


if __name__ == "__main__":
    analyze(Path(sys.argv[1]), Path(sys.argv[2]), [32, 48, 64, 96, 128])
