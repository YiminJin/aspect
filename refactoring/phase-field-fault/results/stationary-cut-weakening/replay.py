"""Stage 14 screens and Stage 13B signed residual replay on each observed clock."""
from pathlib import Path
import re
import sys
import numpy as np
from history import Law, advance
from space import Square, ref, c, peak, D, here
from ordinary import effects, output, unsupported

sys.path.insert(0, str(here.parent/"inclined-cut-equilibrium"))
import compare
sys.path.insert(0, str(here.parent/"stationary-cut-integration"))
import verify as audit


class Reference(Square):
    def trial(self, parent, end, mid_offset=None):
        result = advance(self, self.law, parent, end, True, mid_offset)
        self.storage = compare.storage(self, self.fields(result.end), result.end.traction)
        return result


def attempts(case):
    """Check the short runs with the same rollback and publication tests."""
    if case.name in effects:
        yield from audit.attempts(case)
        return
    raw = np.loadtxt(case/"attempts.txt", ndmin=2)
    accepted = np.loadtxt(case/output/"band.txt", ndmin=2)
    assert accepted[-1, 1] == 9*D
    previous = None
    count = 0
    for j, values in enumerate(raw, 1):
        a = audit.Record(**dict(zip(audit.names, values)))
        assert a.attempt == j
        a.veto = int(j < len(raw) and raw[j, 1] == a.step)
        a.prefix = case/str(j)
        a.parent_hash = audit.digest(case/f"{j}-parent")
        a.candidate_hash = audit.digest(case/f"{j}-candidate")
        assert previous is None or previous == a.parent_hash
        previous = a.parent_hash if a.veto else a.candidate_hash
        if not a.veto:
            published = accepted[count]
            assert np.array_equal(published[:3], values[[1, 3, 4]])
            assert published[6] == a.cumulative and published[8] == a.endpoint
            assert published[7] < 1.e-13 and published[11] == a.energy_error
            count += 1
        yield a
    assert count == len(accepted)


def check_action(case, m, records):
    # The observer writes the last trial starting at 8D.
    index = max(i for i, (a, _, _) in enumerate(records) if a.parent == 8*D)
    a, trial, _ = records[index]
    theta = next(q.age for e, _, q in reversed(records[:index]) if not e.veto)
    x = np.arcsinh(trial.v*1.e6/m.law.scale)
    f, _, df, dv = m.law.midpoint(x, theta, .5*a.dt)
    assert peak(f*1.e6-trial.f) < 1.
    slope = df/(.5*a.dt*dv+c*df)
    samples = np.loadtxt(case/"tangent.txt")
    assert np.all(samples[:, 5] > 0) and np.all(samples[:, 2] > 0)
    actions = []
    for flag, name in enumerate(("full", "cross")):
        test = samples[samples[:, 0] == flag]
        assert min(test[:, 3]) < 1.e-8 < min(test[:, 4]) and max(test[:, 6]) > 1.e-6
        x, observed, mask = np.fromfile(case/(name+".bin")).reshape(3, -1)[:, m.free]
        select = mask.astype(bool)
        base = m.K@x
        if flag:
            assert np.all(base[select] == 0)
        predicted = base+m.column@(slope*(m.B@x))
        size = np.linalg.norm(observed[select])
        error = np.linalg.norm((predicted-observed)[select])/size
        assert size > 0 and error < 1.e-8
        actions.append(dict(case=case.name, step=int(a.step), dt_s=a.dt, direction=name,
                            selected=sum(select), norm_m=size, relative=error,
                            best_fd=min(test[:, 3]), best_frozen=min(test[:, 4])))
    return samples, actions


def effort(case):
    """Collect linear work within each attempt, including projection solves."""
    log = (case/"log").read_text()
    records = []
    start = 0
    for match in re.finditer(r"Growing Newton work: directions=(\d+)", log):
        block = log[start:match.start()]
        records.append(dict(corrections=int(match.group(1)),
                            linear_calls=block.count("Growing UMFPACK")+block.count("Growing FGMRES"),
                            fgmres=sum(map(int, re.findall(r"Growing FGMRES iterations (\d+)", block)))))
        start = match.end()
    return records


def replay(case, m, prefix, tables):
    name = case.name
    m.law = Law(effects.get(name, .009))
    old = audit.Record(x=np.zeros(len(m.free)), stress=np.full_like(m.dr, ref.r.prestress),
                       shear=np.full_like(m.dr, ref.r.H*ref.r.prestress/ref.r.G), signed=np.zeros_like(m.dr))
    raw, signed = compare.Replay(m, False), compare.Replay(m, True)
    for event, trial, child in prefix:
        raw.step(event, trial, child)
        signed.step(event, trial, child)
        if not event.veto:
            old = child

    records, checks, rejected = [], [], 0
    errors = [[], []]
    failures = 0
    counts = effort(case)
    for a in attempts(case):
        trial, child = audit.read(a, m, old)
        records.append((a, trial, child))
        rows = audit.check_rows(m, a, old, trial, child)
        checks.append(rows)
        if not a.veto:
            old = child
        rejected += a.veto
        raw_error = raw.step(a, trial, child)
        ideal = m.storage
        signed_error = signed.step(a, trial, child)
        assert raw.p.t == signed.p.t == (a.parent if a.veto else a.end)
        key = dict(case=name, attempt=int(a.attempt), step=int(a.step), veto=a.veto)
        for values in (raw_error, signed_error):
            errors[values["perturbed"]].append(values)
            try:
                audit.check_budget(values)
            except AssertionError as exc:
                print("Screen failure", key, exc)
                failures += 1
        tables["attempts"].append(dict(**key, **counts[int(a.attempt)-1], end_s=a.end, dt_s=a.dt, travel_ratio=a.ratio,
            work_J_m=a.cumulative, stored_J_m=child.energy, balance_J_m=a.energy_error,
            mid_m=rows["midpoint_m"], end_m=a.endpoint, raw_J_m=child.energy-ideal,
            shift_J_m=m.storage-ideal, remaining_J_m=child.energy-m.storage,
            raw_pressure_Pa=raw_error["end_pressure_Pa"], remaining_pressure_Pa=signed_error["end_pressure_Pa"]))
    clocks = [a.end for a, _, _ in prefix+records if not a.veto]
    assert all(t in clocks for t in ref.knots[1:] if t <= clocks[-1])
    assert rejected > 0
    assert max(row["missing_segment_J_m"]/row["gate_J_m"] for row in checks) > 1
    for values in errors:
        maximum = audit.maxima(values)
        for key in ("attempt", "veto"):
            del maximum[key]
        tables["errors"].append(dict(case=name, **maximum))
    tables["rows"].append(dict(case=name, **audit.maxima(checks)))
    cost = audit.cost(case)
    assert cost["attempts"] == len(records)
    for key in counts[0]:
        assert sum(r[key] for r in counts) == cost[key]
    tables["cost"].append(dict(**cost, rejected=rejected, accepted=len(records)-rejected,
                               work_J_m=records[-1][2].work, failures=failures))
    print(tables["cost"][-1], flush=True)
    return records


def controls(root, out):
    checks = []
    for name, message in unsupported.items():
        log = (root/name/"log").read_text()
        assert message in log and "Timestep 1:" not in log and "Growing Newton work:" not in log
        assert not (root/name/output/"band.txt").exists()
        checks.append(dict(case=name, diagnostic=message))
    ref.table(out/"guards.csv", checks)
    for route, count in (("ridge", 8), ("nodal", 12)):
        def files(path):
            return {p.relative_to(path): audit.digest(p) for p in path.rglob("*.csv")}
        before = files(root/("old-"+route))
        assert len(before) == count and before == files(root/("new-"+route))
    costs = []
    for folder, name in (("baseline", "strong"), ("repeat", "pair")):
        case = root/folder/name
        files = list(case.glob("[0-9]*-*"))+[case/"attempts.txt", case/output/"band.txt"]
        if name == "pair":
            files.extend(case/x for x in ("tangent.txt", "full.bin", "cross.bin"))
        for path in files:
            assert audit.digest(path) == audit.digest(root/name/path.relative_to(case)), path
        costs.append(dict(run=folder, identical_files=len(files), **audit.cost(case)))
    ref.table(out/"controls.csv", costs)


def verify(root, out, names):
    out.mkdir(exist_ok=True)
    m = Reference(16, 8, fields=True)
    assert (len(m.s), len(m.dr)) == (352, 5184)
    tables = {key: [] for key in ("rows", "attempts", "errors", "cost", "actions")}
    pair = []
    for name in names:
        case = root/name
        prefix = []
        if name == "resume":
            first = next(attempts(case))
            prefix = [r for r in pair if r[0].step < first.step]
            assert prefix and prefix[-1][0].candidate_hash == first.parent_hash
        records = replay(case, m, prefix, tables)
        if name == "pair":
            pair = records
        if name == "resume":
            same = audit.compare_records("same", pair[len(prefix):], records)
            ref.table(out/"restart.csv", [same])
        if name in ("pair", "resume"):
            samples, actions = check_action(case, m, prefix+records)
            tables["actions"].extend(actions)
            np.savetxt(out/f"{name}_tangent.csv", samples, delimiter=",", fmt="%.14g", comments="",
                       header="disjoint,epsilon,norm_m,relative,frozen_relative,split_cuts,discarded_residual_m")
        for key, data in tables.items():
            if data:
                ref.table(out/(key+".csv"), data)
    if any(row["failures"] for row in tables["cost"]):
        raise SystemExit("Stage 14 budget exceeded. Inspect raw and signed errors separately.")
    if names == [*effects, "pair", "resume"]:
        controls(root, out)


if __name__ == "__main__":
    verify(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:] or [*effects, "pair", "resume"])
