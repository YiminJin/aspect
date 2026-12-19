"""Matched physical observations. SI throughout, except times explicitly in us."""
from types import SimpleNamespace

import numpy as np

from integrate import configuration, full_plane, prior, recover, table, wide, loading, columns
from chart import ell, magnitude, G, peak
from sections19 import station, panels, axial
from windows import last_us
from inventory import tangent


class Observations:
    def __init__(self):
        self.solver = full_plane(configuration("A"))
        self.o = o = self.solver.o
        self.row_column = np.arange(len(o.mass))//9 % o.nx
        self.trace = {side: list(panels(o, side)) for side in (-1, 1)}
        self.focus = dict(s231=231, s72=72, s64=64, s239=239, s63=63, s240=240,
                          s71=71, s232=232, s56=56, s247=247,
                          outward_left=station(o, -1, 2.5), outward_right=station(o, 1, 2.5),
                          center=0., fixed_left=-2.5, fixed_right=2.5)

    def sample(self, values, address):
        if isinstance(address, (int, np.integer)):
            return values[address]
        return np.interp(address, self.o.x.x/ell, np.asarray(values, float))

    def endpoint(self, mid, end, old):
        o = self.o
        fields = recover(self.solver, end)
        values = o.N@end.d
        derivative = magnitude*(1+3*values)/(1-values)**3
        shear_energy = derivative*fields["tau"]**2/(2*G)
        drive = (o.N.T@(o.w*shear_energy))/o.mass
        se = SimpleNamespace(end=end, mid=mid, dt=end.time-old.time, du=end.slip-old.slip,
                             C=o.integral(fields["F"])/G, B=o.integral(fields["F"]*fields["Z"]),
                             tau=fields["tau"], d=end.d, phi=values, mech=drive,
                             row=fields["phase"]/o.mass, delta=end.d-old.d,
                             mid_mask=mid.d == old.d, end_mask=end.d == mid.d,
                             driver=shear_energy, old=old)
        virgin = ~columns(end.d, o)[self.row_column] & o.allowed
        se.virgin = np.where(virgin, se.row, np.inf)
        return se

    def local(self, state, meta):
        o, end, mid = self.o, state.end, state.mid
        m = o.N@mid.d
        H = magnitude*m*(1+m)/(1-m)**2
        Cm = o.integral(H/(1+H))/G
        # Closest negative-side normal sample is a fixed material position.
        y = len(o.y.x)//2-1
        trace = lambda x: x.reshape(-1, o.ns)[y]
        for key, address in self.focus.items():
            sample = lambda x: self.sample(x, address)
            if isinstance(address, float):
                x, gain, label, birth = address, "", "", ""
            else:
                label = address
                x = o.x.x[address]/ell
                birth = end.birth[address] if end.theta[address] > 0 else ""
                gain = ""
                if Cm[address] > 0:
                    h = float(state.dt/2)
                    incoming = state.old.theta[address] or self.solver.birth_age
                    duration = Cm[address]*tangent(mid.V[address], incoming, h)
                    gain = (duration-h)/(duration+h)
            yield dict(**meta, point=key, station=label, x_ell=x, y_m=o.y.x[y], birth=birth,
                       f=sample(end.f), tau=sample(trace(state.tau)), v=sample(end.V),
                       theta=sample(end.theta), slip=sample(end.slip), travel=sample(end.travel),
                       C=sample(state.C), B=sample(state.B), phi=sample(trace(state.phi)),
                       driver=sample(trace(state.driver)), midpoint=mid.time, vm=sample(mid.V),
                       du=sample(state.du), Cm=sample(Cm), gain=gain)

    def overall(self, state, meta):
        end = state.end
        row = int(np.argmin(state.virgin))
        front = {}
        for side, name in ((-1, "left"), (1, "right")):
            positions = axial(self.o, end.d, side, self.trace[side])
            front.update({name+"_"+key: positions[key] for key in ("s020", "s002", "r020", "r002")})
        return dict(**meta, min_row=row, margin=state.virgin[row], phase=peak(end.d),
                    increment=peak(state.delta), moving_mid=sum(~state.mid_mask),
                    moving_end=sum(~state.end_mask), peak_f=peak(end.f), peak_v=peak(end.V),
                    peak_vm=peak(state.mid.V), stations=sum(end.theta > 0), **front)

    def differences(self, first, second, new, meta):
        """Index changed tractions at all samples and reactions at DG rows."""
        o = self.o
        stations = np.arange(o.ns)
        station_fields = ("f", "V", "theta", "slip", "travel")
        fields = {k: (getattr(first.end, k), getattr(second.end, k), stations) for k in station_fields}
        for k in ("C", "B", "tau", "driver", "d", "mech", "row"):
            ids = stations if k in ("C", "B") else o.station if k in ("tau", "driver") else None
            fields[k] = (getattr(first, k), getattr(second, k), ids)
        live = (first.end.theta > 0) & (second.end.theta > 0)
        # Missing clocks carry no physical age or friction value.
        # Report that coverage separately from the common live subset.
        for k, (p, q, ids) in fields.items():
            groups = {"all": live if k in ("theta", "V", "f") else np.ones(len(p), bool)}
            if ids is not None and k in ("f", "V", "tau", "C", "theta", "slip", "travel"):
                groups.update(new=(live & new)[ids], existing=(live & ~new)[ids])
            for group, keep in groups.items():
                if not keep.any():
                    continue
                i = int(np.argmax(np.where(keep, abs(q-p), -1)))
                station_id = int(ids[i]) if ids is not None else ""
                col = o.x.cell[station_id] if ids is not None else self.row_column[i]
                yield dict(**meta, quantity=k, group=group, index=i, station=station_id,
                           column=col, initial=p[i], final=q[i], change=q[i]-p[i])
        for label in ("mid_mask", "end_mask"):
            p, q = getattr(first, label), getattr(second, label)
            yield dict(**meta, quantity=label, group="all", index="", station="", column="",
                       initial=sum(~p), final=sum(~q), change=sum(p != q))

    def quotient(self, x, y, meta):
        """Decompose the endpoint force difference at every common live cut."""
        valid = (x.C > 0) & (y.C > 0)
        df = y.end.f-x.end.f
        residual = y.B-x.B-x.end.f*(y.C-x.C)-(y.end.slip-x.end.slip)
        closure = df[valid]-residual[valid]/y.C[valid]
        assert peak(closure) < 1.e-4, (meta, peak(closure))
        worst = int(np.argmax(np.where(valid, abs(df), -1)))
        for i in sorted({worst, 231, 72, 64, 239, 63, 240, 71, 232}):
            if valid[i]:
                yield dict(**meta, station=i, worst=int(i == worst), df=df[i],
                           drive=(y.B[i]-x.B[i])/y.C[i], compliance=-x.end.f[i]*(y.C[i]-x.C[i])/y.C[i],
                           inventory=-(y.end.slip[i]-x.end.slip[i])/y.C[i],
                           dU=y.end.slip[i]-x.end.slip[i], closure=peak(closure))


def native(path, o, step):
    pair = prior.read(path/f"step{step:04d}.bin", o)
    return pair.mid.state, pair.end.state


def snapshot(obs, path, j, is_native):
    def read(k):
        if is_native:
            # A restarted window exports its initial pair as restored.bin.
            if k == j-1 and not (path/f"step{k:04d}.bin").exists():
                assert j == min(prior.ledger(path))
                return None, prior.read(path/"restored.bin", obs.o).end.state
            return native(path, obs.o, k)
        return loading.read(path/("start.npz" if k == 0 else f"step{k:04d}.npz"))
    return obs.endpoint(*read(j), read(j-1)[1])


def nominal_indices(path, is_native):
    if is_native:
        t, j = np.loadtxt(path/"sections.txt", usecols=(1, 0)).T
        return dict(zip(t, j.astype(int)))
    return {float(r["time"]): int(r["step"]) for r in table(path/"audit.csv")[1::2]}


def read_work(path, is_native):
    """Cumulative ledger for equal-duration integrations from each parent."""
    if is_native:
        return prior.ledger(path)
    records = {}
    total = np.zeros(3, dtype=wide)
    for r in table(path/"audit.csv")[1::2]:
        total += np.array([r[k] for k in prior.external], dtype=wide)
        records[int(r["step"])] = np.r_[total, [wide(r[k]) for k in prior.storage]]
    return records


def observe(root, labels, is_native, destination):
    """Compare all stations, save positions of extrema and selected histories."""
    destination.mkdir(exist_ok=True, parents=True)
    obs = Observations()
    records = {}
    def add(key, rows):
        records.setdefault(key, []).extend(rows)

    for event in last_us:
        subset = [label for label in labels if label.startswith(f"w{event}-")]
        if not subset:
            continue
        first = 38. if event == 351 else 43.875
        instants = [t for t in configuration("A").targets() if first*1.e-6 <= t <= last_us[event]*1.e-6]
        if not is_native and event == 351:
            instants += [us*1.e-6 for us in (43.75, 43.875, 44.)]
        index, work = {}, {}
        for label in subset:
            path = (root if is_native else root/"windows")/label
            index[label] = nominal_indices(path, is_native)
            work[label] = read_work(path, is_native)
        baseline = f"w{event}-first-1"
        # The remaining unformed rows at the end of the grant are tracked
        # separately. The first positive pair creates both columns.
        pending = np.load(root/"ref/A"/f"step{event:04d}.npz")["next_release"]
        new = pending[obs.o.x.cell]
        assert sum(new) == 16
        for t in instants:
            states = {}
            for label in subset:
                if t not in index[label]:
                    assert t > last_us[event]*1.e-6
                    continue
                _, family, n = label.split("-")
                path = (root if is_native else root/"windows")/label
                j = index[label][t]
                state = snapshot(obs, path, j, is_native)
                states[label] = state
                assert state.end.time == t
                meta = dict(event=event, family=family, n=int(n), time=t, step=j)
                add("local", obs.local(state, meta))
                add("fields", [dict(**obs.overall(state, meta),
                                    **dict(zip(prior.external+prior.storage, work[label][j])))])
            assert baseline in states
            comparisons = set()
            for label in states:
                _, family, n = label.split("-")
                previous = f"w{event}-{family}-{int(n)//2}"
                whole = f"w{event}-whole-{n}"
                # Match the incoming histories at the same subsequent schedule,
                # and compare shifted and uniform prior partitions directly.
                pre_grant = f"w{event}-before-{n}" if family == "upstream" else ""
                unshifted = f"w{event}-uniform-{n}" if family == "incoming" else ""
                for other in (baseline, previous, whole, pre_grant, unshifted):
                    if other in states and other != label:
                        comparisons.add((other, label))
            for p, q in sorted(comparisons):
                x, y = states[p], states[q]
                meta = dict(event=event, time=t, first=p, second=q)
                add("changes", obs.differences(x, y, new, meta))
                add("quotient", obs.quotient(x, y, meta))
            print(event, t*1.e6, len(states), len(comparisons), flush=True)
    for key, rows in records.items():
        prior.save(destination/(key+".csv"), rows)


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--native", action="store_true")
    args = parser.parse_args()
    path = args.root if args.native else args.root/"windows"
    labels = sorted(p.name for p in path.glob("w*-*-*")
                    if (p/"partition.txt").exists() and
                    (not args.native or (args.root/"audit"/p.name/"intervals.csv").exists()))
    observe(args.root, labels, args.native, args.destination)
