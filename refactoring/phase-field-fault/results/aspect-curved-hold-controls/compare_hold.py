"""Read actual g and e observations, recalculate fresh section totals, compare equal times."""
from collections import defaultdict
import resource
import sys
from time import perf_counter, process_time

import numpy as np

from fork import open_fork, clock
from hold_fe import ActivationPlane, corner, gamma, peak, read, recover, trace, wide, write
from sources import hold, labels, root, spread

measures = ("slip", "travel", "friction", "radiation")
history = (*measures, "V", "f", "theta", "birth")
scores = ("mean_um", "travel_um", "max_um", "peak_m_s", "loss_J_m")
times_us = (8, 8.05, 8.5, 9, 13, 20, 31, 40, 44)


def masks(o, old, label):
    """Disjoint positive-capacity cohorts, fixed by identity. No sampled front threshold."""
    x = o.rays.foot*.0625
    live = old.theta > 0
    seed = old.birth == 0
    with np.load(hold/"data"/label/"23/ledger.npz") as last:
        assert np.all(last["areas"] >= 0)
    archive = trace(hold/"data"/label/"23")
    later = np.zeros_like(live)
    later[archive["keys"]] = archive["theta"][-1] > 0
    assert np.all(later[live])
    later &= ~live
    assert np.all(abs(x[live | later]) < .25) and np.all(abs(x[later]) > .09375)
    sections = dict(seed=seed, flat=live & ~seed & (abs(x) < .09375),
                    left=live & (x < -.09375), right=live & (x > .09375))
    assert np.array_equal(sum(sections.values()), live)
    sections.update(new_left=later & (x < 0), new_right=later & (x > 0))
    assert np.array_equal(sum(sections.values()), live | later)
    sections.update(old=live, bends=sections["left"] | sections["right"], new=later, all=live | later)
    return sections


def group(o, tag, mask, state, fresh):
    ix = np.flatnonzero(mask)
    w = o.ds[ix].astype(wide)
    active = state["theta"][ix] > 0
    speed = state["V"][ix]
    U = fresh["slip"][ix]
    loss = [w@fresh[name][ix] for name in measures[2:]]
    i = np.argmax(abs(speed))
    return dict(part=tag, count=len(ix), length_m=w.sum(), active_m=w@active, active=active.sum(),
                mean_um=1.e6*(w@U)/w.sum(), max_um=1.e6*U.max(), min_um=1.e6*U.min(),
                travel_um=1.e6*(w@fresh["travel"][ix])/w.sum(),
                peak_m_s=abs(speed[i]), peak_key=ix[i] if active.any() else -1,
                mean_m_s=(w@speed)/w.sum(), friction_J_m=loss[0], radiation_J_m=loss[1], loss_J_m=sum(loss))


def observations(o, label, mode, start, sections, stop):
    initial = start[0][1]
    before = recover(o, initial)
    base = {key: getattr(initial, key) for key in history if key not in measures[2:]}
    base.update(friction=start[3][0], radiation=start[3][1])
    names = list(sections) if mode == "A" else ["seed", "flat", "left", "right", "old", "bends"]
    series, budget, events, stations, fields = [], [], [], [], {}
    previous = corner
    numerical, obstacle, running_abs = wide(0), wide(0), wide(0)

    def sample(t, k, kind, state, block):
        tag = dict(clock=label, mode=mode, seconds=t, us=t*1.e6, stage=k, kind=kind, block=block)
        fresh = {key: state[key]-base[key] for key in measures}
        assert np.all(fresh["travel"] >= 0) and np.max(abs(fresh["slip"])-fresh["travel"]) < 1.e-15
        assert min(fresh["radiation"]) >= 0 and min(fresh["friction"]) >= 0
        assert np.all(state["birth"][sections["old"]] == base["birth"][sections["old"]])
        live = state["theta"] > 0
        assert np.array_equal(live, np.isfinite(state["birth"]))
        assert not np.any(live & ~sections["all"])
        assert mode == "A" or np.array_equal(live, sections["old"])
        for key in ("slip", "travel", "friction", "radiation", "V", "f"):
            assert not state[key][~live].any()
        groups = {name: group(o, name, sections[name], state, fresh) for name in names}
        series.extend({**tag, **values} for values in groups.values())
        fields[t] = np.array([state["V"], state["f"], fresh["slip"], state["theta"],
                              fresh["friction"]+fresh["radiation"]])[:, sections["old"]]
        if t in report:
            for i in np.flatnonzero(live):
                stations.append(dict(**tag, key=i, x_m=o.rays.foot[i]*.0625, ds_m=o.ds[i],
                                     birth=state["birth"][i], V=state["V"][i], f=state["f"][i],
                                     theta=state["theta"][i], **{name: fresh[name][i] for name in measures}))
        return tag, groups["all" if mode == "A" else "old"]

    report = {round(1000*x)/1.e9 for x in times_us}
    sample(corner, 1, "fork", base, 0)
    last_live = initial.theta > 0
    pending = set()
    for j in range(1, stop+1):
        folder = (hold/"data" if mode == "A" else root/"B")/label/f"{j:02}"
        if mode == "B":
            assert (folder/"complete").is_file()
        times, grants = clock(label, j)
        records = read(folder/"stages.csv.gz")
        h = trace(folder)
        assert len(records) == len(h["time"]) == 2*len(times)
        inserted = {}
        if mode == "A" and grants:
            inserted = {float(r["low"]): set(map(int, r["keys"].split())) for r in read(folder/"events.csv")}
        for i, r in enumerate(records):
            t = float(r["time"])
            k = i%2
            e = times[i//2]
            assert int(r["stage"]) == k and t == h["time"][i]
            assert t == (e if k else float(previous+gamma*(e-previous)))
            assert wide(r["external"]) == wide(r["wall_rule"]) == 0
            assert wide(r["wall_total"]) == start[2][0]
            state = {}
            for field in history:
                value = np.full(o.ns, np.inf if field == "birth" else 0., wide)
                value[h["keys"]] = h[field][i]
                state[field] = value
            live = state["theta"] > 0
            gained = live & ~last_live
            assert set(np.flatnonzero(gained)) == pending
            assert np.all(state["birth"][gained] == previous) and not np.any(last_live & ~live)
            if mode == "A":
                assert np.array_equal(h["C"][i] > 0, live[h["keys"]])
            pending = inserted.get(t, set())
            if t in grants:
                kind = "grant" if mode == "A" else "sample"
                events.append(dict(mode=mode, clock=label, block=j, low=t, parent=previous,
                                   grants=len(pending), births=gained.sum()))
            else:
                kind = "target" if k else "internal"
            tag, total = sample(t, k, kind, state, j)
            release = before["bulk"]-wide(r["bulk"])
            stored = wide(r["spring"])-before["spring"]
            fracture = wide(r["fracture"])-before["fracture"]
            fr, rad = [wide(r[key+"_total"])-start[2][q] for q, key in enumerate(measures[2:], 1)]
            assert abs(fr-total["friction_J_m"])+abs(rad-total["radiation_J_m"]) < 1.e-10
            O, N = obstacle+wide(r["obstacle"]), numerical+wide(r["numerical"])
            residual = release-stored-fracture-fr-rad
            assert abs(residual+O+N) < 1.e-9
            if mode == "B":
                assert fracture == O == 0 and int(r["moving"]) == 0
            budget.append(dict(**tag, release=release, spring=stored, fracture=fracture, friction=fr,
                               radiation=rad, loss=fr+rad, residual=residual, obstacle=O, numerical=N,
                               abs_numerical=running_abs+abs(wide(r["numerical"])),
                               min_margin=r.get("min_margin", ""), negative=r.get("negative", ""),
                               min_phase_row=r.get("min_phase_row", "")))
            if k:
                previous, numerical, obstacle = t, N, O
                running_abs += abs(wide(r["numerical"]))
            last_live = live
        with np.load(folder/"ledger.npz") as z:
            assert np.array_equal(z["areas"], [state["friction"], state["radiation"]])
            assert np.array_equal(z["totals"], [wide(r[n+"_total"]) for n in ("wall", "friction", "radiation")])
    assert not pending
    return series, budget, events, stations, fields


def contrasts(series, details):
    """Use common physical times only, without smoothing or averaging the two sides."""
    groups = defaultdict(dict)
    for r in series:
        groups[r["clock"], r["mode"], r["part"]][r["seconds"]] = r
    results, errors = [], []
    for label in labels:
        if (label, "B") not in details:
            continue
        assert details[label, "A"].keys() == details[label, "B"].keys()
        for name in ("seed", "flat", "left", "right", "old", "bends"):
            a, b = [groups[label, m, name] for m in "AB"]
            for t in a:
                assert a[t]["length_m"] == b[t]["length_m"]
                results.append(dict(clock=label, part=name, seconds=t, stage=a[t]["stage"],
                                    **{k: a[t][k]-b[t][k] for k in scores}))
    for mode in ("A", "B", "A-B"):
        if mode != "A" and ("fine", "B") not in details:
            continue
        for part in ("seed", "flat", "left", "right", "old", "bends", "new", "all"):
            if part in ("new", "all") and mode != "A":
                continue
            u, v = (groups[label, mode[0], part] for label in labels)
            common = sorted((u.keys() & v.keys())-{corner})
            if not common:
                continue
            def values(label, t):
                row = groups[label, mode[0], part][t]
                if mode == "A-B":
                    return np.array([row[k]-groups[label, "B", part][t][k] for k in scores])
                return np.array([row[k] for k in scores])
            diff = np.array([values("coarse", t)-values("fine", t) for t in common])
            row = dict(mode=mode, part=part, common=len(common),
                       endpoints=sum(u[t]["stage"] for t in common))
            for j, name in enumerate(scores):
                i = abs(diff[:, j]).argmax()
                row["max_"+name] = abs(diff[i, j])
                row["at_"+name] = common[i]
                row["end_"+name] = diff[-1, j]
            if part == "old" and mode != "A-B":
                gaps = np.array([np.max(abs(details["coarse", mode][t]-details["fine", mode][t]), axis=1)
                                 for t in common])
                row.update(speed_fail=sum(gaps[:, 0] >= 1.e-8), traction_fail=sum(gaps[:, 1] >= 822),
                           max_V=gaps[:, 0].max(), max_f=gaps[:, 1].max(), max_U=gaps[:, 2].max())
            errors.append(row)
    return results, errors


def speed_change(o, sets, series, fields):
    """Compare the same material keys at 13 and 44 us, even when the peak moves."""
    for (label, mode), data in fields.items():
        if 44.e-6 not in data:
            continue
        for name in ("seed", "flat", "left", "right", "bends", "old"):
            rows = [r for r in series if r["clock"] == label and r["mode"] == mode
                    and r["part"] == name and r["stage"] == 1]
            ix = sets[name][sets["old"]]
            w = o.ds[sets[name]]
            v = [abs(data[t][0, ix]) for t in (8.e-6, 13.e-6, 31.e-6, 44.e-6)]
            minimum = min(rows, key=lambda r: r["peak_m_s"])
            key = int(v[-1].argmax())
            inc = v[3]-v[1]
            yield dict(mode=mode, clock=label, part=name, length_m=w.sum(), minimum=minimum["peak_m_s"],
                       time_min=minimum["seconds"], key_min=minimum["peak_key"], key_end=rows[-1]["peak_key"],
                       V8=v[0].max(), V13=v[1].max(), V31=v[2].max(), V44=v[3].max(),
                       at_end_key_V8=v[0][key], at_end_key_V13=v[1][key], at_end_key_V31=v[2][key],
                       change_at_end_key=inc[key], faster_m=w@(inc > 0), slower_m=w@(inc < 0),
                       faster_by_1e_8_m=w@(inc > 1.e-8), slower_by_1e_8_m=w@(inc < -1.e-8),
                       mean_accel_m_s2=(w@inc)/(31.e-6*w.sum()),
                       min_step_change=min(b["peak_m_s"]-a["peak_m_s"] for a,b in zip(rows, rows[1:])),
                       max_step_change=max(b["peak_m_s"]-a["peak_m_s"] for a,b in zip(rows, rows[1:])))




def discrepancies(o, sets, fields, series):
    """Locate pointwise failures on old sections and split the signed law at fixed age."""
    keys = np.flatnonzero(sets["old"])
    def law(v, theta):
        argument = v/2.e-6*np.exp((.75+.0156*np.log(theta))/.0137)
        return 4203173.4*v+6.e6*.0137*np.arcsinh(argument)

    capacity = {}
    for label in labels:
        prior = trace(spread/"data/blocks"/label/"45")
        assert np.array_equal(prior["keys"], keys)
        capacity[label] = prior["C"][-1]
    blocks = {(r["clock"], r["seconds"]): r["block"] for r in series
              if r["part"] == "old" and r["mode"] == "A"}
    for mode in "AB":
        if ("fine", mode) not in fields:
            continue
        p, q = (fields[k, mode] for k in labels)
        times = sorted((p.keys() & q.keys())-{corner})
        for j, (name, bound) in enumerate((("speed", 1.e-8), ("traction", 822))):
            diff = np.array([abs(p[t][j]-q[t][j]) for t in times])
            i, k = np.unravel_index(diff.argmax(), diff.shape)
            first = tuple(x[0] for x in np.nonzero(diff >= bound))
            for case, (it, ix) in (("first", first), ("worst", (i, k))):
                t, key = times[it], keys[ix]
                row = dict(mode=mode, test=name, case=case, seconds=t, key=key, x_m=o.rays.foot[key]*.0625,
                           ds_m=o.ds[key], gap=diff[it, ix])
                for label, values in zip(labels, (p,q)):
                    v, f, u, age, loss = values[t][:, ix]
                    assert abs(law(v, age)-f) < 1.e-4
                    C = capacity[label][ix]
                    if mode == "A":
                        h = trace(hold/"data"/label/f"{blocks[label,t]:02}")
                        C = h["C"][np.searchsorted(h["time"], t), np.searchsorted(h["keys"], key)]
                    for field, value in dict(V=v, f=f, theta=age, fresh_m=u, C=C, loss=loss*o.ds[key],
                                             final_loss=values[max(values)][4, ix]*o.ds[key]).items():
                        row[field+"_"+label] = value
                at_coarse_age = law(row["V_fine"], row["theta_coarse"])
                row.update(rate_part=row["f_coarse"]-at_coarse_age,
                           age_part=at_coarse_age-row["f_fine"])
                yield row


def main(stop):
    o = ActivationPlane()
    folder = root/"tables"
    folder.mkdir(exist_ok=True)
    write(folder/"grid.csv", [dict(key=i, x_m=x*.0625, ds_m=o.ds[i]) for i,x in enumerate(o.rays.foot)])
    series, budgets, events, stations, details = [], [], [], [], {}
    sets = None
    for label in labels:
        start = open_fork(o, label)
        split = masks(o, start[0][1], label)
        if sets:
            assert np.array_equal(sets["old"], split["old"])
        sets = split
        for mode in "AB":
            if mode == "B" and not (root/"B"/label/f"{stop:02}/complete").exists():
                continue
            a, b, c, d, fields = observations(o, label, mode, start, split, stop)
            series.extend(a)
            budgets.extend(b)
            events.extend(c)
            stations.extend(d)
            details[label, mode] = fields
            print(label, mode, len(b)//2, "pairs", len(c), "extra endpoints", flush=True)
    delta, errors = contrasts(series, details)
    if stop == 23:
        write(folder/"speed.csv", list(speed_change(o, sets, series, details)))
        write(folder/"discrepancies.csv", list(discrepancies(o, sets, details, series)))
    for name, rows in (("series", series), ("budget", budgets), ("events", events),
                       ("stations", stations), ("contrast", delta), ("clocks", errors)):
        if rows:
            write(folder/(name+(".csv" if name in ("clocks", "events") else ".csv.gz")), rows)
    keys = {round(1000*t)/1.e9 for t in times_us}
    write(folder/"samples.csv", [r for r in series if r["seconds"] in keys and r["stage"]])
    write(folder/"energies.csv", [r for r in budgets if r["seconds"] in keys and r["stage"]])


if __name__ == "__main__":
    then, cpu = perf_counter(), process_time()
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 23)
    print("Comparison", perf_counter()-then, process_time()-cpu, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
