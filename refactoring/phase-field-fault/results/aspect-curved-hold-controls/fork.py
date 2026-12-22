"""Verify the ramp-to-hold transition. Do not step through the ramp."""
from pathlib import Path
import resource
import sys
from time import perf_counter, process_time

import numpy as np

from sources import here, hold, labels, results, root, digest
from hold_fe import (ActivationPlane, archived, corner, energy, read, recover, solve,
                     trace, wide, write, G, data, peak, gamma)
from stages import alpha, weight


def open_fork(o, label):
    incoming = archived(o, label, "45")
    (internal, old, _, _), pending, totals, areas = incoming
    assert old.time == corner and old.shear == 82.e6 and not len(pending)
    assert internal.time < old.time and internal.shear < old.shear
    assert np.array_equal(o.live(old.d), old.theta > 0)
    assert np.array_equal(old.birth == 0, o.live(o.base))
    assert np.all(areas[:, old.theta == 0] == 0)
    with np.load(hold/"data"/label/"01/start.npz") as start:
        for key in start:
            value = pending if key == "pending" else getattr(internal if key[0]=="m" else old, key[1:])
            assert np.array_equal(start[key], value) and np.array_equal(np.signbit(start[key]), np.signbit(value))
    return incoming


def clock(label, index):
    """Use all archived endpoints. A's low is only an extra sample for B."""
    path = hold/"data"/label/f"{index:02}"
    raw = read(path/"stages.csv.gz")
    endpoints = [float(r["time"]) for r in raw[1::2]]
    grants = {}
    if (path/"events.csv").exists():
        grants = {float(r["low"]): len(r["keys"].split()) for r in read(path/"events.csv")}
    requested = np.loadtxt(path/"targets.txt", ndmin=1).tolist()
    assert endpoints == sorted(requested + list(grants))
    assert all(int(r["grant"]) == grants.get(float(r["time"]), 0) for r in raw[1::2])
    return endpoints, grants


def compare_phase(label, count):
    """Recover the archived sparse DG coefficients and test both stages of each pair."""
    with np.load(hold/"data"/label/"01/phase.npz") as archive:
        d = np.zeros(archive["shape"], wide)
        for step in range(count):
            with np.load(root/"A"/label/f"pair{step+1}.npz") as replayed:
                for j, name in enumerate(("md", "ed")):
                    d[archive["rows"]] = archive["phase"][2*step+j]
                    assert np.array_equal(d, replayed[name])
    return count*2*d.size


def replay(o, label, count=3):
    start = open_fork(o, label)
    (m, n, _, _), pending, totals, areas = start
    folder = hold/"data"/label/"01"
    times = clock(label, 1)[0][:count]
    path = root/"A"/label
    fields = recover(o, n)
    before = read(data/"blocks"/label/"45/stages.csv.gz")
    last = before[-1]
    assert float(last["time"]) == n.time and int(last["stage"]) == 1
    assert all(wide(last[k]) == fields[k] for k in energy)
    # Left derivative at 8 us closes the last ramp pair, right derivative vanishes.
    left_rate = 82.e6/8.e-6
    assert abs((n.shear-m.shear)/(n.time-m.time)/left_rate-1) < 1.e-10
    # Subtract beta/alpha times g work to isolate the e contribution without
    # reconstructing an earlier ramp parent or rerunning a ramp interval.
    end_work = wide(last["external"])-weight/alpha*wide(before[-2]["external"])
    assert end_work > 0
    assert abs(end_work-alpha*wide(last["dt"])*left_rate/G*fields["resultant"]) < 1.e-9
    solve(o, "A/"+label, start, times)
    print(label, "exact DG values", compare_phase(label, count))
    observed = trace(path)
    original = trace(folder)
    for key, x in observed.items():
        if key not in original:
            assert key == "change"
            continue
        y = original[key] if key == "keys" else original[key][:2*count]
        assert np.array_equal(x, y), key
    rows = read(path/"stages.csv.gz")
    for r, ref in zip(rows, read(folder/"stages.csv.gz")[:2*count], strict=True):
        assert r == ref, [(k, r[k], ref[k]) for k in r if r[k] != ref[k]]
        assert wide(r["wall_total"]) == totals[0] and wide(r["external"]) == 0
    dt = times[0]-corner
    assert float(rows[0]["time"]) == float(corner+gamma*dt)
    wrong = dt*fields["resultant"]*left_rate/G
    slip_power = o.ds@(n.f*n.V)
    assert wrong > 1 and slip_power > 0
    # TR and BDF2 weights on the same incoming velocity must survive the fork in A and B.
    for k, w in enumerate(((alpha, alpha), (weight, weight, alpha))):
        speeds = [n.V[n.theta>0], *observed["V"][:k+1]]
        change = (observed["slip"][k]-n.slip[n.theta>0])
        assert peak(change-dt*sum(q*v for q, v in zip(w, speeds))) < 1.e-15
    cost, = read(path/"cost.csv")
    return dict(clock=label, time=n.time, live=sum(n.theta>0), pending=len(pending),
                parent_g=m.time, last_ramp_work=last["external"], ramp_e_term=end_work, first_g=rows[0]["time"],
                first_e=rows[1]["time"], ramp_wall=totals[0], ramp_friction=totals[1],
                ramp_radiation=totals[2], false_wall_g=alpha*wrong, false_wall_e=weight*wrong,
                false_locked_g=alpha*dt*slip_power, false_locked_e=weight*dt*slip_power,
                false_locked_U_e=weight*dt*peak(n.V), matched=len(rows), factors=cost["factors"],
                seconds=cost["elapsed"], KiB=cost["KiB"], **{k: fields[k] for k in energy})


def modules():
    files = {}
    for mod in list(sys.modules.values()):
        file = getattr(mod, "__file__", None)
        if not file or not file.endswith(".py"):
            continue
        path = Path(file).absolute()
        if path.is_relative_to(root/"lib"):
            files[str(path.relative_to(root))] = digest(path)
        elif path.is_relative_to(hold):
            assert path.name == "hold_fe.py"
        elif path.is_relative_to(results) and not path.is_relative_to(here):
            name = path.relative_to(results)
            assert path.samefile(root/"lib"/name)
            files["lib/"+str(name)] = digest(path)
    (root/"modules.sha256").write_text("".join(f"{v}  {k}\n" for k,v in sorted(files.items())))


if __name__ == "__main__":
    start, cpu = perf_counter(), process_time()
    plane = ActivationPlane()
    assert (plane.nx, plane.ny) == (36, 24) and abs(plane.w.sum()-.375) < 1.e-14
    rows = []
    for name in labels:
        rows.append(replay(plane, name))
        write(root/"fork.csv", rows)
        print(rows[-1], flush=True)
    modules()
    print("reference total", perf_counter()-start, process_time()-cpu, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
