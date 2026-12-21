"""Reduce paired measurements without invoking either FE code."""
from pathlib import Path
import csv
import gzip
import sys

import numpy as np

from states import runs, large

here = Path(__file__).resolve().parent
sides = ("ASPECT", "Python")


def table(path):
    with (gzip.open(path,"rt") if path.suffix == ".gz" else path.open()) as source:
        return list(csv.DictReader(source))


def save(path, rows):
    with path.open("w") as stream:
        writer = csv.DictWriter(stream, sorted(set().union(*rows)), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def signals(path, name):
    with np.load(path/"traces"/(name+".npz")) as z:
        return {k:z[k] for k in z}


def extrema(path):
    fields = ("displacement", "pressure", "normal", "spring_Pa", "shear", "reaction",
              "normalized", "damage", "A", "force", "speed", "new_f", "new_V",
              "theta", "travel_m", "slip_m", "point_history", "energy", "power",
              "external_gap", "friction_gap", "radiation_gap", "clock", "move", "mask_difference",
              "signed_reversals", "obstacle_gap", "numerical_gap", "raw_gap",
              "signs", "held_signs", "opposed_peak", "actual", "rebuilt",
              "native_sub", "python_sub", "original", "mixed", "tight")
    locations = dict(normalized="reaction_row", pressure="pressure_node", damage="phase_row",
                     force="force_key", speed="speed_key", actual="actual_row", rebuilt="rebuilt_row",
                     native_sub="native_row", python_sub="python_row", original="original_key",
                     mixed="mixed_key", tight="tight_key")
    matches = table(path/"matched.csv.gz")
    for name in runs:
        rows = [r for r in matches if r["run"] == name]
        for k in fields:
            values = np.array([r[k] for r in rows], np.longdouble)
            i = np.argmax(values)
            nonzero = np.flatnonzero(values)
            j = nonzero[0] if len(nonzero) else 0
            key = locations.get(k)
            yield dict(run=name, field=k, maximum=values[i], worst_time=rows[i]["time"],
                       worst_stage=rows[i]["stage"], index=rows[i].get(key, "") if values[i] else "",
                       first_time=rows[j]["time"] if len(nonzero) else "", first=values[j],
                       first_index=rows[j].get(key, "") if len(nonzero) else "",
                       samples=len(rows), unequal=len(nonzero))


def timing(path, a, b):
    # Exact intersection only. An intermediate TR clock is a physical
    # observation, never an accepted parent on the other path.
    x, y = signals(path, a), signals(path, b)
    for j, solver in enumerate(sides):
        t, i, k = np.intersect1d(x["time"][2:,j], y["time"][2:,j], return_indices=True)
        i, k = i+2, k+2
        assert len(t)
        u, v = x["V"][i,j], y["V"][k,j]
        delta = abs(u-v)
        scale = np.maximum(abs(u), abs(v))
        initial = (x["keys"]>=1154) & (x["keys"]<=1217)
        scale[:,~initial] = 0.
        row = dict(left=a, right=b, solver=solver, samples=len(t), new_speed=np.max(delta[:,~initial]))
        for field in ("f","V","slip","travel","theta","mixed","tight"):
            if field in ("mixed","tight"):
                eps = 1.e-4 if field == "mixed" else 1.e-5
                error = delta/(1.e-8+eps*scale)
            else:
                error = abs(x[field][i,j]-y[field][k,j])
            m,n = np.unravel_index(error.argmax(), error.shape)
            row.update({field:error[m,n], field+"_time":t[m], field+"_key":x["keys"][n]})
        row["original"] = row["V"]/1.e-8
        if a=="active32":
            # Reuse the published transfer observation at established key 1217.
            def transfer(s):
                first = np.flatnonzero(s["theta"][:,j,0]>0)[0]
                series = s["slip"][:,j,np.flatnonzero(s["keys"]==1217).item()]
                return s["time"][first-1,j], series[-1]-series[1], series[-1]-series[first-1]
            p, q = transfer(x), transfer(y)
            row.update(origin=abs(p[0]-q[0]), full=abs(p[1]/q[1]-1), since=abs(p[2]/q[2]-1),
                       support=np.count_nonzero((x["theta"][i,j]>0)!=(y["theta"][k,j]>0)))
        yield row


def events(path, name):
    rows = [r for r in table(path/"matched.csv.gz") if r["run"] == name]
    indices = [i for i,r in enumerate(rows) if int(r["count"]) == 260]
    first = indices[0]
    t = np.array([float(r["time"]) for r in rows])
    assert t[-1] == 5.75e-6
    for stop, release in ((3689,4007), (4086,3768)):
        for label in ("native", "python"):
            inc = lambda j:np.array([r[f"{label}_inc{j}"] for r in rows], np.longdouble)
            move = inc(release)>0
            ends = inc(stop)>0
            i, = 1+first+np.flatnonzero(np.diff(move[first:]))
            j, = 1+first+np.flatnonzero(np.diff(ends[first:]))
            assert not move[first] and ends[first] and i < j
            r0, r1, s0, s1 = t[i-1], t[i], t[j-2], t[j]
            # Compare a strict joint hold on the next full increment and
            # subsequent observations. j itself can straddle cessation.
            R = np.array([r[f"native_r{stop}"] for r in rows], np.longdouble)
            S = np.array([r[f"python_r{stop}"] for r in rows], np.longdouble)
            gap = abs(R[j:]-S[j:])/np.minimum(R[j:], S[j:])
            assert np.minimum(R[j:], S[j:]).min()>0
            assert np.all(inc(stop)[j:] == 0)
            next_pair = 2*((j+1)//2+1)
            assert next_pair+4 <= len(rows)
            yield dict(run=name, side=label, stop=stop, release=release, release_lo=r0,
                       release_hi=r1, stop_lo=s0, stop_hi=s1, overlap_lo=s0-r1, overlap_hi=s1-r0,
                       last_positive=inc(stop)[j-1], simultaneous=j-i, straddle_ratio=gap[0],
                       first_hold=t[j+1], first_R=(R if label=="native" else S)[j+1],
                       first_ratio=gap[1], following_ratio=gap[next_pair-j:next_pair-j+4].max(), final_ratio=gap[-1],
                       all_held=gap[1:].max())


def spans(path):
    """Net growth between common clocks, with reactions on wholly held spans."""
    matches = table(path/"matched.csv.gz")
    grids = [[r for r in matches if r["run"] == name] for name in ("active32", "active64")]
    stamps = [np.array([float(g[0]["start"]), *[float(r["time"]) for r in g]]) for g in grids]
    times, coarse, fine = np.intersect1d(*stamps, return_indices=True)
    assert times[0] == 5.71875e-6 and times[-1] == 5.75e-6
    for k in range(1, len(times)):
        parts = [g[indices[k-1]:indices[k]] for g,indices in zip(grids, (coarse, fine))]
        for side in ("native", "python"):
            for row in (3689, 4007, 4086, 3768):
                def values(segment, key):
                    return np.array([r[f"{side}_{key}{row}"] for r in segment], np.longdouble)
                growth = [values(s, "inc") for s in parts]
                a, b = [x.sum() for x in growth]
                x, y = [values(s, "r")[-1] for s in parts]
                held = not (a or b)
                ratio = abs(x-y)/min(x,y) if held and min(x,y)>0 else (np.inf if held else "")
                yield dict(side=side, row=row, start=times[k-1], time=times[k], coarse=a, fine=b,
                           stages32=len(growth[0]), stages64=len(growth[1]), R32=x, R64=y,
                           final_motion_diff=int((growth[0][-1]>0)!=(growth[1][-1]>0)),
                           movement_diff=int((a>0)!=(b>0)), held=int(held), ratio=ratio)


def peaks(path):
    for name in runs:
        s = signals(path, name)
        for j, side in enumerate(sides):
            t = s["time"][2:, j]
            for group in ("established", "new"):
                old = (s["keys"]>=1154)&(s["keys"]<=1217)
                live = old if group == "established" else ~old
                speed = s["V"][2:, j][:,live]
                if not s["theta"][2:,j][:,live].any():
                    continue
                m, n = np.unravel_index(abs(speed).argmax(), speed.shape)
                yield dict(run=name, side=side, group=group, time=t[m],
                           key=s["keys"][live][n], signed_rate=speed[m,n],
                           peak_abs_force=np.max(abs(s["f"][2:,j][:, live])))


def summarize(path):
    save(path/"extrema.csv", list(extrema(path)))
    save(path/"peaks.csv", list(peaks(path)))
    save(path/"spans.csv", list(spans(path)))
    pairs = (("alias","alias-half"), ("parent","parent-half"), ("iAll","iDeep"), ("active32","active64"))
    save(path/"timing.csv", [row for a,b in pairs for row in timing(path, a, b)])
    save(path/"events.csv", [row for name in large for row in events(path, name)])


if __name__ == "__main__":
    summarize(Path(sys.argv[1]) if len(sys.argv)>1 else here/"data")
