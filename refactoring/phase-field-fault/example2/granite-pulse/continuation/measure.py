"""Measure the two-rank continuation from accepted files, with times in SI."""
import argparse
import csv
from pathlib import Path
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from analyze import Case, compact, phase_summary, check_equation, records, write
from pulse_front import read_profiles

ROOT = HERE.parents[4]
OLD = ROOT / "build-granite-pulse"
WORK = ROOT / "build-granite-pulse-front"
LEVELS = (0.001, 0.010)


def rate_crossings(x, mid, rates, formed):
    crossings = []
    for level in LEVELS:
        active = (np.abs(rates) >= level) & formed
        for j in range(19, len(x)):
            hits = np.flatnonzero(active[:, j])
            row = dict(strip=j, x_m=x[j], threshold_m_s=level,
                       status="below" if formed[:, j].any() else "unformed",
                       below_mid_s="", above_mid_s="", interpolated_s="", step="",
                       signed_V_at_crossing_m_s="", active_last=int(active[-1,j]),
                       signed_V_last_m_s=rates[-1,j])
            if hits.size:
                i = hits[0]
                row.update(step=i+1, above_mid_s=mid[i], signed_V_at_crossing_m_s=rates[i,j])
                if i == 0 or not formed[i-1,j]:
                    row.update(status="above on first formed sample")
                else:
                    row.update(status="bracketed", below_mid_s=mid[i-1],
                               interpolated_s=np.interp(level, abs(rates[i-1:i+1,j]), mid[i-1:i+1]))
            crossings.append(row)
    return crossings


def tip_region(cells, cut):
    return sorted((tuple(lo), tuple(w), b.tobytes()) for lo,w,b in cells if lo[0]+w[0]>cut)


def measure(stages, max_step):
    old_end_ms, old_mid_ms, x, old_rates, old_formed = read_profiles()
    ends, mids = list(old_end_ms[:1560]/1000), list(old_mid_ms[:1559]/1000)
    rates, formed = list(old_rates[:1559]), list(old_formed[:1559])
    case = Case(stages[0])
    _,_,seed_cells = compact(OLD/"reference", 0, 2)
    seed = phase_summary(case, seed_cells, 16)
    cut = case.seed[0]-2*case.ell
    witness = phase_summary(case, [c for c in seed_cells if c[0][0]+c[1][0]>cut], 16)
    for k in ("001","005"):
        assert abs(witness["x"+k+"_m"]-seed["global_upper"+k+"_m"])<1e-12
    key = tip_region(seed_cells, cut)
    saved = seed
    tracks, folders = [], {}
    for directory in stages:
        paths = sorted(directory.glob("granite-strips-*.csv"))
        for path in paths:
            s = int(path.stem.split("-")[-1])
            if s == 1559 or s>max_step:
                continue
            if s in folders:
                # Optional seed file copied from the preceding segment.
                assert path.read_bytes() == (folders[s]/path.name).read_bytes()
                continue
            if s<=1562:
                for name in [path.name]+[f"granite-phase-{s:04}-r{r}.csv" for r in range(2)]:
                    assert (directory/name).read_bytes() == (OLD/"production/output"/name).read_bytes(), name
            end, st, cells = compact(directory,s,2)
            np.testing.assert_array_equal(st["section"],np.arange(48))
            np.testing.assert_array_equal(st["xi"],x)
            np.testing.assert_array_equal(np.isin(st["formed"],[0,1]), True)
            v, flags = st["V"], st["formed"].astype(bool)
            if s!=len(ends) or end<=ends[-1]:
                raise ValueError(f"Missing or repeated accepted interval at {s}")
            mids.append(.5*(ends[-1]+end))
            ends.append(end)
            rates.append(v)
            formed.append(flags)
            k = tip_region(cells, cut)
            if k != key:
                saved = phase_summary(case,cells,16)
                # Only reuse the answer if a seed-connected witness in the
                # retained region attains the bound everywhere farther out.
                local = phase_summary(case,[c for c in cells if c[0][0]+c[1][0]>cut],16)
                key = k if all(abs(local["x"+lev+"_m"]-saved["global_upper"+lev+"_m"])<1e-12
                               for lev in ("001","005")) else None
            rows = records([directory/f"tip-rows-{s}-r{r}.csv" for r in (0,1)])
            if len(rows)!=18:
                raise ValueError(f"Incomplete accepted tip balance at step {s}")
            net = min(rows,key=lambda r:float(r["residual_J_m"]))
            highest = max(rows,key=lambda r:float(r["drive_J_m"]))
            for r in rows:
                residual, cost, gradient, drive = (float(r[c]) for c in
                                  ("residual_J_m","AT1_J_m","gradient_faces_J_m","drive_J_m"))
                if not abs(residual-(cost+gradient-drive))<2e-13:
                    raise ValueError(f"Phase balance at {s}/{r['row']}")
            j = np.argmax(abs(v))
            rec = dict(step=s, end_s=end, mid_s=mids[s-1], dt_s=end-ends[s-1],
                       fastest=int(j), fastest_signed_m_s=v[j], V19_m_s=v[19],
                       V32_m_s=v[32], V35_m_s=v[35], formed36=int(flags[36]),
                       formed_count=int(flags.sum()), x001_m=saved["x001_m"], x005_m=saved["x005_m"],
                       dx001_m=saved["x001_m"]-seed["x001_m"], dx005_m=saved["x005_m"]-seed["x005_m"],
                       ahead_abs_phase_bound=saved["ahead_phi_abs_bound"],
                       max_row_drive_J_m=highest["drive_J_m"], min_row_residual_J_m=net["residual_J_m"],
                       limiting_phase_row=net["row"], AT1_J_m=net["AT1_J_m"], gradient_faces_J_m=net["gradient_faces_J_m"],
                       drive_on_limiting_row_J_m=net["drive_J_m"])
            for h in LEVELS:
                ids = np.flatnonzero(flags & (abs(v)>=h) & (np.arange(48)>=19))
                rec[f"rightmost_{int(h*1000)}mm_s"] = ids[-1] if ids.size else -1
            tracks.append(rec)
            folders[s]=directory
    return tracks, folders, rate_crossings(x,np.array(mids),np.array(rates),np.array(formed))


def sample_events(tracks, folders, crossings, dest):
    events = [(f"strip {r['strip']} first {r['threshold_m_s']*1000:g} mm/s", r["step"])
              for r in crossings if r["strip"] in (32,35) and r["step"]!=""]
    for label,key,choose in (("largest mechanical drive","max_row_drive_J_m",max),
                             ("least net phase resistance","min_row_residual_J_m",min)):
        peak = choose(tracks,key=lambda r:float(r[key]))["step"]
        for offset in (-1,0,1):
            if peak+offset in folders:
                events.append((label+f" {offset:+d} step",peak+offset))
    all_tracks = {r["step"]:r for r in tracks}
    historical = WORK/"taper1/output"
    ready = (WORK/"taper1/verified").exists()
    with tempfile.TemporaryDirectory() as temp:
        sample = Path(temp)/"selected/output"
        sample.mkdir(parents=True)
        for s in sorted({s for _,s in events}):
            source = folders.get(s)
            if source is None and ready and (historical/f"tip-rows-{s}-r0.csv").is_file():
                source = historical
                a = np.loadtxt(source/f"granite-strips-{s:04}.csv", delimiter=",", skiprows=1)
                b = np.loadtxt(OLD/f"production/output/granite-strips-{s-1:04}.csv",delimiter=",",skiprows=1)
                all_tracks[s] = dict(step=s,mid_s=(a[0,0]+b[0,0])/2,V19_m_s=a[19,4],V35_m_s=a[35,4])
            if source is not None:
                for name in ("points","rows"):
                    for r in (0,1):
                        p=source/f"tip-{name}-{s}-r{r}.csv"
                        (sample/p.name).symlink_to(p.resolve())
        terms,_,_ = check_equation(Path(temp),all_tracks.values())
    by_step = {r["step"]:r for r in terms}
    selected = [dict(event=label,**by_step[s]) for label,s in events if s in by_step]
    write(dest/"phase-balance.csv",selected)
    for _, s in events:
        if s not in by_step: print(f"Awaiting historical balance for accepted step {s}")


def timing(stages):
    def stamp(s):
        return max((stages[0]/f"granite-{suffix}").stat().st_mtime_ns for suffix in
                   (f"strips-{s:04}.csv",f"phase-{s:04}-r0.csv",f"phase-{s:04}-r1.csv"))
    if not (stages[0]/"granite-strips-1662.csv").exists():
        return
    def clock(s):
        path = stages[0]/f"granite-strips-{s}.csv"
        with path.open() as stream: return float(next(csv.DictReader(stream))["time_s"])
    seconds=(stamp(1662)-stamp(1562))/1e9
    delta=clock(1662)-clock(1562)
    print(f"First 100 new steps 1563–1662: {seconds:.3f} s for {delta*1e6:.6f} µs, "
          f"{seconds/100:.3f} s/step. At this throughput, 250 µs takes {seconds*.00025/delta/3600:.2f} h.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--through",type=int,required=True,help="last fully published step")
    p.add_argument("--dest",type=Path,default=WORK/"measurements")
    args=p.parse_args()
    stages=[d/"output" for d in (WORK/"stage1",WORK/"stage2") if (d/"output").exists()]
    tracks,folders,crossings=measure(stages,args.through)
    assert tracks[-1]["step"]==args.through and all(b["step"]==a["step"]+1 for a,b in zip(tracks,tracks[1:]))
    args.dest.mkdir(exist_ok=True,parents=True)
    write(args.dest/"trajectory.csv",tracks)
    write(args.dest/"arrivals.csv",crossings)
    sample_events(tracks, folders, crossings, args.dest)
    timing(stages)
    print(tracks[-1])


if __name__=="__main__":
    main()
