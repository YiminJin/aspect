"""Compare completed replays to the accepted trajectory at physical clocks."""
import csv
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from attempts import attempts, write
from replay import CASES, ROOT, WORK

sys.path.insert(0, str(ROOT / "benchmarks/granite_fault_growth/amr"))
from granite_history import Case, compact, phase_summary

HERE = Path(__file__).resolve().parent


def history(folder, first, last):
    frames = []
    for s in range(first,last+1):
        a = np.loadtxt(folder / f"granite-strips-{s:04d}.csv",delimiter=",",skiprows=1)
        assert a.shape == (48,8) and np.isfinite(a).all() and np.all(a[:,0]==a[0,0])
        np.testing.assert_array_equal(a[:,1],np.arange(48))
        frames.append(a)
    a = np.stack(frames)
    assert np.all(a[:,:,2]==a[0,:,2]) and np.all(np.diff(a[:,0,0])>0)
    return a


def first_arrival(a, j, q):
    active = (a[1:,j,4]>=q) & (a[1:,j,3]==1)
    hits = np.flatnonzero(active)
    mid = (a[:-1,0,0]+a[1:,0,0])*.5
    if not len(hits) or hits[0]==0:
        return None
    k = hits[0]
    t = np.interp(q, a[k:k+2,j,4], mid[k-1:k+1])
    return mid[k-1], t, mid[k]


def phase(folder, step):
    _,_,cells = compact(folder,step,2)
    return phase_summary(Case(folder),cells,16)


def settings(tree, prefix=()):
    if not isinstance(tree, dict):
        return {prefix: tree}
    if "value" in tree:
        return {prefix: tree["value"]}
    return {path: value for key,child in tree.items()
            for path,value in settings(child,prefix+(key,)).items()}


def compare():
    completed, crossings, profiles = [], [], {}
    catalogue = list(csv.DictReader((HERE.parent/"front-speed-2363/arrivals.csv").open()))
    for window,(first,last,_,source,_) in CASES.items():
        folder = source / "output"
        ref = history(folder,first,last)
        ref_phase = phase(folder,last)
        marks = [(int(r["strip"]),float(r["threshold_m_s"])) for r in catalogue
                 if r["above_step"] and first<int(r["above_step"])<=last]
        profiles[window] = [("archive",ref)]
        for meta in sorted((WORK/window).glob("*/timing.json")):
            d = meta.parent
            timing = json.loads(meta.read_text())
            if timing["exit_code"]:
                continue
            out = d / "output"
            original = settings(json.loads((folder/"parameters.json").read_text()))
            actual = settings(json.loads((out/"parameters.json").read_text()))
            assert actual.keys()==original.keys()
            controls = {("End time",):timing["end_s"],
                        ("Time stepping","Fault RSF","Proposal safety factor"):timing["factor"],
                        ("Time stepping","Fault RSF","Maximum slip fraction"):timing["slip"]}
            for key,val in actual.items():
                if key in controls:
                    assert float(val)==controls[key]
                else:
                    assert val==original[key], key
            s = max(int(p.stem.split("-")[-1]) for p in out.glob("granite-strips-*.csv"))
            a = history(out,first,s)
            np.testing.assert_array_equal(a[0],ref[0])
            np.testing.assert_array_equal(a[:,:,2],np.broadcast_to(ref[0,:,2],a[:,:,2].shape))
            assert abs(a[-1,0,0]-ref[-1,0,0])<1e-14
            native = phase(out,s)
            counts = attempts(d/"solver.log")
            accepted = [r for r in counts if r["outcome"]=="accepted"]
            rejected = [r for r in counts if r["outcome"]!="accepted"]
            assert len(accepted)==len(a)-1 and all(r["outcome"]!="interrupted" for r in counts)
            with (d/"events.csv").open() as f:
                events = list(csv.DictReader(f))
            start = next(float(e["wall_s"]) for e in events if e["event"].startswith("*** Timestep"))
            starts = [float(e["wall_s"]) for e in events if e["event"].startswith("*** Timestep")]
            assert len(starts)==len(counts)
            fail_s = sum(starts[i+1]-starts[i] for i,r in enumerate(counts) if r["outcome"]!="accepted")
            di = (a[-1,:,5]-a[0,:,5])
            dri = (ref[-1,:,5]-ref[0,:,5])
            pk = np.unravel_index(np.argmax(np.where(a[1:,:,3],a[1:,:,4],-np.inf)),a[1:,:,4].shape)
            refpk = np.max(ref[1:,:,4])
            age = np.abs(np.log(a[-1,:,6]/ref[-1,:,6]))
            mid, rm = [(h[:-1,0,0]+h[1:,0,0])/2 for h in (a,ref)]
            # Compare midpoint fields on the union of clocks inside their common support.
            common = np.union1d(mid,rm)
            common = common[(common>=max(mid[0],rm[0])) & (common<=min(mid[-1],rm[-1]))]
            diff = np.stack([np.interp(common,mid,a[1:,j,4])-np.interp(common,rm,ref[1:,j,4]) for j in range(48)])
            near = np.interp(common[-1],mid,a[1:,35,4])
            nr = np.interp(common[-1],rm,ref[1:,35,4])
            wall = timing["elapsed_s"]-start
            errs = []
            for j,q in sorted(marks):
                lb,tr,ub = first_arrival(ref,j,q)
                found = first_arrival(a,j,q)
                lo,t,hi = found if found is not None else (np.nan,)*3
                errs.append(max(abs((hi-lb)*1e6),abs((ub-lo)*1e6)) if found else np.inf)
                crossings.append(dict(window=window,case=d.name,strip=j,threshold_m_s=q,
                    ref_lower_ms=lb*1e3,ref_arrival_ms=tr*1e3,ref_upper_ms=ub*1e3,
                    lower_ms=lo*1e3,arrival_ms=t*1e3,upper_ms=hi*1e3,error_us=(t-tr)*1e6,
                    lower_error_us=(lo-ub)*1e6,upper_error_us=(hi-lb)*1e6))
            end_slip=a[-1,:,5]-ref[-1,:,5]
            hp = a[pk[0]+1,pk[1],4]
            row=dict(window=window,case=d.name,safety=timing["factor"],slip_budget=timing["slip"],log_age_budget=.1,
                     accepted=len(accepted),rejected=len(rejected),friction_rejects=sum(r["outcome"]=="friction upper bound" for r in rejected),
                     completed_age_rejects=sum(r["outcome"]=="completed age" for r in rejected),
                     completed_slip_rejects=sum(r["outcome"] in ("completed slip","completed slip_and_age") for r in rejected),
                     age_limited_proposals=sum(r["criterion"]=="age" for r in accepted),
                     median_step_us=np.median(np.diff(a[:,0,0]))*1e6,
                     accepted_linear_s=sum(r["linear_solve_s"] for r in accepted),
                     startup_s=start,wall_s=wall,failed_s=fail_s,throughput_us_min=(ref[-1,0,0]-ref[0,0,0])*60e6/wall,
                     peak_m_s=hp,peak_strip=pk[1],peak_ms=mid[pk[0]]*1e3,peak_error_pct=100*(hp/refpk-1),
                     max_increment_um=np.max(np.abs(di))*1e6,increment_strip=np.argmax(abs(di)),
                     increment_error_pct=100*(np.max(abs(di))/np.max(abs(dri))-1),
                     max_endpoint_slip_error_nm=np.max(abs(end_slip))*1e9,slip_error_strip=np.argmax(abs(end_slip)),
                     max_abs_log_age_error=age.max(),age_error_strip=np.argmax(age),
                     common_tip_mid_ms=common[-1]*1e3,tip35_m_s=near,tip35_error_pct=100*(near/nr-1),
                     peak_matched_rate_error_m_s=np.max(abs(diff)),x001_m=native["x001_m"],x005_m=native["x005_m"],
                     ahead_abs_phase_bound=native["ahead_phi_abs_bound"],formed_count=int(a[-1,:,3].sum()),
                     changed_formed=int(np.count_nonzero(a[-1,:,3]!=ref[-1,:,3])),
                     max_bracket_error_us=max(errs))
            row["passes"] = (max(errs)<=1 and abs(row["peak_error_pct"])<=2 and abs(row["increment_error_pct"])<=2
                             and not row["changed_formed"] and all(abs(native[k]-ref_phase[k])<1e-12 for k in
                              ("x001_m","x005_m","ahead_phi_abs_bound")))
            completed.append(row)
            if d.name not in ("baseline-repeat","safety-repeat","slip-repeat"):
                profiles[window].append((d.name,a))
            if d.name.startswith("baseline"):
                for k in range(first+1,last+1):
                    for key in (f"granite-strips-{k:04}.csv",*[f"granite-phase-{k:04}-r{r}.csv" for r in (0,1)]):
                        if (out/key).read_bytes() != (folder/key).read_bytes():
                            raise ValueError(f"Baseline differs at {window}/{d.name}/{key}")
    write("measurements.csv",completed)
    write("arrivals.csv",crossings)
    return completed, crossings, profiles


def plot(completed, crossings, profiles):
    fig,axes = plt.subplots(1,3,figsize=(13,4),layout="constrained",
                            gridspec_kw={"width_ratios":[1,1,1.3]})
    labels = {"archive":"Archive"}
    for r in completed:
        labels[r["case"]] = f"{r['safety']:g} / {r['slip_budget']:g}"
    colors={"archive":"#222222","safety":"#188577","slip":"#b45a20","baseline":"#4275a1","slip1":"#76477f"}
    for ax,(j,q) in zip(axes,( (26,.01),(23,.1) )):
        for name,a in profiles["interior"]:
            if name=="baseline": continue
            mid=500*(a[:-1,0,0]+a[1:,0,0])
            arr=next(r for r in crossings if r["window"]=="interior" and r["strip"]==j)
            x=(mid-arr["ref_arrival_ms"])*1000
            visible=np.abs(x)<1.5
            ax.plot(x[visible],a[1:,j,4][visible]*1e3,label=labels[name],color=colors.get(name),marker=".",ms=4,lw=1)
        ax.axhline(q*1000,color=".6",ls=":")
        ax.set(xlim=(-1.1,1.1),title=f"Strip {j} · {q:g} m/s",xlabel="Time from archive arrival (µs)",
               ylabel="Signed slip rate (mm/s)")
        ax.legend(fontsize=8,title="Factor / slip fraction",title_fontsize=8)
    ax=axes[2]
    for n,window in enumerate(CASES):
        for k,name in enumerate(("baseline","safety","slip","slip1")):
            vals=[r["throughput_us_min"] for r in completed if r["window"]==window and r["case"].split("-")[0]==name]
            if vals:
                base=np.mean([r["throughput_us_min"] for r in completed if r["window"]==window and r["case"].startswith("baseline")])
                x=n+(k-1.5)*.20
                ax.bar(x,np.mean(vals)/base,width=.16,color=colors[name],label=labels[name] if n==0 else None)
                ax.plot([x]*len(vals),np.array(vals)/base,"k.",ms=3)
    ax.axhline(1,color=".6",lw=.8)
    ax.set(xticks=[0,1],xticklabels=["Interior","Late"],ylabel="Throughput / mean baseline throughput",
           title="Physical time advanced per wall minute",ylim=(0,None))
    ax.legend(fontsize=8,title="Factor / slip fraction",title_fontsize=8)
    fig.savefig(HERE/"granite-event-timesteps.png",dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    plot(*compare())
