"""Compare two continuations of the same accepted granite checkpoint by physical time."""
import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np

from qualification import Case, compact, phase_summary, plt


def read(path, parent, last_step=None):
    last=np.loadtxt(sorted((parent/"output").glob("granite-strips-*.csv"))[-1],delimiter=",",skiprows=1)
    files=sorted((path/"output").glob("granite-strips-*.csv"))
    if last_step is not None:
        files=[f for f in files if int(f.stem.split("-")[-1])<=last_step]
        if int(files[-1].stem.split("-")[-1])!=last_step:
            raise ValueError(f"Requested step {last_step} is missing from {path}")
    data=np.stack([last]+[np.loadtxt(f,delimiter=",",skiprows=1) for f in files])
    if not np.isfinite(data).all() or np.any(np.diff(data[:,0,0])<=0):
        raise ValueError("Invalid resumed physical frames")
    # All native clocks are independent of the text precision of the printed solver time.
    t=data[:,0,0]
    rate=data[1:,:,4]
    mid=(t[1:]+t[:-1])*.5
    ids=[int(f.stem.split("-")[-1]) for f in files]
    # Use the accepted ASPECT durations directly. Subtracting 0.1 s clocks
    # loses up to 7e-18 s on the final sub-microsecond intervals.
    stats=np.loadtxt(path/"output/statistics",usecols=(0,1,2))
    actual_dt=stats[ids,2]
    np.testing.assert_array_equal(stats[ids,0],ids)
    np.testing.assert_allclose(actual_dt,np.diff(t),atol=2e-17,rtol=5e-13)
    np.testing.assert_allclose(np.diff(data[:,:,5],axis=0),rate*actual_dt[:,None],atol=2e-19,rtol=0)
    i=np.unravel_index(np.argmax(abs(rate)),rate.shape)
    step=int(files[-1].stem.split("-")[-1])
    _,_,cells=compact(path/"output",step,2)
    f=phase_summary(Case(path/"output"),cells,16)
    log=(path/"stdout").read_text()
    if last_step is None:
        wall,code=np.loadtxt(path/"timing.txt")
    else:
        # Read the common accepted prefix of a longer requested calculation.
        # Disk observation clocks measure launch-to-publication on this machine.
        next_attempt=re.search(rf"^\*\*\* Timestep {last_step+1}:",log,re.MULTILINE)
        if next_attempt:
            log=log[:next_attempt.start()]
        wall=files[-1].stat().st_mtime-(path/"run.prm").stat().st_mtime
        code=None
    work=np.array(re.findall(r"Growing RSF work: evaluations=(\d+) refreshes=(\d+) fallbacks=(\d+)",log),int)
    summary=dict(last_endpoint_ms=t[-1]*1000,initial_endpoint_ms=t[0]*1000,physical_steps=len(mid),
                 last_midpoint_ms=mid[-1]*1000,final_peak_um_s=abs(rate[-1]).max()*1e6,
                 maximum_um_s=abs(rate[i])*1e6,maximum_midpoint_ms=mid[i[0]]*1000,max_strip=int(i[1]),
                 initial_peak_um_s=abs(last[:,4]).max()*1e6,near_final_um_s=rate[-1,35]*1e6,
                 dt_min_ms=min(np.diff(t))*1e3,dt_max_ms=max(np.diff(t))*1e3,formed=int(data[-1,:,3].sum()),
                 front_001=f["x001_m"],front_005=f["x005_m"],ahead=f["ahead_phi_abs_bound"],wall_s=wall,
                 exit=int(code) if code is not None else None,retries=log.count("Repeating the current time step"),
                 evals=int(work[:,0].sum()),refreshes=int(work[:,1].sum()),fallbacks=int(work[:,2].sum()),
                 global_corrections=sum(int(n)>0 for n in re.findall(r"Midpoint iteration (\d+),",log)),
                 krylov_iterations=sum(map(int,re.findall(r"Growing FGMRES iterations (\d+)",log))))
    local_peak=abs(rate).max(axis=1)
    summary.update(first_midpoint_ms=mid[0]*1000,first_peak_um_s=local_peak[0]*1e6,
                   peak_strictly_increasing=bool(np.all(np.diff(local_peak)>0)),
                   maximum_slip_over_dc=float(abs(data[-1,:,5]).max()/1e-6),
                   near_slip_over_dc=float(data[-1,35,5]/1e-6),
                   cost_s_per_ms=wall/((t[-1]-t[0])*1e3))
    rejections=re.findall(r"Midpoint friction rejected strip (\d+) with free rate (\S+) m/s, mobility (\S+) m/\(Pa s\) and dt (\S+) s",log)
    summary.update(friction_rejections=len(rejections))
    if rejections:
        k,v,m,dt=rejections[0]
        summary.update(first_rejected_strip=int(k),first_rejected_free_rate_m_s=float(v),
                       first_rejected_mobility_m_per_Pa_s=float(m),first_rejected_dt_ms=float(dt)*1000)
    return summary,t,data


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("work",type=Path)
    p.add_argument("parent")
    p.add_argument("cases",nargs="+")
    p.add_argument("--write",type=Path)
    p.add_argument("--last-step",type=int,help="Compare an accepted prefix through this step at the observed publication wall time.")
    p.add_argument("--plot",type=Path)
    p.add_argument("--steps",type=Path)
    a=p.parse_args()
    out={}
    shared={}
    rows=[]
    for name in a.cases:
        out[name],t,v=read(a.work/name,a.work/a.parent,a.last_step)
        shared[name]=t,v
        for i in range(1,len(t)):
            peak=int(np.argmax(abs(v[i,:,4])))
            rows.append(dict(case=name,endpoint_s=t[i],midpoint_s=.5*(t[i]+t[i-1]),dt_s=t[i]-t[i-1],
                             peak_id=peak,peak_um_s=v[i,peak,4]*1e6,near_um_s=v[i,35,4]*1e6,
                             peak_slip_m=v[i,peak,5],near_slip_m=v[i,35,5],near_age_s=v[i,35,6]))
    reference=a.cases[0]
    for name in a.cases[1:]:
        t,v=shared[name]
        t0,v0=shared[reference]
        # Adaptive retries can lead to different accepted intervals. Only pair
        # midpoint rates directly when both interval endpoints agree.
        paired=[]
        for i in range(1,len(t)):
            j=int(np.argmin(abs(t0-t[i])))
            if j and max(abs(t[i-1:i+1]-t0[j-1:j+1]))<1e-12:
                paired.append(v[i]-v0[j])
        record=dict(matched_intervals=len(paired))
        if paired:
            error=np.max(abs(np.stack(paired)),axis=(0,1))
            record.update(rate_m_s=error[4],slip_m=error[5],age_s=error[6])
        out[f"{name}_minus_{reference}"]=record
    print(json.dumps(out,indent=2))
    if a.write:
        a.write.write_text(json.dumps(out,indent=2)+"\n")
    if a.steps:
        with a.steps.open("w") as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    if a.plot:
        fig,(speed,ratio)=plt.subplots(2,1,figsize=(7,5),sharex=True,layout="constrained")
        for name,(t,v) in shared.items():
            clock=(t[1:]+t[:-1])*500
            peak=np.max(abs(v[1:,:,4]),axis=1)*1e6
            near=v[1:,35,4]*1e6
            label="Lagged state" if "lagged" in name else "Safeguarded Newton"
            marker="x" if "lagged" in name else "o"
            speed.plot(clock,peak,label=label,marker=marker,mfc="none",ms=3)
            ratio.plot(clock,near,marker=marker,mfc="none",ms=3)
        speed.set_ylabel("Fastest strip (µm/s)")
        if np.max(peak)/np.min(peak)>30:
            speed.set_yscale("log")
        ratio.set_ylabel("Near-tip strip 35 (µm/s)")
        ratio.set_xlabel("Physical midpoint (ms)")
        speed.legend()
        fig.savefig(a.plot,dpi=180)


if __name__=="__main__":
    main()
