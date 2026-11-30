"""Measure strip rates at actual stage clocks and phase, slip and stress at physical endpoints."""
import argparse
import collections
import csv
import hashlib
import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
sys.path.insert(0,str(HERE.parent/"observed-25ms"))
from analyze import Case, compact, phase_summary, sample_stress

REF=Path.home()/"Documents/tmp/pf-rsf/example2_granite/output-granite-observed"
CASES=("newton-625","lagged-625","newton-1250","lagged-1250")


def read_frames(folder, archive=False):
    rows=[]
    for path in sorted(folder.glob("granite-strips-*.csv")):
        data=np.loadtxt(path,delimiter=",",skiprows=1)
        np.testing.assert_array_equal(data[:,1],np.arange(48))
        np.testing.assert_array_equal(data[:,2],(np.arange(48)+.5)/32)
        if np.any(~np.isfinite(data)) or np.any(data[:,0]!=data[0,0]):
            raise ValueError(f"Invalid frame in {path}")
        rows.append(data)
    series=np.stack(rows)
    t=series[:,0,0]
    if not (np.all(np.diff(t)>0) and t[0]==0):
        raise ValueError("Incomplete fresh-start series")
    np.testing.assert_allclose(np.diff(series[:,:,5],axis=0),series[1:,:,4]*np.diff(t)[:,None],rtol=0,atol=2e-20)
    np.testing.assert_array_equal(series[1:,:,3],np.tile(np.arange(48)<36,(len(series)-1,1)))
    # Independent endpoint age reconstruction, including the intact locked strips.
    age=np.ones((len(t),48))
    for i,dt in enumerate(np.diff(t),1):
        z=abs(series[i,:,4])*dt/1e-6
        comp=np.ones_like(z)
        np.divide(-np.expm1(-z),z,out=comp,where=z!=0)
        age[i]=age[i-1]*np.exp(-z)+dt*comp
    if not archive:
        np.testing.assert_allclose(series[:,:,6],age,atol=3e-13,rtol=0)
    return t,series,age


def phase_history(folder, t):
    p=Case(folder)
    cache={}
    rows=[]
    for i in range(len(t)):
        pair=tuple(hashlib.sha256((folder/f"granite-phase-{i:04d}-r{rank}.csv").read_bytes()).digest() for rank in (0,1))
        if pair not in cache:
            _,_,cells=compact(folder,i,2)
            s=phase_summary(p,cells,16)
            cache[pair]=[s["x001_m"],s["x005_m"],s["ahead_phi_abs_bound"]]
        rows.append(cache[pair])
    return np.array(rows)


def interpolate(query,t,reference):
    if min(query)<t[0]-1e-14 or max(query)>t[-1]+1e-14:
        raise ValueError("Unbracketed reference midpoint")
    return np.array([np.interp(query,t,y) for y in reference.T]).T


def common_clocks(candidate, dense):
    """Return indices of independently observed, coincident physical endpoints."""
    pairs=[]
    for i,time in enumerate(candidate):
        j=int(np.argmin(abs(dense-time)))
        if abs(dense[j]-time)<1e-13:
            pairs.append((i,j))
    return np.asarray(pairs,dtype=int).T


def costs(case):
    run=(case/"stdout").read_text()
    stats=np.loadtxt(case/"output/statistics",usecols=(0,1,2,3,7))
    np.testing.assert_array_equal(stats[:,0],np.arange(len(stats)))
    np.testing.assert_array_equal(stats[:,3],738)
    # A positive iteration index counts one completed global correction.
    it=re.findall(r"Midpoint iteration (\d+),",run)
    work=np.array(re.findall(r"Growing RSF work: evaluations=(\d+) refreshes=(\d+) fallbacks=(\d+)",run),int)
    if not work.size:
        raise ValueError("Missing local solver counts")
    wall,code = np.loadtxt(case/"timing.txt")
    if code or "Termination requested by criterion: end time" not in run:
        raise ValueError(f"Incomplete run {case}")
    return dict(steps=len(stats)-1,dt_us=dict(collections.Counter(np.round(stats[1:,2]*1e6,6))),
                newton=sum(int(n)>0 for n in it),fgmres=sum(map(int,re.findall(r"Growing FGMRES iterations (\d+)",run))),
                retries=run.count("Repeating the current time step"),
                evaluations=int(work[:,0].sum()),refreshes=int(work[:,1].sum()),fallbacks=int(work[:,2].sum()),
                wall_s=wall,wall_s_per_ms=wall/(stats[-1,1]*1e3))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work",type=Path)
    parser.add_argument("--archive",type=Path,default=REF)
    parser.add_argument("--dest",type=Path,default=HERE)
    args=parser.parse_args()
    args.dest.mkdir(parents=True,exist_ok=True)
    rt,rs,ra=read_frames(args.archive,True)
    assert len(rt)==3335 and abs(rt[-1]-.025)<2e-14
    rm=(rt[:-1]+rt[1:])/2
    ref_stress=sample_stress(args.archive,rt,np.tile(738,len(rt)))
    base_case=Case(args.archive)
    _,_,cells=compact(args.archive,len(rt)-1,2)
    base_phase=phase_summary(base_case,cells,16)
    near=35
    table={}
    samples=[]
    pairwise={}
    shared={}
    f,ax=plt.subplots(2,1,figsize=(7.5,6),sharex=True,layout="constrained")
    ax[0].plot(rm*1000,(rs[1:,near,4]*1e6-1)*1000,label="7.5 µs reference",color="black")
    for name in CASES:
        case=args.work/name
        folder=case/"output"
        t,s,age=read_frames(folder)
        assert abs(t[-1]-.025)<2e-13
        np.testing.assert_allclose(t[:5],rt[:5],rtol=0,atol=1e-14)
        midpoint=(t[1:]+t[:-1])/2
        truth=interpolate(midpoint,rm,rs[1:,:,4])
        diff=(s[1:,:,4]-truth)*1e6
        signal=(truth[:,near]*1e6-1)
        # Below 1e-4 µm/s of signal the 1% test becomes a 1e-6 µm/s absolute pilot budget.
        budget=np.maximum(.01*abs(signal),1e-6)
        fronts=phase_history(folder,t)
        mean_tau=sample_stress(folder,t,np.tile(738,len(t)))
        common,ref_common=common_clocks(t,rt)
        tau_common,tau_ref=common_clocks(mean_tau[:,0],ref_stress[:,0])
        j=np.argmin(abs(mean_tau[:,0]-.02475)); k=np.argmin(abs(ref_stress[:,0]-.02475))
        np.testing.assert_allclose([mean_tau[j,0],ref_stress[k,0]],.02475,rtol=0,atol=1e-12)
        np.testing.assert_allclose(s[:5,:,4],rs[:5,:,4],rtol=0,atol=1e-14)
        r=costs(case)
        r.update(last_mid_ms=midpoint[-1]*1e3,tip_um_s=s[-1,near,4]*1e6,
                 tip_reference_um_s=truth[-1,near]*1e6,tip_final_err_um_s=diff[-1,near],
                 tip_max_abs_err_um_s=float(max(abs(diff[:,near]))),tip_max_budget_ratio=float(max(abs(diff[:,near])/budget)),
                 tip_max_signal_percent=100*float(np.max(abs(diff[:,near])/np.maximum(abs(signal),1e-4))),
                 tip_final_signal_err_percent=100*diff[-1,near]/signal[-1],peak_um_s=float(s[-1,:,4].max()*1e6),
                 peak_reference_um_s=float(truth[-1].max()*1e6),peak_id=int(s[-1,:,4].argmax()),
                 max_rate_error_any_formed_um_s=float(abs(diff[:,:36]).max()),final_tip_slip_err_m=(s[-1,near,5]-rs[-1,near,5]),
                 final_slip_max_err_m=float(np.max(abs(s[-1,:,5]-rs[-1,:,5]))),final_age_max_err_s=float(np.max(abs(age[-1]-ra[-1]))),
                 final_front001_m=fronts[-1,0],final_front005_m=fronts[-1,1],front_disp_m=abs(fronts-fronts[0]).max(axis=0).tolist(),
                 phase_ahead_max=float(fronts[:,2].max()),delta_stress_ref_24p75_Pa=mean_tau[j,1]-ref_stress[k,1],
                 startup_max_rate_diff_m_s=float(abs(s[:5,:,4]-rs[:5,:,4]).max()))
        r.update(common_endpoint_ms=(1000*t[common]).tolist(),
                 common_max_slip_error_m=float(abs(s[common,:,5]-rs[ref_common,:,5]).max()),
                 common_max_age_error_s=float(abs(age[common]-ra[ref_common]).max()),
                 common_stress_endpoint_ms=(1000*mean_tau[tau_common,0]).tolist(),
                 common_max_mean_stress_error_Pa=float(abs(mean_tau[tau_common,1]-ref_stress[tau_ref,1]).max()))
        # Both reference contours are stationary with zero phase ahead of the
        # original tip over the dense time series (observed-25ms/measurements.json).
        reference_front=[base_phase["x001_m"],base_phase["x005_m"],base_phase["ahead_phi_abs_bound"]]
        np.testing.assert_allclose(fronts,np.broadcast_to(reference_front,fronts.shape),rtol=0,atol=1e-12)
        if r["tip_max_budget_ratio"] > 1:
            raise ValueError(f"{name}: tip error exceeds the physical pilot budget {r['tip_max_budget_ratio']}")
        for i, dt in enumerate(np.diff(t)):
            samples.append(dict(case=name,step=i+1,endpoint_s=t[i+1],midpoint_s=midpoint[i],dt_s=dt,
                                near_um_s=s[i+1,near,4]*1e6,reference_near_um_s=truth[i,near]*1e6,
                                peak_um_s=s[i+1,:,4].max()*1e6,peak_id=int(s[i+1,:,4].argmax()),
                                slip_near_m=s[i+1,near,5],age_near_s=s[i+1,near,6],
                                front001_m=fronts[i+1,0],front005_m=fronts[i+1,1]))
        table[name]=r
        shared[name]=t,s,fronts,mean_tau
        color="#227485" if "625" in name else "#ba572e"
        marker="o" if "newton" in name else "x"
        method="Newton" if "newton" in name else "Lagged state"
        ceiling=0.625 if "625" in name else 1.25
        ax[0].plot(midpoint*1000,(s[1:,near,4]*1e6-1)*1000,marker,mfc="none",ms=3,color=color,
                   label=f"{method}, {ceiling} ms")
        ax[1].plot(midpoint*1000,diff[:,near]*1000,marker,mfc="none",ms=3,color=color)
    for cap in ("625","1250"):
        t,s,f1,m1=shared["newton-"+cap]
        q,v,f2,m2=shared["lagged-"+cap]
        np.testing.assert_allclose(t,q,atol=1e-14,rtol=0)
        np.testing.assert_array_equal(s[:,:,3],v[:,:,3])
        val=np.max(abs(s-v),axis=(0,1))
        pairwise[cap]=dict(rate_m_s=val[4],slip_m=val[5],age_s=val[6],beta_rad=val[7],
                           phase_front_m=abs(f1-f2).max(),mean_stress_Pa=abs(m1[:,1]-m2[:,1]).max())
        # Constitutive iteration is intended to alter effort only. Same-clock
        # agreement is a separate check from the interpolated temporal pilot.
        np.testing.assert_allclose(s[:,:,4],v[:,:,4],atol=1e-16,rtol=1e-10)
        np.testing.assert_allclose(s[:,:,5],v[:,:,5],atol=1e-18,rtol=1e-10)
        np.testing.assert_allclose(s[:,:,6],v[:,:,6],atol=3e-13,rtol=0)
        np.testing.assert_allclose(s[:,:,7],v[:,:,7],atol=1e-10,rtol=0)
        np.testing.assert_allclose(f1,f2,atol=1e-12,rtol=0)
        np.testing.assert_allclose(m1,m2,atol=0.1,rtol=0)
    with (args.dest/"accepted_steps.csv").open("w") as stream:
        out=csv.DictWriter(stream,fieldnames=samples[0],lineterminator="\n")
        out.writeheader()
        out.writerows(samples)
    with (args.dest/"final_strips.csv").open("w") as stream:
        out=csv.writer(stream,lineterminator="\n")
        out.writerow(("case","endpoint_s","midpoint_s","strip","x_m","formed","rate_m_s","slip_m","age_s","angle_rad"))
        for name, (t,s,*_) in shared.items():
            out.writerows((name,t[-1],(t[-1]+t[-2])/2,int(row[1]),row[2],int(row[3]),*row[4:]) for row in s[-1])
        out.writerows(("7.5us archive",rt[-1],rm[-1],int(row[1]),row[2],int(row[3]),row[4],row[5],ra[-1,k],"")
                      for k,row in enumerate(rs[-1]))
    with (args.dest/"qualification.json").open("w") as fjson:
        json.dump({"cases":table,"paired":pairwise},fjson,indent=2)
    ax[0].set_ylabel("Near-tip speed above 1 µm/s (nm/s)")
    ax[0].legend(fontsize=8,ncol=2)
    ax[1].axhline(0,color="0.6",lw=.8)
    ax[1].set_ylabel("Speed minus fine reference (nm/s)")
    ax[1].set_xlabel("Physical midpoint (ms)")
    f.savefig(args.dest/"granite-qualification.png",dpi=180)
    print(json.dumps({"cases":table,"paired":pairwise},indent=2))


if __name__=="__main__":
    main()
