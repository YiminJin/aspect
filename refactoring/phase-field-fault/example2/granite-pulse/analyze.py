"""Measure the granite pulse and the phase equation at its first forward strip."""
import argparse
import csv
import hashlib
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np

root=Path(__file__).resolve().parents[4]
sys.path.insert(0,str(root/"benchmarks/granite_fault_growth/amr"))
from granite_history import Case, compact, phase_summary

def write(path,rows):
    with path.open("w") as stream:
        writer=csv.DictWriter(stream,list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

def read_tracks(out, first_phase):
    phases={}
    rows=[]
    case=Case(out)
    _,_,seed_cells=compact(first_phase,0,2)
    seed=phase_summary(case,seed_cells,16)
    # A seed-connected witness starting at the original anchor remains a
    # witness in the full domain. Cells wholly behind this cut cannot exceed
    # the witness x. Reuse that certificate while every tip-side coefficient
    # and physical cell is unchanged; otherwise check the entire field.
    cut=case.seed[0]-2*case.ell
    def tip_side(cells):
        return sorted((tuple(lo),tuple(width),patch.tobytes())
                      for lo,width,patch in cells if lo[0]+width[0]>cut)
    _,_,parent_cells=compact(first_phase,207,2)
    parent=phase_summary(case,parent_cells,16)
    seed_tip=tip_side(parent_cells)
    parent_patches={(tuple(lo),tuple(width)):patch for lo,width,patch in parent_cells}
    witness=phase_summary(case,[c for c in parent_cells if c[0][0]+c[1][0]>cut],16)
    for level in ("001","005"):
        x=witness["x"+level+"_m"]
        assert x>cut and abs(x-parent["global_upper"+level+"_m"])<1e-12
    for f in sorted(out.glob("granite-strips-*.csv"),key=lambda f:int(f.stem.split("-")[-1])):
        step=int(f.stem.split("-")[-1])
        a=np.loadtxt(f,skiprows=1,delimiter=",")
        t=a[0,0]
        assert a.shape==(48,8) and np.all(np.isfinite(a))
        np.testing.assert_array_equal(a[:,1],range(48))
        np.testing.assert_array_equal(a[:,0],t)
        p=first_phase if step==207 else out
        key=tuple(hashlib.sha256((p/f"granite-phase-{step:04}-r{k}.csv").read_bytes()).digest() for k in (0,1))
        if key not in phases:
            _,_,cells=compact(p,step,2)
            summary=parent if tip_side(cells)==seed_tip else phase_summary(case,cells,16)
            current={(tuple(lo),tuple(width)):patch for lo,width,patch in cells}
            # Both compact shards omit exactly-zero cells. The mesh is fixed.
            changed=[]
            volume=maximum=0.
            for cell in current.keys()|parent_patches.keys():
                lo,width=cell
                delta=current.get(cell,0.)-parent_patches.get(cell,0.)
                err=np.max(np.abs(delta))
                maximum=max(maximum,err)
                volume+=np.prod(width)*np.mean(delta)
                if err>1e-12:
                    changed.append((lo[0],lo[0]+width[0]))
            phases[key]=dict(summary,changed_cells=len(changed),max_delta_b=maximum,
                             damage_integral_m2=volume,
                             change_xmin_m=min((x for x,_ in changed),default=np.nan),
                             change_xmax_m=max((x for _,x in changed),default=np.nan))

        phase=phases[key]
        mid=np.nan
        slip_fraction=log_age=0.
        if rows:
            assert step==rows[-1]["step"]+1 and t>last[0,0]
            dt=t-last[0,0]; mid=t-.5*dt
            slip_fraction=max(abs(a[:,4])*dt/case.dc)
            log_age=max(abs(np.log(a[:,6]/last[:,6])))
            assert slip_fraction<=.100000001 and log_age<=.100000001
            np.testing.assert_allclose(a[:,5]-last[:,5],a[:,4]*dt,rtol=0,atol=5e-16)
        peak=int(np.argmax(abs(a[:,4])))
        rows.append(dict(step=step,end_s=t,mid_s=mid,V19_m_s=a[19,4],V35_m_s=a[35,4],
                         slip19_m=a[19,5],slip35_m=a[35,5],age19_s=a[19,6],age35_s=a[35,6],
                         fastest_id=peak,fastest_m_s=a[peak,4],formed=int(sum(a[:,3])),
                         V36_m_s=a[36,4],formed36=int(a[36,3]),formed_ahead=int(sum(a[36:,3])),
                         x001_m=phase["x001_m"],x005_m=phase["x005_m"],ahead_phi_bound=phase["ahead_phi_abs_bound"],
                         dx001_m=phase["x001_m"]-seed["x001_m"],dx005_m=phase["x005_m"]-seed["x005_m"],
                         max_slip_fraction=slip_fraction,max_abs_log_age=log_age,
                         **{k:phase[k] for k in ("changed_cells","max_delta_b","damage_integral_m2",
                                                 "change_xmin_m","change_xmax_m")}))
        last=a
    # The previous midpoint is determined by its published interval too.
    prev=np.loadtxt(first_phase/"granite-strips-0206.csv",skiprows=1,delimiter=",")
    rows[0]["mid_s"]=(rows[0]["end_s"]+prev[0,0])*.5
    return rows

def records(paths):
    return [r for p in paths for r in csv.DictReader(p.open())]

def check_equation(samples,tracks):
    by_step={r["step"]:r for r in tracks}
    terms=[]; all_points=[]; all_rows=[]
    for d in sorted(samples.glob("*/output")):
        for path in sorted(d.glob("tip-rows-*-r0.csv")):
            step=int(path.name.split("-")[2])
            if step in {r["step"] for r in terms}: continue
            rec=by_step[step]
            pts=records(sorted(d.glob(f"tip-points-{step}-r*.csv")))
            rows=records(sorted(d.glob(f"tip-rows-{step}-r*.csv")))
            if len(rows)!=18 or len({r["cell"] for r in rows})!=2:
                raise ValueError("Expected nine local Bernstein tests on each side of the centerline")
            for r in pts:
                x,y=float(r['x']),float(r['y'])
                assert 1.125<x<1.15625 and abs(y-.375)<.03125
                p=np.clip(float(r["phi"]),0,1); m=float(r["m"]); G=float(r["G_Pa"])
                force=float(r["force_Pa"])
                if p==0:
                    np.testing.assert_allclose(force,float(r['mid_shear_Pa'])-float(r['friction_Pa']),rtol=1e-13,atol=1e-6)
                Y=m*(1+3*p)*(1-p)*force**2/(2*G*((1-p)**2+m*p*(1+p))**2)
                np.testing.assert_allclose(float(r["Y_Pa"]),Y,rtol=3e-14,atol=1e-9)
                all_points.append(dict(step=step,**r))
            row_max_defect=0.
            test_load_error=0.
            transpose_defect=0.
            for cell in {r["cell"] for r in rows}:
                native=[r for r in pts if r["cell"]==cell]
                tests=[r for r in rows if r["cell"]==cell]
                assert len({r["q"] for r in native})==len(native)
                # Constants belong to DGQ2. Summing all nine tests independently
                # recovers the area integral of the point load and the AT1 cost.
                np.testing.assert_allclose(sum(float(r["weight"])*float(r["Y_Pa"]) for r in native),
                                           sum(float(r["drive_J_m"]) for r in tests),rtol=2e-14,atol=1e-12)
                # This fixed Cartesian grid numbers the cell's nine DG tests
                # in tensor-product order, x fastest. Rebuild each test at the
                # actual physical integration points; transposition is observable.
                tests.sort(key=lambda r:int(r["row"]))
                y0=.34375 if float(native[0]["y"])<.375 else .375
                B=lambda u: np.array([(1-u)**2,2*u*(1-u),u*u])
                expected=np.zeros((3,3))
                for r in native:
                    bx=B((float(r["x"])-1.125)/.03125)
                    by=B((float(r["y"])-y0)/.03125)
                    expected+=float(r["weight"])*float(r["Y_Pa"])*np.outer(by,bx)
                observed=np.array([float(r["drive_J_m"]) for r in tests]).reshape(3,3)
                test_load_error=max(test_load_error,np.max(abs(expected-observed)))
                transpose_defect=max(transpose_defect,np.max(abs(expected.T-observed)))
                for r in tests:
                    np.testing.assert_allclose(float(r["AT1_J_m"]),60000*.03125**2/9,atol=3e-14,rtol=0)
                    err=abs(float(r["AT1_J_m"])+float(r["gradient_faces_J_m"])-float(r["drive_J_m"])-float(r["residual_J_m"]))
                    row_max_defect=max(row_max_defect,err)
                    all_rows.append(dict(step=step,**r))
            assert row_max_defect<2e-13 and test_load_error<2e-13 and transpose_defect>1e-5
            best=min(rows,key=lambda r:float(r["residual_J_m"]))
            terms.append(dict(step=step,mid_s=rec["mid_s"],V19_m_s=rec["V19_m_s"],V35_m_s=rec["V35_m_s"],
                              eligible=int(pts[0]["eligible"]),formed36=int(pts[0]["formed"]),
                              min_shear_Pa=min(float(r["mid_shear_Pa"]) for r in pts),
                              max_shear_Pa=max(float(r["mid_shear_Pa"]) for r in pts),
                              friction_Pa=float(pts[0]["friction_Pa"]),
                              max_point_Y_Pa=max(float(r["Y_Pa"]) for r in pts),Kf_Pa=float(pts[0]["Kf_Pa"]),
                              cell=best["cell"],row=best["row"],AT1_J_m=best["AT1_J_m"],
                              gradient_faces_J_m=best["gradient_faces_J_m"],drive_J_m=best["drive_J_m"],
                              min_residual_J_m=best["residual_J_m"],row_sum_error_J_m=row_max_defect,independent_load_error_J_m=test_load_error,
                              transposed_load_error_J_m=transpose_defect))
    return sorted(terms,key=lambda r:r["step"]),all_rows,all_points

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("output","parent_phase","samples","dest"): p.add_argument(k,type=Path)
    a=p.parse_args()
    a.dest.mkdir(parents=True,exist_ok=True)
    tracks=read_tracks(a.output,a.parent_phase)
    terms,rows,pts=check_equation(a.samples,tracks)
    for file,data in (("trajectory",tracks),("tip-balance",terms),("tip-rows",rows),("tip-points",pts)):
        write(a.dest/(file+".csv"),data)
    fig,axes=plt.subplots(4,1,sharex=True,figsize=(8,9),layout="constrained")
    col=lambda k: np.array([r[k] for r in tracks])
    t=col("mid_s")*1000
    axes[0].plot(t,col("V19_m_s")*1000,label="Interior strip 19")
    ax=axes[0].twinx()
    ax.plot(t,col("V35_m_s")*1e6,color="tab:orange",label="Seed-tip strip 35")
    axes[0].set_ylabel("Interior rate (mm/s)",color="tab:blue")
    ax.set_ylabel("Near-tip rate (µm/s)",color="tab:orange")
    for k,label,ls in (("x001_m","φ = 0.01","-"),("x005_m","φ = 0.05","--")):
        axes[1].plot(col("end_s")*1000,col("d"+k)*1000,ls,label=label)
    axes[1].set_ylabel("Front advance (mm)");axes[1].legend()
    axes[2].plot([r["mid_s"]*1000 for r in terms],
                 [float(r["drive_J_m"])/float(r["AT1_J_m"]) for r in terms],"o-",label="Mechanical drive / local AT1 cost")
    axes[2].plot([r["mid_s"]*1000 for r in terms],
                 [1+float(r["gradient_faces_J_m"])/float(r["AT1_J_m"]) for r in terms],"--",label="Total fracture cost / local AT1 cost")
    axes[2].set_ylabel("First intact strip");axes[2].legend()
    rates=np.stack([np.loadtxt(a.output/f"granite-strips-{r['step']:04}.csv",delimiter=",",skiprows=1)[:,4]
                    for r in tracks])
    ends=col("end_s")
    edges=np.r_[2*tracks[0]["mid_s"]-ends[0],ends]*1000
    axes[3].set_facecolor(".92")
    im=axes[3].pcolormesh(edges,np.arange(49)*.03125,np.ma.masked_equal(abs(rates.T),0),
                          norm=LogNorm(vmin=1e-6,vmax=max(1.,abs(rates).max())),cmap="viridis",rasterized=True)
    axes[3].axhline(1.125,color="k",ls="--",lw=1,label="Initial seed end")
    axes[3].set_ylabel("Strip position (m)")
    axes[3].set_xlabel("Physical time (ms)")
    axes[3].legend(loc="upper left")
    fig.colorbar(im,ax=axes[3],label="|V| (m/s)")
    fig.savefig(a.dest/"pulse.png",dpi=180)
    print("Recorded steps",tracks[0]["step"],tracks[-1]["step"],"last",tracks[-1],"interior maximum",max(tracks,key=lambda r:r["V19_m_s"]))
    print("Returned stage balances",terms)

if __name__=="__main__": main()
