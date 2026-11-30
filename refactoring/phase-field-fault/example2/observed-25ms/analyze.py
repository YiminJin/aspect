"""Recompute the 25 ms granite survey from accepted ASPECT output (no solver run)."""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from xml.etree import ElementTree

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from vtkmodules.util.numpy_support import vtk_to_numpy
from vtkmodules.vtkIOXML import vtkXMLUnstructuredGridReader

root = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(root / "benchmarks/granite_fault_growth/amr"))
from granite_history import Case, compact, phase_summary


def sample_stress(folder, times, cell_count):
    """Area mean of the biquadratic DG shear field on the VTU's 3x3 grids."""
    samples = []
    for frame in ElementTree.parse(folder / "solution.pvd").findall(".//DataSet"):
        pvtu = folder / frame.get("file")
        pieces = ElementTree.parse(pvtu).findall(".//Piece")
        area = integral = 0.
        cycle = None
        for piece in pieces:
            reader = vtkXMLUnstructuredGridReader()
            reader.SetFileName(str(pvtu.parent / piece.get("Source")))
            reader.Update()
            grid = reader.GetOutput()
            fields = ElementTree.parse(pvtu.parent / piece.get("Source")).find(".//FieldData")
            saved_step = fields.find("DataArray[@Name='CYCLE']")
            if saved_step is None and float(fields.find("DataArray[@Name='TIME']").text) != 0:
                raise ValueError("Missing physical visualization step")
            step = 0 if saved_step is None else int(saved_step.text)
            assert cycle in (None, step)
            cycle = step
            coords = vtk_to_numpy(grid.GetPoints().GetData()).reshape(-1,3,3,3)
            xy = vtk_to_numpy(grid.GetPointData().GetArray("stress_xy")).astype(float).reshape(-1,3,3)
            lo = coords[:,0,0,:2]
            hi = coords[:,2,2,:2]
            sizes = hi - lo
            assert (sizes > 0).all()
            for i in range(3):
                for j in range(3):
                    np.testing.assert_allclose(coords[:,j,i,:2], lo + sizes*[i/2,j/2], rtol=0, atol=1.e-7)
            areas = sizes.prod(axis=1)
            w = np.array([1.,4.,1.])/6
            integral += areas @ np.einsum("i,kij,j->k",w,xy,w)
            area += areas.sum()
        np.testing.assert_allclose(area, 1.5*.75, rtol=0, atol=1.e-8)
        assert cell_count[cycle] == 738 and abs(times[cycle]-float(frame.get("timestep"))) < 1.e-7
        samples.append([times[cycle],integral/area])
    return np.array(samples)


def analyze(folder, dest):
    dest.mkdir(exist_ok=True,parents=True)
    case = Case(folder)
    assert np.allclose(case.seed,[1.125,.375]) and case.dc == 1.e-6
    stats = np.loadtxt(folder / "statistics",usecols=(0,1,2,3))
    steps = len(stats)
    assert np.array_equal(stats[:,0], np.arange(steps))
    assert np.all(stats[:,3]==738)
    assert len(list(folder.glob("granite-strips-*.csv"))) == steps
    assert len(list(folder.glob("granite-phase-*-r*.csv"))) == 2*steps
    rates, slips, flags = [], [], []
    times, fronts, phase_frames = [], [], []
    cache = {}
    for step in range(steps):
        tag = f"{step:04}"
        records = np.genfromtxt(folder/f"granite-strips-{tag}.csv",delimiter=",",names=True)
        records.sort(order="section")
        np.testing.assert_array_equal(records["section"], np.arange(48))
        if step == 0:
            x = records["xi"].copy()
        assert np.array_equal(records["xi"],x)
        assert np.isfinite(records.view(float)).all()
        assert np.all(records["time_s"]==records["time_s"][0])
        times.append(records["time_s"][0])
        rates.append(records["V"])
        slips.append(records["slip"])
        flags.append(records["formed"])
        signature = tuple(hashlib.sha256((folder/f"granite-phase-{tag}-r{r}.csv").read_bytes()).digest() for r in (0,1))
        if signature not in cache:
            _, _, cells = compact(folder, step, 2)
            cache[signature] = phase_summary(case,cells,16)
            phase_frames.append(step)
        fronts.append(cache[signature])
    t = np.array(times)
    rates, slips, flags = map(np.asarray,(rates,slips,flags))
    np.testing.assert_allclose(t,stats[:,1],rtol=0,atol=6e-15)
    dt = np.diff(t)
    assert t[0]==0 and np.all(dt>0) and abs(t[-1]-.025)<1.e-15
    np.testing.assert_allclose(dt,stats[1:,2],rtol=0,atol=1e-15)
    assert not np.any(rates[0]) and not np.any(slips[0])
    assert np.all((flags == 0)|(flags == 1))
    near = np.flatnonzero(x<case.seed[0])[-1]
    active = x<case.seed[0]
    assert np.all(flags[1:]==active) and not np.any(flags[0])
    assert not np.any(rates[:,~active]) and not np.any(slips[:,~active])
    assert np.all(rates[1:,active] > 0)
    slip_error = np.max(np.abs(np.diff(slips,axis=0)-rates[1:]*dt[:,None]))
    assert slip_error < 1.e-19
    mid = (t[1:]+t[:-1])/2
    peak_id = np.argmax(abs(rates[1:]),axis=1)
    peak = rates[1:][np.arange(len(mid)),peak_id]*1.e6
    tip = rates[1:,near]*1.e6
    fronts_x = np.array([[f["x001_m"],f["x005_m"]] for f in fronts])
    upper = np.array([[f["global_upper001_m"],f["global_upper005_m"]] for f in fronts])
    front_change = fronts_x-fronts_x[0]
    stress = sample_stress(folder,t,stats[:,3])
    stress_increment = stress[:,1]-stress[0,1]
    par = json.loads((folder/"parameters.json").read_text())
    mat=par["Material model"]["Phase field fault"]
    G=float(mat["Shear modulus"]["value"])
    a=float(mat["Direct effect"]["value"])
    # Values read from the packaged drive and adiabatic-pressure functions, SI.
    drive=par["Boundary velocity model"]["Function"]["Function constants"]["value"]
    const=dict(s.strip().split("=") for s in drive.replace(" ","").split(","))
    pressure=float(par["Adiabatic conditions model"]["Function"]["Function expression"]["value"].split(";")[1])
    loading=G*float(const["Udrive"])/float(const["H"])
    expected=np.exp(loading*mid/(a*pressure))
    summary=[]
    for target in [.001,.002,.005,.010,.015,.020,.025]:
        j = int(np.argmin(abs(t-target)))
        summary.append([t[j]*1.e3,peak[j-1],tip[j-1],max(slips[j])/case.dc,slips[j,near]/case.dc])
    slopes = {}
    for lo,hi in [(0,1),(1,2),(0,5),(5,10),(10,15),(15,20),(20,25)]:
        valid=(mid*1.e3>=lo)&(mid*1.e3<hi)
        slopes[f"{lo}-{hi}"]=[np.polyfit(mid[valid],v[valid],1,w=np.sqrt(dt[valid]))[0] for v in (peak,tip)]
    log=(folder/"log.txt").read_text()
    last=(folder/"restart/last_good_checkpoint.txt").read_text().strip().zfill(2)
    results=dict(steps=steps-1,seconds=t[-1],dt_us=np.unique(stats[1:,2]*1e6).tolist(),
                 cutbacks=log.count("Repeating the current time step"),normal_end="Termination requested by criterion: end time" in log,
                 peak_ids=np.unique(peak_id).tolist(),peak_x_m=np.unique(x[peak_id]).tolist(),peak_strictly_increasing=bool((np.diff(peak)>0).all()),
                 near_strictly_increasing=bool((np.diff(tip)>0).all()),near_id=int(near),near_x_m=x[near],
                 near_max_um_s=tip.max(),near_max_mid_ms=mid[tip.argmax()]*1000,
                 peak_in_last_step_um_s=peak[-1],peak_max_um_s=peak.max(),last_mid_ms=mid[-1]*1000,
                 section_flags_first_physical=int(flags[1].sum()),slip_increment_max_error_m=slip_error,
                 fronts_initial_m=fronts_x[0].tolist(),fronts_final_m=fronts_x[-1].tolist(),
                 max_abs_front_displacements_m=abs(front_change).max(axis=0).tolist(),
                 max_envelope_gap_m=float(np.max(abs(upper-fronts_x))),max_abs_phase_ahead=max(f["ahead_phi_abs_bound"] for f in fronts),
                 distinct_phase_start_steps=phase_frames,table=summary,rate_slopes_um_s2_peak_near=slopes,
                 fixed_age_loading_trend_final_um_s=expected[-1],elastic_loading_Pa_s=loading,
                 last_vtu_s=stress[-1,0],last_mean_shear_Pa=stress[-1,1],initial_plot_mean_shear_Pa=stress[0,1],
                 mean_shear_increment_Pa=stress_increment[-1],elastic_increment_Pa=loading*stress[-1,0],
                 residual_max=max(map(float,re.findall(r"maximum true relative residual ([0-9.e+-]+)",log))),
                 checkpoint=last,wall_seconds=float(re.findall(r"Total wallclock time elapsed since start\s+\|\s*([0-9.e+-]+)s",log)[-1]))
    (dest/"measurements.json").write_text(json.dumps(results,indent=2)+"\n")
    fig,axes=plt.subplots(2,2,figsize=(10,6.8),layout="constrained")
    ax,b,c,d=axes.flat
    ax.plot(mid*1000,peak,label="Fastest strip (19)",color="#175577")
    ax.plot(mid*1000,expected,"--",label="Elastic loading, fixed age",color="#7f858a")
    ax.plot(mid*1000,tip,label="Near tip (35)",color="#b65330")
    ax.set(xlabel="Interval midpoint (ms)",ylabel="Slip rate (µm/s)")
    ax.legend(frameon=False)
    for ms,col in [(1,"#adb6ba"),(10,"#54a7a5"),(25,"#175577")]:
        j=np.argmin(abs(t-ms/1000))
        b.plot(x,rates[j]*1e6,".-",lw=1,ms=3,label=f"{t[j]*1000:.2f} ms",color=col)
    b.axvline(case.seed[0],ls=":",color="k",label="Seed end"); b.set(xlabel="Strip centre x (m)",ylabel="Signed slip rate (µm/s)")
    b.legend(frameon=False,ncol=2)
    c.plot(mid*1000,(tip-1)*1000,color="#b65330",label="Near tip (35)")
    early=mid<.001
    m,intercept=np.polyfit(mid[early],tip[early],1,w=np.sqrt(dt[early]))
    c.plot(mid*1000,(m*mid+intercept-1)*1000,"--",color="#7f858a",label="First-ms trend")
    c.set(xlabel="Interval midpoint (ms)",ylabel="Near-tip excess over 1 µm/s (nm/s)"); c.legend(frameon=False)
    for j,style,color in [(0,"-","#175577"),(1,"--","#b65330")]:
        d.plot(t*1000,1000*front_change[:,j],style,lw=2,color=color,label=f"φ = {[.01,.05][j]}")
    d.set(xlabel="Accepted endpoint (ms)",ylabel="Forward contour displacement (mm)")
    if np.max(abs(front_change))<1.e-10: d.set_ylim(-.01,.01)
    d.legend(frameon=False)
    for panel in axes.flat:
        panel.spines[['top','right']].set_visible(False)
        panel.grid(axis='y',alpha=.2)
    fig.savefig(dest/"granite-25ms.png",dpi=180)
    plt.close(fig)
    return results


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--destination",type=Path,default=Path(__file__).resolve().parent)
    args=parser.parse_args()
    print(json.dumps(analyze(args.output,args.destination),indent=2))
