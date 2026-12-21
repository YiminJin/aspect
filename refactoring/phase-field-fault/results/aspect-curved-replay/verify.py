"""Offline archive checks. Retain the two distinct negative verdicts."""
import argparse
import runpy
import tempfile
from pathlib import Path

import numpy as np

from states import runs, block, large
from reduce import table, signals, extrema, events, timing, peaks, save, sides, spans

here = Path(__file__).resolve().parent
limits = runpy.run_path(str(here.parent/"aspect-curved-entry/entry_limits.py"))["limits"]
control = here.parent/"aspect-curved-loading/data"
wide = np.longdouble


def require_original(rows):
    for row in rows:
        for key, bound in limits.items():
            if row.get(key):
                assert 0 <= wide(row[key]) < bound, (key, row)


def physical(path):
    require_original(table(path/"prior.csv.gz"))
    inputs = table(path/"imports.csv.gz")
    require_original(inputs)
    assert len(inputs) == 12
    assert all(int(r["exact"]) and int(r["count"])==64 and wide(r["native_ratio"])<1 for r in inputs)
    geometry, = table(path/"geometry.csv")
    assert [int(geometry[k]) for k in ("sections", "samples", "dofs")] == [2372, 350904, 15855]
    assert max(float(geometry[k]) for k in ("foot","height","line","metric","ds","basis","partition"))<1.e-12
    previous = table(control/"stages.csv.gz")
    provenance = table(path/"provenance.csv")
    assert len(provenance)==10
    index = {(r["run"], r["knot"], r["index"], r["stage"]):r for r in previous}
    for r in provenance:
        found = index[tuple(r[k] for k in ("run","knot","index","stage"))]
        assert float(r["time"]) == float(found["time"])
        assert abs(wide(r["max_rate"])-wide(found["max_rate"])) < 1.e-14
    native = table(path/"audit.csv.gz")
    python = table(path/"reference.csv.gz")
    assert len(native)==len(python)==1120
    require_original(native+python)
    for row in native:
        assert wide(row["native_ratio"])<1 and wide(row["final_phase"])<.96
        assert wide(row["final_bulk"])<2.e-18 and wide(row["storage"])<limits["energy"]
    for row in native+python:
        assert wide(row["minimum"])>=0 and wide(row["slope"])>0 and wide(row["excursion"])<=.43
        assert wide(row["min_C"])>0 and min(wide(row[k]) for k in ("friction","radiation"))>=0
        assert wide(row["wall_probe"])<1.e-9
        if int(row["stage"]):
            assert wide(row["bdf_age"])<1.e-13 and wide(row["bdf_U"])<1.e-15
    print("Physical stages per solver", len(native), "maximum KKT ratio",
          max(float(r["ratio"]) for r in native+python))
    return native, python


def controls(path):
    folder = path/"control"
    for name, count in (("retry",7), ("birth32_retry",3), ("confirmation",7)):
        rows = table(folder/(name+".csv"))
        assert len(rows)==count and all(float(r["maximum"])==0 and int(r["count"])>0 for r in rows)
    assert all(int(r["ledger_equal"]) for r in table(folder/"confirmation.csv"))
    tangent = np.loadtxt(folder/"tangent.txt")
    assert tangent.shape == (6,8) and np.max(tangent[:,2::2]) < 1.e-8
    slope = np.loadtxt(folder/"slope.txt")
    assert slope.shape == (8,5)
    for rows in np.split(slope,2):
        error = abs(rows[:,4]/rows[:,2]-1)
        assert error[-1] < 1.e-8 and np.max(error[1:]/error[:-1]) < .03
        assert min(abs(rows[:,3]/rows[:,2]-1)) > 1.e-3
    seed = table(path/"seed.csv")
    for suffix in ("", "_g", "_e"):
        different = [r for r in seed if (wide(r["native"+suffix])<0)!=(wide(r["python"+suffix])<0)]
        assert len(different)==18 and int(different[0]["row"])==2742
    assert max(abs(wide(row[solver])-wide(row["exact"]))
               for row in seed for solver in ("native","python")) < 2.4e-13
    costs = table(path/"cost.csv")
    trials = table(path/"native_trials.csv.gz")
    for r in costs:
        if r["solver"]=="native":
            assert sum(t["run"]==r["run"] for t in trials) == int(r["attempts"])
            assert float(r["true_residual"])<8.e-13
    ledger = table(path/"ledger.csv.gz")
    for case in runs:
        steps = [r for r in ledger if r["run"]==case]
        a, = [r for r in costs if r["run"]==case and r["solver"]=="native"]
        assert len(steps)==int(a["accepted"]) and int(steps[-1]["pairs"])==int(a["attempts"])
        assert int(steps[-1]["solves"])==int(a["factors"])
    print("ASPECT trial pairs",len(trials),"direct factorizations",
          sum(int(r["factors"]) for r in costs if r["solver"]=="native"))


def activation(path):
    brackets = table(path/"formation.csv.gz")
    previous = table(control/"stage.csv.gz")
    for name in large:
        rows = [r for r in brackets if r["run"]==name]
        assert len(rows)==4 and all(r["ties"]=="3689 4086" and int(r["count"])==196 for r in rows)
        assert 0<wide(rows[1]["width"])<2.e-6 and abs(wide(rows[1]["origin_delta"]))<1.e-12
        for k in ("solved","direct"):
            assert 0<wide(rows[1]["spread"])<wide(rows[1][k])<2.e-9
            assert wide(rows[0][k])>=0 and wide(rows[-1][k])<0
        n = name[-2:]
        series = signals(path,name)
        clocks = series["time"][2:]
        times = [float(r["time"]) for r in previous if r["run"]==f"iAll_{n}a_c4"]
        assert np.array_equal(clocks[:,1], times)
        if name.startswith("active"):
            assert np.array_equal(*clocks.T)
        else:
            assert np.any(clocks[:,0]!=clocks[:,1])
        assert np.all(clocks[-1]==5.75e-6)
        for row in events(path,name):
            assert 0<row["overlap_lo"]<row["overlap_hi"]
            assert row["last_positive"]>0 and max(row["straddle_ratio"],row["all_held"])<.5
    for span in spans(path):
        assert not span["movement_diff"]
        if span["held"]:
            assert span["ratio"] < .5
    scores = table(path/"forecast.csv.gz")
    ranked = table(path/"declining.csv.gz")
    for run in ("iAll","iDeep"):
        native = {r["row"]:r for r in ranked if r["run"]==run and r["solver"]=="native"}
        python = {r["row"]:r for r in ranked if r["run"]==run and r["solver"]=="python"}
        assert native.keys() == python.keys()
        for row, entry in native.items():
            assert entry["assembly"]=="ASPECT" and python[row]["assembly"]=="independent"
            for term in ("fracture", "drive", "fracture_g", "drive_g"):
                assert abs(wide(entry[term])-wide(python[row][term])) < limits["phase"]
        for side in ("native","python"):
            entries = [r for r in ranked if r["run"]==run and r["solver"]==side]
            delays = np.array([wide(r["delay"]) for r in entries])
            assert np.all(np.diff(delays)>=0)
            assert len(set(r["row"] for r in entries))==len(entries)
            for r in entries:
                dt = float(r["start"])-float(r["previous"])
                assert 0<wide(r["R"])<wide(r["Rg"])
                ref = dt*wide(r["R"])/(wide(r["Rg"])-wide(r["R"]))
                assert np.isclose(ref, wide(r["delay"]), rtol=1.e-8, atol=0)
            assert len(entries)==1520
            for suffix in ("", "_g"):
                for r in entries:
                    net = wide(r["fracture"+suffix])-wide(r["drive"+suffix])
                    assert abs(net-wide(r["Rg" if suffix else "R"])) < 1.e-12
            for r in entries[:4]:
                release = wide(float(r["start"]))+wide(r["delay"])
                assert float(r["last_hold"]) < release <= float(r["first_move"])
            for horizon in ("pair","suffix"):
                checks = [r for r in scores if r["run"]==run and r["solver"]==side and r["horizon"]==horizon]
                assert len(checks) == (1 if horizon=="suffix" else 32)
                assert sum(int(r["hits"]) for r in checks)==4
                assert not any(int(r["missed"])+int(r["false"]) for r in checks)
            print(run,side,"declining",len(entries),"first four ps",delays[:4]*1.e12)


def fields(path, name, matches, physical_rows):
    s = signals(path,name)
    rows = [r for r in matches if r["run"]==name]
    index = {(int(r["step"]),int(r["stage"])):r for r in rows}
    clocks = s["time"]
    assert len(clocks)==len(physical_rows[0])+2==len(physical_rows[1])+2
    assert np.all(np.diff(clocks[1:],axis=0)>0)
    if not name.startswith("free"):
        assert np.array_equal(*clocks.T) and len(rows)==len(clocks)-2
    for side, audit in enumerate(physical_rows):
        assert np.array_equal(clocks[2:,side], [float(r["time"]) for r in audit])
    assert np.array_equal(s["keys"],np.arange(1056,1316))
    assert np.all(s["travel"]>=abs(s["slip"])-1.e-15)
    assert np.all(np.diff(s["travel"],axis=0)>=0) and np.all(s["V"]*s["f"]>=0)
    assert np.array_equal(s["theta"]>0, np.isfinite(s["birth"]))
    if not name.startswith("free"):
        assert np.array_equal(*s["birth"].transpose(1,0,2))
    with np.load(path/"layout.npz") as layout:
        allowed, mass = layout["allowed"], layout["mass"]
        nu = 2*len(layout["free"])
    ds = np.array([float(x["ds_m"]) for x in table(path/"sections.csv")])[s["keys"]]
    previous = None
    count = compared = 0
    for file in sorted((path/"fields").glob(name+"_*.npz")):
        z = block(file)
        for i,(step,k,valid) in enumerate(z["frames"]):
            assert count==2*step+k
            phase = np.zeros((2,7776),wide)
            phase[:,z["phase_ids"]] = z["phase"][i]
            assert not phase[:,~allowed].any() and np.all((phase>=0)&(phase<1))
            if previous is not None:
                assert (phase>=previous).all()
            if valid:
                row = index[step,k]
                assert clocks[count,0] == clocks[count,1] == float(row["time"])
                assert clocks[count-1,0] == clocks[count-1,1]
                motion = phase>previous
                assert np.array_equal(*motion) and int(row["move"])==0
                assert np.array_equal(*(phase>0)) and int(row["mask_difference"])==0
                assert np.max(abs(phase[1]-phase[0])) == wide(row["damage"])
                mixed = z["mixed"][i]
                assert np.max(abs(mixed[0,:nu]-mixed[1,:nu])) == wide(row["displacement"])
                assert np.max(abs(z["reaction"][i,0]-z["reaction"][i,1])) == wide(row["reaction"])
                a,b = z["reaction"][i]/mass
                for axis, label in enumerate(("native", "python")):
                    for tip in (3689, 4007, 4086, 3768):
                        assert wide(row[f"{label}_inc{tip}"]) == (phase-previous)[axis,tip]
                        assert wide(row[f"{label}_r{tip}"]) == (a,b)[axis][tip]
                held = allowed & ~motion[0]
                assert ((a<0)!=(b<0)).sum() == int(row["signs"])
                assert (((a<0)!=(b<0))&held).sum() == int(row["held_signs"])
                assert np.array_equal(*(s["theta"][count]>0))
                for field,key in (("V","speed"), ("f","force"), ("theta","theta"),
                                  ("slip","slip_m"), ("travel","travel_m")):
                    assert np.max(abs(np.diff(s[field][count],axis=0))) == wide(row[key])
                assert not (s["V"][count,0]*s["V"][count,1]<0).any()
                if name!="quiet":
                    for key, (x,y) in (("actual",(a,b)), ("rebuilt",z["rebuilt"][i])):
                        minimum = np.minimum(x,y)[held]
                        assert np.all(minimum>0)
                        assert np.max(abs(x-y)[held]/minimum) == wide(row[key]) < .5
                    for axis, margin in enumerate(z["rebuilt"][i]):
                        delta = np.zeros(len(a),wide)
                        delta[z["substitution_ids"]] = z["substitution"][i,axis]
                        key = ("native_sub","python_sub")[axis]
                        assert np.max(abs(delta[held])/margin[held]) == wide(row[key]) < .5
                else:
                    assert np.isinf(float(row["actual"])) and int(row["held_signs"])==18
                if int(row["count"])==260:
                    assert abs(ds[s["birth"][count,0]>0].sum()-.0418769071041652)<1.e-12
                compared += 1
            previous = phase
            count += 1
    assert compared==len(rows) and count==len(clocks)
    print(name,compared,"stages, max absolute m/s and Pa",
          max(float(r["speed"]) for r in rows), max(float(r["force"]) for r in rows))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=here/"data")
    for gate in ("startup","temporal","loaded"):
        parser.add_argument("--strict-"+gate, action="store_true")
    args = parser.parse_args()
    path = args.data
    controls(path)
    audits = physical(path)
    activation(path)
    matches = table(path/"matched.csv.gz")
    require_original(matches)
    assert len(matches)==1112 and sum(not r["run"].startswith("free") for r in matches)==632
    for name in runs:
        fields(path, name, matches, [[r for r in rows if r["run"]==name] for rows in audits])
    with tempfile.TemporaryDirectory() as directory:
        for label, records in (("events",[r for n in large for r in events(path,n)]),
                               ("peaks",list(peaks(path))), ("spans",list(spans(path))), ("extrema",list(extrema(path)))):
            file = Path(directory)/(label+".csv")
            save(file,records)
            assert file.read_bytes()==(path/file.name).read_bytes()
    comparisons = table(path/"timing.csv")
    for row in comparisons:
        solver = sides.index(row["solver"])
        recreated = list(timing(path,row["left"],row["right"]))[solver]
        assert all(row[k]==str(v) for k,v in recreated.items())
        if row["left"]=="active32":
            assert int(row["support"])==0 and float(row["origin"])<1.e-9
            assert max(float(row[k]) for k in ("full","since")) < .01
    missed = [r for r in comparisons if float(r["mixed"])>1]
    assert {r["left"] for r in missed} >= {"parent","iAll"}
    assert not any(float(r["original"])>=1 or float(r["new_V"])>=1.e-8 for r in matches)
    startup = [r for r in matches if r["run"]=="quiet" and float(r["actual"])>=.5]
    print("Startup margin failures", len(startup), "temporal mixed failures", len(missed))
    if args.strict_loaded:
        loaded = [r for r in matches if r["run"]!="quiet"]
        assert not any(int(r["signed_reversals"]) or int(r["held_signs"]) for r in loaded)
        assert all(float(r["force"])<822 and float(r["tight"])<=1 for r in loaded)
        print("Loaded signed rates, held signs and stricter temporal scales agree between implementations.")
    if args.strict_startup and startup:
        raise SystemExit("Startup half-margin test failed on the relaxed seed.")
    if args.strict_temporal and missed:
        raise SystemExit("Temporal target failed on independently replayed histories.")
    print("Archive and loaded implementation checks passed.")


if __name__ == "__main__":
    main()
