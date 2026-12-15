"""Build the morning comparison from fresh logs. Never replace expected outputs."""
import csv
import hashlib
from pathlib import Path
import re
import sys

import numpy as np

from endpoint_check import save

root = Path(sys.argv[1])
tables = root/"measure"


def log(path):
    return (root/path).read_text(errors="replace")


def steps(folder):
    with (root/folder/"tables/steps.csv").open() as stream:
        return list(csv.DictReader(stream))


def final_residuals(folder):
    result = []
    pattern = (r"Coupled fault Newton (\d+): bulk ([^ ]+) \(target ([^)]+)\), "
               r"section ([^ ]+) \(target ([^)]+)\)")
    for file in sorted(folder.glob("*.log")):
        for i, bulk, limit, section, tolerance in re.findall(pattern, file.read_text()):
            if i == "0":
                result.append(None)
            result[-1] = (int(i), float(bulk), float(limit), float(section), float(tolerance))
    assert len(result) == 5
    return result


def mature():
    for filename in ("compression.csv", "stations.csv", "refinement.csv"):
        assert ((root/"baseline/tables"/filename).read_bytes() ==
                (root/"regression/tables"/filename).read_bytes())
    with (root/"regression/tables/compression.csv").open() as stream:
        band = {(x["case"],x["step"]): x for x in csv.DictReader(stream) if x["region"]=="band"}
    cases = {}
    baseline = steps("baseline")
    candidate = steps("regression")
    assert len(baseline) == len(candidate) == 40
    rows = []
    for before, after in zip(baseline, candidate):
        timings = {"base_s": before.pop("wall_total_s"), "candidate_s": after.pop("wall_total_s")}
        assert before == after and after["cuts"] == "0"
        name = after["case"]
        if name == "bp-ref":  # Shared reference only.
            continue
        if name not in cases:
            a, b = (final_residuals(root/lane/name) for lane in ("baseline", "regression"))
            assert a == b
            cases[name] = a
        count, bulk, limit, section, tolerance = cases[name][int(after["step"])]
        assert count == int(after["newton"]) and bulk <= limit and section <= tolerance
        measured = band[name,after["step"]]
        assert float(measured["raw_Pa"])>0
        rows.append(dict(**after, min_native_band_Pa=measured["raw_Pa"],
                         pressure_Pa=measured["pressure_Pa"], minus_nn_Pa=measured["minus_tau_nn_Pa"],
                         bulk=bulk, bulk_limit=limit, section=section,
                         section_limit=tolerance, **timings))
    save(tables/"mature.csv", rows)
    costs = []
    for name in ("baseline-1","candidate-1","candidate-2","baseline-2"):
        ranks, seconds, status = log(name+"/fresh.cost").split()
        assert ranks == "2" and status == "0"
        assert final_residuals(root/name) == cases["free"]
        costs.append(dict(run=name, ranks=ranks, seconds=seconds,
                          child_peak_KiB=log(name+"/peak-KiB").strip()))
    save(tables/"cost.csv", costs)


def solve_limits():
    rows = []
    for folder in sorted(root.glob("cycle-*/*/cost")):
        case = folder.parent
        ranks, seconds, code, peak = folder.read_text().split()
        text = (case/"run.log").read_text(errors="replace")
        initial = re.search(r"before projection: residual (\S+) m\^2, unsigned assembly scale (\S+)", text)
        corrections = re.findall(r"Midpoint iteration (\d+), mechanics (\S+),", text)
        residuals = re.findall(r"(?:final condensed free residual |true relative residual )([^ ,]+)", text)
        # The direct log also reports the unpolished maximum. Its decision
        # uses the final condensed residual. Keep only that for direct solves.
        if "UMFPACK" in text:
            residuals = re.findall(r"final condensed free residual ([^,]+)", text)
        krylov = re.findall(r"Growing FGMRES iterations (\d+)", text)
        if code != "0":
            assert float(residuals[-1]) > 8.e-13 and "failed" in text
        else:
            assert len(list(case.glob("step-*-0.txt"))) == 6
            assert max(map(float, residuals)) <= 8.e-13
        rows.append(dict(cells=case.parent.name.split("-")[1], method=case.name, exit=code,
                         accepted=len(list(case.glob("step-*-0.txt"))),
                         continuity_m2=initial[1], scale_m2=initial[2],
                         first_mechanics=corrections[0][1] if corrections else "",
                         linear_calls=len(residuals), completed_Krylov=sum(map(int,krylov)),
                         max_true_relative=max(map(float,residuals)), required=8.e-13,
                         seconds=seconds, child_peak_KiB=peak))
    assert len(rows) == 8
    save(tables/"limits.csv", rows)


def tests():
    assert "3490 assertions in 86 test cases" in log("combined/unit.log")
    assert log("combined/focused.log").count("12 test cases") == 2
    failed = set(re.findall(r"\d+ - (\S+) \(Failed\)", log("tests/ctest.log")))
    assert failed <= {"pressure_constraint"}
    assert "13/13 Test" in log("tests/ctest.log")
    assert ("pressure_constraint" in failed) == ("pressure_constraint (Failed)" in log("pressure/log"))
    assert log("tests/controls.log").splitlines() == [
        "passed "+s for s in ("newton","hanging","stage","closure","prescribed")]
    for file in ("statistics.notime", "statistics.cmp.notime"):
        assert (root/"tests/checks/ctest/output-pressure_constraint"/file).read_bytes() == (
            root/"pressure/ctest/output-pressure_constraint"/file).read_bytes()
    runs = re.findall(r"/13 Test\s+#\d+: (\S+) \.+[ *]+(Passed|Failed)\s+([\d.]+) sec",
                      log("tests/checks/scope.log"))
    assert len(runs)==13
    assert {name for name,status,t in runs if status=="Failed"}==failed
    save(tables/"ctest.csv",[dict(case=name,outcome=status,seconds=t) for name,status,t in runs])
    print("Scoped failures", sorted(failed), "Pressure comparison identical on both builds")


def projection():
    # The initial DG projection already changed the incoming parent.
    # Keep both sides of the first error before computing changes of storage.
    folder=root/"sims/compatible"
    native,projected=[np.loadtxt(folder/case/"legs.txt",max_rows=32768)
                      for case in ("stationary","projection")]
    np.testing.assert_array_equal(native[:,:3],projected[:,:3])
    np.testing.assert_array_equal(native[:,10],projected[:,10])
    w=native[:,2]/.015625
    assert abs(sum(w)-.5)<1.e-12
    old,t=native[:,11],projected[:,11]
    i=np.argmax(abs(t-old))
    loss=w@((t-old)*(t+old))/(2.e6)
    np.testing.assert_allclose([abs(t[i]-old[i]),loss],[.853449481,-2.96323e-10],rtol=2.e-6)
    rows=[]
    for case in ("projection","stationary","z"):
        start=np.loadtxt(folder/case/"legs.txt",max_rows=len(native))
        assert len(start)==len(native)
        shear=start[:,11]
        steps=[np.loadtxt(folder/case/f"step-{k}-0.txt",skiprows=1) for k in (1,2)]
        changes=[data[:,8]-data[:,4] for data in steps]
        storage=lambda a,b: w@((b-a)*(b+a))/(2.e6)
        rows.append(dict(case=case,x_m=native[i,0],y_m=native[i,1],expected_Pa=old[i],
                         incoming_Pa=shear[i],max_error_Pa=max(abs(shear-old)),
                         initial_J_m2=storage(old,shear),
                         outgoing_J_m2=storage(steps[0][:,7],steps[0][:,11]),
                         signed_m=w@changes[0],local_m=w@abs(changes[0]),
                         mechanical_local_m=sum(w@abs(change) for change in changes),
                         both_local_m=sum(w@abs(step[:,12]-step[:,4]) for step in steps)))
        if case!="projection":
            assert rows[-1]["both_local_m"]<1.e-12
    save(tables/"projection.csv",rows)


def identities():
    paths = [root/name/"aspect-release" for name in (
        "bp/final","bp/tensor","history","combined","lift","direct-lift",
        "moving/release","overlap","same","element")]
    paths += [root/name/"libfracture_rows.release.so" for name in (
        "sims/operator","coupled/operator","cycle-128/operator","cycle-256/operator",
        "plugin-build","precise/plugin-build","moving/operator")]
    paths += [root/"slab", Path("build-handoff/final/bp/libbp3_qd.release.so"),
              Path("build-handoff/final/pilot/libnodal_pilot.release.so")]
    if (root/"between/plugin-build").is_dir() and not (root/"between/plugin-build").is_symlink():
        paths.append(root/"between/plugin-build/libfracture_rows.release.so")
    with (tables/"builds.sha256").open("w") as output:
        for file in paths:
            with file.open("rb") as data:
                digest = hashlib.file_digest(data, "sha256").hexdigest()
            name = file.relative_to(root) if file.is_absolute() else file
            print(digest, name, sep="  ", file=output)


if __name__ == "__main__":
    mature()
    solve_limits()
    tests()
    projection()
    identities()
