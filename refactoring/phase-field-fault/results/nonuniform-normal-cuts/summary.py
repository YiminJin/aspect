"""Fail on incomplete sweeps or a failed independent verification.
Keep rejected trials and unresolved damage signs visible in the tables.
"""
from pathlib import Path
from collections import Counter
import csv
import sys

import numpy as np

from audit import table

root = Path(sys.argv[1])
folder = root/"measure"


def read(name):
    with (folder/name).open() as f:
        return list(csv.DictReader(f))


cases = {row["case"]:row for row in read("cost.csv")}
accuracy = {row["case"]:row for row in read("accuracy.csv")}
for route in ("cut","nodal"):
    for key,values in (("p",[1,2,4,8,16]),("q",[6,8,12]),("n",[32,48,64])):
        for value in values:
            case = cases[f"{route}-{key}{value}"]
            if route=="cut":
                assert case["status"]=="accepted"
for row in read("publication.csv"):
    assert int(row["outside"])==0
    if row["second"] in ("retry","restart","cut-p4"):
        assert int(row["identical"])
assert len(read("publication.csv"))==35 and len(read("tangent.csv"))==45
assert all(int(row["outside"])==0 for row in read("matched.csv"))
assert all(float(row["split24_m"])<1.e-16 for row in read("load.csv"))
assert all(float(row["accepted_age_s"])<1.e-12 for row in read("equations.csv") if int(row["accepted"]))
for key in ("combined","history","retry","restart","changed-ranks","two","fd","mild-fd","clean"):
    assert cases[key]["status"]=="accepted"
for key in ("slow","slow-retry"):
    assert not (root/key/"accepted.txt").exists() and cases[key]["status"]=="work"
assert len(read("condensed.csv"))==sum(v["route"]=="nodal" for v in cases.values())
assert all(float(row["solve_residual"])<5.e-8 for row in read("condensed.csv"))
# Segmentation is immaterial for cut mechanics at the same ordered labels.
for e,p in [(2,1),(4,2),(16,8)]:
    for name in ("fields","columns","stations","ages","state"):
        data = [np.loadtxt(root/c/f"{name}-1-0.txt") for c in (f"segment-e{e}",f"cut-p{p}")]
        np.testing.assert_allclose(*data,atol=1.e-10,rtol=1.e-9)

cut = ["cut-p4","cut-n32","cut-n48","cut-n64"]
mild = [f"mild-n{n}" for n in (16,32,48,64)]
nodal = ["nodal-p4","default-nodal","nodal-n48","nodal-n64"]
for group in (cut,mild):
    for key in ("rate_rms_m_s","traction_rms_Pa"):
        assert np.all(np.diff([float(accuracy[name][key]) for name in group])<0)
rows = read("damage.csv")
counts = []
for group,series in [("strong cut",cut),("mild cut",mild),("strong nodal",nodal)]:
    for front in ("support","reference_speed","damage","straddle"):
        for span in ("fixed","shrinking"):
            selected = [d for d in rows if d["case"] in series and d["span"]==span and int(d["accepted"])
                        and (d["side"]=="straddle" if front=="straddle"
                             else (d["front"]==front and d["side"]!="straddle"))]
            correct = sum(1-int(d["wrong"]) for d in selected)
            resolved = sum(int(d["resolved"]) for d in selected)
            assert all(not (int(d["wrong"]) and int(d["resolved"])) for d in selected)
            if group.endswith("cut") and front!="straddle":
                assert correct==resolved==len(selected)==8
            counts.append(dict(group=group,front=front,span=span,tests=len(selected),
                               correct=correct,resolved=resolved,
                               max_quadrature_J_m=max(float(d["quadrature_J_m"]) for d in selected)))
table(folder/"signs.csv",counts)
print(len(cases),"jobs",Counter(x["status"] for x in cases.values()))
print(len(rows),"damage variations including returned trials, denominators in signs.csv")
