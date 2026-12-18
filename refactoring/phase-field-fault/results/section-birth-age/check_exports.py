"""Check the published triplets and the pilot against the tabulated observations."""
from collections import Counter
from math import isclose
from pathlib import Path
import sys

from comparisons import read, walls
from intervals import ages, amplitudes


def check(folder):
    def rows(name):
        return read(folder/(name+".csv"))

    audit = rows("audit")
    assert len({r["case"] for r in audit}) == len(audit) == 42
    by_case = {r["case"]:r for r in audit}
    cases = set(by_case)
    meshes = {(n,0,1) for n in (3,4)}
    boxes = {name for move in walls for name in move}
    expected = {(box,*mesh,age) for box in boxes for mesh in meshes for age in ages}
    expected.update(("6x4", *mesh, age) for mesh in [(3,0,2),(4,0,2),(4,2,1),(5,0,1)]
                    for age in ages)
    for table in (audit, rows("front_bounds")):
        assert expected == {(r["box"],int(r["n"]),int(r["shift"]),int(r["factor"]),float(r["age"]))
                            for r in table}
    for r in audit:
        assert r["stopped"] == "0" and not r["missing"]
        assert float(r["ratio_age"]) <= .43 and float(r["weak"]) < 1
        assert float(r["direct"]) < 215522
    for name in ("prefix", "preparation", "increments", "probe_cost"):
        assert Counter(r["case"] for r in rows(name)) == Counter(cases)
    for name, count in (("births",1), ("brackets",2)):
        assert Counter(r["case"] for r in rows(name)) == {
            k: count*int(float(r["entries"])) for k, r in by_case.items()}
    for r in rows("brackets"):
        sign = 1 if r["side"] == "lo" else -1
        assert int(r["ties"]) == 1 and int(r["born"]) == 8
        assert sign*float(r["raw"]) >= 0
        for field in ("wider", "wider_fd"):
            assert sign*float(r[field]) > float(r["tolerance"])
    markers = {(r["case"],r["tag"]):r for r in rows("markers")}
    assert len(markers) == 6*42+3
    for k in cases:
        for tag in ("h24","u60","u65","u70","x70","h32"):
            r = markers[k,tag]
            for level in ("002","020"):
                assert r["components"+level+"_8"] == r["components"+level+"_16"] == "1"
        assert all(float(markers[k,"u"+str(u)]["hold"]) < float(markers[k,"u"+str(u+5)]["hold"])
                   for u in (60,65))
    # Rounding tolerance of the independently supplied numbers in their printed units.
    for r in rows("pilot"):
        digits = {"hold":4,"gain":3}.get(r["field"],5)
        assert float(r["absolute"]) <= .5*10**(-digits), r
    assert len(rows("pilot")) == 21 and len(rows("front_bounds")) == 42
    assert len(rows("wall_interval")) == len(walls)*2*len(amplitudes)
    for r in rows("effects"):
        if r["field"] in amplitudes:
            delta = float(r["perturbed"])-float(r["control"])
            assert isclose(delta, float(r["C"]), rel_tol=1.e-8, abs_tol=1.e-16)
            assert isclose(100*delta/float(r["control"]), float(r["percent"]), rel_tol=1.e-8)
    print(len(audit), "histories,", len(markers), "markers,", len(rows("births")), "column releases")
    for r in rows("interval"):
        if not int(r["passes"]):
            print("Spread screen failed", r["box"],r["age"],r["field"],r["percent"],r["spread"])


if __name__ == "__main__":
    check(Path(sys.argv[1]))
