"""Check a postprocessed Stage 16D hold against the retained straight strip."""
import argparse
import csv
from math import exp, expm1, isclose
from pathlib import Path

archive = Path(__file__).resolve().parent / "data"


def read(folder, name):
    with (folder / (name + ".csv")).open() as stream:
        return list(csv.DictReader(stream))


def require(condition, label):
    if not condition:
        raise ValueError(label)


def check(folder):
    # The native comparison uses four equal steps, starting from the same
    # accepted state on each branch. Check the rate integral independently.
    dt = 2.0**-18
    speeds = read(folder, "native_speeds")
    work = read(folder, "native_work")
    require(len(speeds) == len(work) == 8, "Expected four intervals on each branch")
    for mode, sign in (("coupled", 1), ("frozen", -1)):
        path = [row for row in speeds if row["mode"] == mode]
        budget = [row for row in work if row["mode"] == mode]
        require(len(path) == len(budget) == 4, mode)
        travel, age = 1.0000004607e-6, .3693130047
        previous = float(path[0]["before"])
        previous_mean = None
        for i, (row, terms) in enumerate(zip(path, budget), 1):
            label = f"{mode} quarter {i}"
            after, mean = float(row["after"]), float(row["mid"])
            require(int(row["k"]) == 64 and float(row["elapsed_s"]) == dt*i, label)
            require(float(row["before"]) == previous and after > 0, label)
            require(sign*(after-previous) > 0, label + " endpoint trend")
            require(previous_mean is None or sign*(mean-previous_mean) > 0, label + " mean trend")
            previous, previous_mean = after, mean
            travel += abs(mean)*dt
            z = dt*abs(mean)/1.e-6
            age = age*exp(-z) + dt*(-expm1(-z)/z if z else 1)
            require(abs(float(row["U"])-travel) < 3.e-16, label + " travel")
            require(abs(float(row["theta"])-age) < 5.e-11, label + " age")
            require((float(row["max_b"]) == 0) == (mode == "frozen"), label + " phase")
            require(terms["q"] == row["q"] and float(terms["W"]) > 0, label + " wall clock or body work")
            change = sum(float(terms[k]) for k in ("delta_bulk", "delta_spring", "delta_surface", "friction"))
            require(abs(float(terms["W"])-change-float(terms["rhs"])) < 1.e-9, label + " work")

    # Compare the same clocks and station in a new run. The upstream driver
    # applies the physical tolerances to the unrounded fields before export.
    for table, keys in (("native_speeds", "q k beta before mid after d theta U"),
                        ("native_work", "q W delta_bulk delta_spring delta_surface friction")):
        for row, ref in zip(read(folder, table), read(archive, table), strict=True):
            require(row["mode"] == ref["mode"], table + " mode")
            for key in keys.split():
                require(isclose(float(row[key]), float(ref[key]), rel_tol=1.e-7),
                        f"{table} {row['mode']} {key} at {row['q']}")

    # Require both signs in the separately assembled reference, including
    # common physical positions and integrated first/last quarter means.
    cases = set()
    for row in read(folder, "refinement"):
        if row["law"] != "weak":
            continue
        cases.add((int(row["n"]), int(row["refine"]), int(row["parts"]), row["mode"]))
        sign = 1 if row["mode"] == "coupled" else -1
        for key in ("dV", "dmean", "dVfixed", "dVlinear"):
            require(sign*float(row[key]) > 0, f"{row['mode']} reference {key}")
    required = {(n, r, p, mode) for n, r, p in ((8, 1, 16), (8, 1, 32), (8, 4, 16), (16, 1, 4), (16, 1, 8))
                for mode in ("coupled", "frozen")}
    require(required <= cases, "Missing refinement pair")
    print("16D fixed-force regression passed for both branches and both meshes.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tables", nargs="?", type=Path, default=archive)
    check(parser.parse_args().tables)
