"""Read only numerical tables from the optional external review. No archive code runs."""
from csv import DictReader
from hashlib import sha256
from pathlib import Path
import sys
from zipfile import ZipFile

from native import Case, prior, table, save


def compare(data, archive):
    def reference(name):
        return DictReader(archive.read(name+".csv").decode().splitlines())

    def index(file, *keys):
        return {tuple(row[k] for k in keys): row for row in table(data/(file+".csv"))}

    snapshots = index("snapshots", "case", "tag")
    sections = index("sections", "case", "tag", "x")
    directions = index("direction", "case", "level")
    passages = index("passages", "case", "site", "event")
    walls = index("wall", "case", "stage")
    costs = {r["case"]: r for folder in (prior/"data", data) for r in table(folder/"cost.csv")}
    checks = index("audit", "case")
    results = []

    def check(name, key, label, record, **observed):
        for field, value in observed.items():
            expected = float(record[field])
            delta = abs(value-expected)
            results.append(dict(table=name, case=key, label=label, field=field, local=value,
                                pilot=expected, absolute=delta,
                                relative=delta/abs(expected) if expected else "",
                                same_float=int(value == expected)))

    def identity(row):
        T, W, H = (int(row[k]) for k in ("T_us", "W", "H"))
        return Case(T, width=W, height=H)

    for row in reference("box_review"):
        case = identity(row)
        tag = row["match"]
        s = snapshots[case.name, tag]
        y = sections[case.name, tag, "2.25"]
        check("box", case.name, tag, row, hold_us=(float(s["time"])-case.T)*1.e6,
              core_um=float(s["core"])*1.e6, s020=float(s["s020"]), r020=float(s["r020"]),
              L225_um=float(y["L"])*1.e6, theta225_ms=float(y["theta"])*1.e3)
    for row in reference("age_review"):
        case = identity(row)
        s = sections[case.name, "u70", row["x"]]
        check("age", case.name, row["x"], row, travel_Dc=float(s["L"])*1.e6,
              theta_ms=float(s["theta"])*1.e3, initial_ms=float(s["B"])*1.e3,
              source_us=float(s["Q"])*1.e6, initial_pct=float(s["fraction"])*100,
              interpolation_gap_pct=100*(float(s["temporal"])+float(s["spatial"]))/float(s["theta"]))
    for row in reference("wall_review"):
        s = walls[row["case"], row["stage"]]
        check("wall", row["case"], row["stage"], row, time_us=float(s["time"])*1.e6,
              rms_MPa=float(s["rms"])*1.e-6, independent=float(s["normalized"]), solver_row=float(s["direct"]))
    for row in reference("direction_review"):
        case = Case.parse(row["case"])
        if case.ramp_us == 80:  # outside 18E
            continue
        level = row["level"].zfill(3)
        d = directions[case.name, level]
        p = passages[case.name, "one", level]
        check("direction", case.name, level, row, D=float(d["D"]),
              hold_right_us=(float(p["right"])-case.T)*1.e6)
    for row in reference("pilot_checks"):
        key = row["name"]
        a, c = checks[key,], costs[key]
        check("audit", key, "maximum", row, wall_min=float(a["wall_margin"]),
              identity_max_abs=float(a["identity"]), ratio_max=float(a["ratio"]),
              weak_max=float(a["weak"]), travel_max=float(a["ratio_age"]),
              **{k: float(c[k]) for k in ("accepted", "entries", "retries", "stages", "corrections")})
    save(data/"pilot.csv", results)


if __name__ == "__main__":
    path = prior.parents[1]/"Stage_18D_review.zip"
    if path.exists():
        with ZipFile(path) as archive:
            print(path.name, sha256(path.read_bytes()).hexdigest())
            compare(Path(sys.argv[1]), archive)
