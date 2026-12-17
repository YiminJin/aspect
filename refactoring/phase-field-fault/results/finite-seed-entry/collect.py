"""Reduce verified histories to the review tables. No interpolation in time."""
import csv
from pathlib import Path
import sys

import numpy as np

from slab import save, Slab, ell


def rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def compact(value):
    try:
        return format(float(value), ".14g")
    except ValueError:
        return value


def halving(records):
    """Compare at common clocks. Keep absolute errors even below a marker."""
    cases = {}
    for row in records:
        cases.setdefault(row["case"], {})[float(row["us"])] = row
    for fine, path in cases.items():
        parameters = fine.split("-")
        parameters[4] = str(int(parameters[4])//2)
        coarse = "-".join(parameters)
        if coarse not in cases:
            continue
        assert path.keys() == cases[coarse].keys()
        fields = ("outer", "inner", "d0", "d1", "d2", "d3", "wall", "bulk", "spring",
                  "fracture", "friction", "radiation", "defect", "travel", "redistribution")
        stations = [k+str(i) for k in ("U", "L", "age", "local") for i in range(5)]
        for field in (*fields, *stations):
            pairs = [(float(cases[coarse][t][field]), float(row[field]), t)
                     for t, row in path.items()]
            distance, time = max((abs(x-y), t) for x, y, t in pairs)
            threshold = 1.e-8 if field.startswith(("U", "L", "local", "travel", "redistribution")) else 0.
            percent = [(100*abs((x-y)/y), t) for x, y, t in pairs if abs(y) > threshold]
            worst, clock = max(percent, default=("", ""))
            x, y, _ = pairs[-1]
            yield dict(coarse=coarse, fine=fine, field=field, maximum=distance, us=time,
                       final=abs(x-y), percent=worst, percent_us=clock, fine_final=y)


def sliding(raw):
    """Use actual accepted endpoints to draw the sharp rise through 10 nm."""
    for shift in (0, 2):
        case = f"4-{shift}-6-82-64"
        o = Slab(4, shift)
        for file in sorted((raw/case).glob("step*.npz")):
            with np.load(file) as state:
                time = float(state["etime"])*1.e6
                if time < 2:
                    continue
                slip = state["eslip"]
            row = dict(case=case, us=time)
            for index, offset in enumerate((.25, .5, 1., 0.), 1):
                station = np.searchsorted(o.s/ell, o.edge+offset)
                row[f"U{index}"] = slip[station]
            yield row


def reduce_case(folder, output):
    def load(name):
        file = folder/(name+".csv")
        return rows(file) if file.exists() else []

    cost, = load("cost")
    if "trials" in cost:
        cost["stages"] = cost.pop("trials")
    summary, = load("summary")
    finished = folder.with_suffix(".log").read_text().splitlines()[-1]
    assert finished.startswith("Finished")
    case = folder.name
    fields = dict(case=case, seconds=finished.split()[-1], **cost, **summary)
    output["checks"].append(fields)
    assert int(cost["steps"]) == len(list(folder.glob("step*.npz")))
    assert int(cost["crossings"]) == len(load("crossings"))
    assert len(load("birth")) == len(load("directions")) == 2*int(cost["crossings"])
    assert len(load("coefficient")) == int(int(summary["release"]) > 0)
    for row in load("birth"):
        assert int(row["stations"]) == 8
    for row in load("directions"):
        assert (float(row["assembled"]) < 0) == (row["side"] == "high")
        for key in ("probe_row", "probe_fd"):
            assert (float(row[key]) < 0) == (row["side"] == "high")
    assert len(load("samples")) == 13 and len(load("profiles")) == 3
    for name in ("samples", "crossings", "directions", "coefficient", "birth", "markers"):
        output[name].extend(dict(case=case, **row) for row in load(name))
    for profile in load("profiles"):
        n, shift, _, _, _, *box = map(int, case.split("-"))
        width = box[0] if box else 6
        cells = n*width+shift
        for j in range(cells):
            values = [profile[f"b{3*j+k}"] for k in range(3)]
            output["profiles"].append(dict(case=case, us=profile["us"], cell=j,
                                           width=width/cells, a=values[0], b=values[1], c=values[2]))


if __name__ == "__main__":
    raw, out = map(Path, sys.argv[1:])
    names = ("checks", "samples", "crossings", "directions", "coefficient", "birth", "markers", "profiles")
    data = {key: [] for key in names}
    for folder in sorted(raw.iterdir()):
        if folder.is_dir():
            reduce_case(folder, data)
    data["halving"] = list(halving(data["samples"]))
    data["sliding"] = list(sliding(raw))
    for name, records in data.items():
        save(out/(name+".csv"), [{k: compact(v) for k, v in row.items()} for row in records])
        print(name, len(records))
