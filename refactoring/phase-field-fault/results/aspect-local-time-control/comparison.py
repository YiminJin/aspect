"""Common-target observables and cost. Uses only the portable CSV records."""
import csv
import gzip
from collections import defaultdict
from pathlib import Path

here = Path(__file__).resolve().parent
data = here/"data"
windows = ("A397", "A349", "D1370", "D1558", "D1306")
# Station and its reflection are excluded in "other" extrema.
focus = {"A397": 64, "A349": 231, "D1370": 231, "D1558": 64}
references = ("fine", "shift")
uniform = {"A": "8", "D": "2"}


def read(name, directory=data):
    file = directory/(name+".csv")
    with (file.open() if file.exists() else gzip.open(str(file)+".gz", "rt")) as stream:
        return list(csv.DictReader(stream))


def grouped(rows):
    result = defaultdict(list)
    for row in rows:
        result[row["case"], row["method"]].append(row)
    return result


def peak(rows, key):
    return max((abs(float(r[key])) for r in rows), default=0.)


def comparison(directory=data):
    history, events, changes, parts = (grouped(read(key, directory)) for key in
                                       ("history", "events", "changes", "partition"))
    for cost in read("cost", directory):
        case, method = cost["case"], cost["method"]
        key = case, method
        steps = parts[key]
        record = history[key]
        end = record[-1]
        entry = events[key]
        ref = history[case, "fine"]
        assert [r["time"] for r in ref] == [r["time"] for r in record]
        result = dict(case=case, method=method, start_us=1.e6*float(steps[0]["start"]),
                      end_us=1.e6*float(end["time"]), station=focus.get(case, ""),
                      columns=" ".join(dict.fromkeys(r["column"] for r in entry)),
                      grant_us=1.e6*float(entry[0]["lo"]) if entry else "",
                      dt_min_ns=1.e9*min(float(r["dt"]) for r in steps),
                      dt_max_ns=1.e9*max(float(r["dt"]) for r in steps))
        for i in (231, 64):
            for name in ("du", "travel"):
                result[f"{name}{i}_nm"] = float(end[name+str(i)])*1.e9
            for name in ("age", "f", "V"):
                result[name+str(i)] = end[name+str(i)]
        for level in references:
            dt = slip = ""
            if case in focus:
                comparison_key = case, level
                dt = 1.e9*(float(entry[0]["lo"])-float(events[comparison_key][0]["lo"]))
                field = "du"+str(focus[case])
                expected = float(history[comparison_key][-1][field])
                assert expected != 0.
                slip = 100*(float(end[field])-expected)/abs(expected)
            result[level+"_ns"] = dt
            result[level+"_percent"] = slip
        delta = changes[key]
        assert len(delta) == (0 if method == "fine" else len(record))
        for field in ("membership", "masks", "mid_masks", "mask_phase", "mask_motion",
                      "phase", "face", "row", "virgin", "spring",
                      "f", "V", "slip", "travel", "age", "other_f", "other_slip"):
            result[field+"_peak"] = peak(delta, field)
            result[field+"_last"] = peak(delta[-1:], field)
        for field in ("other_slip", "other_f"):
            result[field+"_station"] = (max(delta, key=lambda r: abs(float(r[field])))[field+"_index"]
                                         if delta else "")
        for field in ("left_s020", "right_s020", "left_s002", "right_s002", "left_r020",
                      "right_r020", "left_r002", "right_r002", "bulk", "spring", "fracture",
                      "wall", "friction", "radiation", "defect", "absolute"):
            label = {"wall": "wall_work", "spring": "spring_energy"}.get(field, field)
            result[label] = end[field]
            result[label+"_error"] = max(abs(float(r[field])-float(q[field])) for r, q in zip(record, ref))
        yield {**result, **cost}


def worst(row, unit):
    return max(abs(float(row[key+"_"+unit])) for key in references)


if __name__ == "__main__":
    for row in comparison():
        key = row["case"], row["method"]
        print(*key, "pairs", row["pairs"], "wall %.1f" % float(row["wall"]),
              ("%.6g ns %.6g %%" % (worst(row, "ns"), worst(row, "percent")) if row["station"] else "quiet"))
