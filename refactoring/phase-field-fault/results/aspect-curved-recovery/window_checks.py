"""Locate the first different observations before continuing the five late schedules."""
from itertools import combinations

from hold_fe import read, root, write
from paths import archive, schedules
from measures import Origins
from rates import comparisons, gaps


def window(name):
    return ([root/"guard/even2"] if name=="even2" else [])+[root/"guarded"/name]


def assess():
    origin = Origins(archive,"coarse")
    rows = []
    for a,b in combinations(schedules,2):
        left,right = window(a),window(b)
        series = []
        for l,r in comparisons(left,right,0.):
            result = gaps(l,r,(origin,origin))
            result.update(a=a,b=b)
            for key in (287,2084):
                for name in ("f","V","slip","C","travel","theta","birth"):
                    result[f"first_{name}{key}"] = l[name][key]
                    result[f"second_{name}{key}"] = r[name][key]
            series.append(result)
        rows.extend(series)
        print(a,b,len(series),"first",series[0]["time"],
              "force failure",next((r["time"] for r in series if r["force"]>=822.),None),
              "movement mismatch",next((r["time"] for r in series if r["moves"]),None),
              "membership",max(r["support"] for r in series),
              "worst travel",max(r["travel"] for r in series),flush=True)
    write(root/"guarded/common.csv",rows)
    for r in read(root/"guarded/endpoints.csv"):
        x = next(z for z in reversed(rows) if z["a"]==r["left"] and z["b"]==r["right"])
        for label,key in (("time","time"),("force","force"),("speed","speed"),("C_gap","C_gap"),
                          ("travel","travel_m"),("moves","move")):
            assert float(x[label])==float(r[key]),(label,x[label],r[key])


if __name__=="__main__":
    assess()
