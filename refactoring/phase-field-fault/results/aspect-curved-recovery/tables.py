"""Small review tables with explicit denominators, stage selection and units in METHODS.md."""
import argparse
from pathlib import Path

from hold_fe import read, root, write, wide
from paths import families, schedules
from clocks import summary


def summary_rows(names,measure,out):
    snapshots,levels,markers,faces,later,work,weights = [],[],[],[],[],[],[]
    for name in names:
        path = measure/name
        times = {float(r["time"]) for r in read(path/"work.csv")}
        stop = max(times)
        report = {8.e-6,13.e-6,31.e-6,40.625e-6,stop}
        for r in read(path/"curve.csv.gz"):
            if float(r["time"]) in report and int(r["stage"]):
                snapshots.append(dict(name=name,**r))
        for r in read(path/"birth.csv.gz"):
            if float(r["time"]) in report and int(r["stage"]) and r["birth"]=="later":
                later.append(dict(name=name,**r))
        for r in read(path/"faces.csv.gz"):
            if float(r["time"]) in report and int(r["stage"]):
                faces.append(dict(name=name,**r))
        for r in read(path/"phase_levels.csv"):
            levels.append(dict(name=name,**r))
        for r in read(path/"passage.csv"):
            if r["event"] in ("joint","strict") and int(r["endpoints"]):
                markers.append(dict(name=name,**r))
        for r in read(path/"groups.csv"):
            if float(r["cells"])>.5:
                weights.append(dict(r))
        for r in read(path/"work.csv"):
            if float(r["time"]) in report:
                work.append(dict(name=name,**r))
    for name,rows in (("reach",snapshots),("markers",markers),("trajectories",work),("later",later),
                      ("sensitivity",levels),("faces",faces),("large_groups",weights)):
        write(out/(name+".csv"),rows)


def fixed(measure,a,b,out):
    """All endpoint observations at matched physical positions, independently on each side."""
    def read_values(name):
        p = measure/name
        def address(r):
            return float(r["time"]),int(r["side"])
        curve = {address(r):r for r in read(p/"curve.csv.gz") if int(r["stage"])}
        return {(*address(r),float(r["x_over_ell"])):(r,curve[address(r)]) for r in read(p/"markers.csv.gz")
                if int(r["stage"]) and int(r["linear"])}
    left,right = read_values(a),read_values(b)
    records = []
    for key in sorted(left.keys() & right.keys()):
        (x,m),(y,n) = left[key],right[key]
        r = dict(time=key[0],side=key[1],marker=key[2])
        for u,v,fields in ((x,y,("fresh_slip","fresh_travel","travel","V","f","theta","fresh_friction",
                                  "incident","joint","strict")),
                           (m,n,("s100","s200","r200","bend_friction","bend_travel"))):
            for field in fields:
                r["a_"+field],r["b_"+field] = u[field],v[field]
                r["gap_"+field] = abs(wide(u[field])-wide(v[field]))
        records.append(r)
    write(out/f"positions-{a}-{b}.csv.gz",records)
    print("Common endpoint samples",a,b,len(records),"different passage decisions",
          sum(r["gap_joint"] for r in records),flush=True)
    return records


def fixed_summary(a,b,records):
    """Retain the clock of each maximum. Compare traction only after both markers pass."""
    for side,marker in sorted({(r["side"],r["marker"]) for r in records}):
        rows = [r for r in records if (r["side"],r["marker"])==(side,marker)]
        shared = [r for r in rows if int(r["a_joint"]) and int(r["b_joint"])]
        entry = dict(a=a,b=b,side=side,marker=marker,common=len(rows),first=rows[0]["time"],
                     last=rows[-1]["time"],after_joint=len(shared))
        for k in ("joint","strict"):
            times = [r["time"] for r in rows if r["gap_"+k]]
            entry[k+"_differences"] = len(times)
            if times:
                entry[k+"_first"],entry[k+"_last"] = times[0],times[-1]
        for k in ("s200","r200","fresh_travel","fresh_slip","bend_friction","V","f"):
            subset = shared if k in ("V","f") else rows
            if subset:
                worst = max(subset,key=lambda r:r["gap_"+k])
                entry["max_"+k] = worst["gap_"+k]
                entry["time_"+k] = worst["time"]
                entry["final_"+k] = subset[-1]["gap_"+k]
        yield entry


def differences(rates,out):
    rows,alerts = [],[]
    for file in sorted(rates.glob("*.csv.gz")):
        values = read(file)
        name = file.name[:-7]
        for part in ("all","internal","endpoint"):
            subset = [r for r in values if part=="all" or int(r["left_stage"])==(part=="endpoint")]
            if not subset:
                continue
            entry = dict(match=name,part=part,times=len(subset),end=subset[-1]["time"])
            for field in ("speed","force","moves","support","origins","positive","slip","travel","C_gap",
                          "fresh_gap","fresh_abs","friction","radiation","C_relative","all_held_sign",
                          "all_rebuilt_sign","delta_10nm","delta_100nm","delta_1um"):
                worst = max(subset,key=lambda r:abs(wide(r[field])))
                entry[field] = abs(wide(worst[field]))
                entry[field+"_time"] = worst["time"]
            for k,v in (("speed",1.e-8),("force",822.),("origins",1.e-9)):
                entry[k+"_failures"] = sum(wide(r[k])>=v for r in subset)
            for name2 in ("moves","support","delta_10nm","delta_100nm","delta_1um","positive"):
                entry[name2+"_changes"] = sum(wide(r[name2])!=0 for r in subset)
            for prefix in ("all","bend","nm10","um1","later"):
                for tag in ("relative","max","force","C"):
                    k = prefix+"_"+tag
                    measured = [r for r in subset if r.get(k,"")]
                    if not measured:
                        continue
                    r = max(measured,key=lambda row:wide(row[k]))
                    entry[k],entry[k+"_time"] = r[k],r["time"]
                    if tag=="max":
                        for key in ("key","length","rate","gap"):
                            entry[prefix+"_"+key] = r[prefix+"_"+key]
                        entry[prefix+"_times"] = len(measured)
            rows.append(entry)
            if part=="all":
                for key in ("speed","force","slip","travel","C_relative","fresh_gap"):
                    r = max(subset,key=lambda t:abs(wide(t[key])))
                    alerts.append(dict(match=name,criterion=key,**r))
    write(out/"rates.csv",rows)
    write(out/"rate_peaks.csv",alerts)


def grant_table(measure,a,b):
    """Match by actual keys. Handle changes in grouping and missing keys explicitly."""
    def index(name):
        rows = {}
        for r in read(measure/name/"formations.csv"):
            for key in r["keys"].split():
                assert key not in rows
                rows[key] = r
        return rows
    x,y = index(a),index(b)
    for key in sorted(x.keys()|y.keys(),key=int):
        row = dict(left=a,right=b,key=key)
        for prefix,source in (("a",x),("b",y)):
            for tag in ("time","high","ties","cells","length","side"):
                row[prefix+"_"+tag] = source.get(key,{}).get(tag,"")
        if key in x and key in y:
            row.update(delta=wide(y[key]["time"])-wide(x[key]["time"]),
                       same_ties=int(x[key]["ties"]==y[key]["ties"]),
                       same_group=int(x[key]["keys"]==y[key]["keys"]))
        yield row


def full_accuracy(source,out):
    aggregate = []
    for name in ("mesh48","native",*schedules[1:]):
        pattern = f"{name}-*.csv.gz" if name in ("mesh48","native") else f"suffix-{name}.csv.gz"
        records = [r for f in sorted(source.glob(pattern)) for r in read(f)]
        if not records:
            continue
        for part,chosen in (("all",records),("internal",[r for r in records if not int(r["left_stage"])]),
                            ("endpoint",[r for r in records if int(r["left_stage"])]),
                            ("smooth",[r for r in records if int(r["smooth"])]),
                            ("switching",[r for r in records if not int(r["smooth"])])):
            if chosen:
                aggregate.append(dict(comparison=name,part=part,first=chosen[0]["time"],last=chosen[-1]["time"],
                                      **summary(chosen)))
    if aggregate:
        write(out/"additional_accuracy.csv",aggregate)


def assemble(names,measure,out,source):
    out.mkdir(parents=True,exist_ok=True)
    summary_rows(names,measure,out)
    matrices = [("coarse","mesh48"),("fine","time48"),("mesh48","time48"),("coarse","fine"),
                ("coarse","native"),("even2","shift1"),*(("even0",k) for k in schedules[1:])]
    positions = []
    for a,b in matrices:
        if a in names and b in names:
            positions.extend(fixed_summary(a,b,fixed(measure,a,b,out)))
    if positions:
        write(out/"position_errors.csv",positions)
    decisions = []
    for a,b in [("coarse","fine"),("mesh48","time48"),("coarse","native"),
                *(("even0",k) for k in schedules[1:])]:
        if a in names and b in names:
            decisions.extend(grant_table(measure,a,b))
    if decisions:
        write(out/"grants.csv.gz",decisions)
    if (source/"rates").exists():
        differences(source/"rates",out)
    full_accuracy(source/"comparisons",out)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("names",nargs="+",choices=families)
    p.add_argument("--source",type=Path,default=root)
    p.add_argument("--output",type=Path,default=root/"summary")
    a = p.parse_args()
    assemble(a.names,a.source/"measure",a.output,a.source)
