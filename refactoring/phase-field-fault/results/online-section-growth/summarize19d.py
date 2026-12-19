"""Consolidate the private runs. Preserve every attempt and the native chains."""
import csv
from collections import defaultdict
import gzip
import io
from pathlib import Path
import sys
from replay19d import digest, chain, data
from chart import table, save
from verify19c import bounds


def total(rows,key):
    return sum(float(r[key]) for r in rows)


def summarize_search(tag,rows):
    assert all(float(r["discrepancy"])<1.e-12 and float(r["slack"])>=-1.e-12 for r in rows)
    assert all(float(r["exterior"])>0 and float(r["full_wall"])>0 for r in rows)
    def count(k):
        return sum(int(r[k]) for r in rows)
    return dict(tag=tag,checks=len(rows),virgin=count("virgin"),queries=count("queries"),
                available=count("available"),stations=count("stations"),rows=count("rows"),
                low=min(int(r["queries"]) for r in rows),high=max(int(r["queries"]) for r in rows),
                inconclusive=count("inconclusive"),uncertain_columns=count("inconclusive_cols"),
                expanded=sum(int(r["expansions"])>0 for r in rows),extra=count("expansions"),
                full=sum(r["queries"]==r["virgin"] for r in rows),
                losing=sum(bool(r["losses"]) for r in rows),losses=sum(len(r["losses"].split()) for r in rows),
                ties=sum(len(r["ties"].split())>1 for r in rows),cpu=total(rows,"cpu"),
                full_cpu=total(rows,"full_cpu"),ratio=total(rows,"cpu")/total(rows,"full_cpu"),
                L=min(float(r["L"]) for r in rows),remote=min(float(r["beyond"]) for r in rows),
                fixed=min(float(r["outside"]) for r in rows),slack=min(float(r["slack"]) for r in rows),
                max_error=max(float(r["discrepancy"]) for r in rows))


def consolidate(root):
    items = defaultdict(list)
    replay = table(data/"replay.csv")
    items["search"].append(summarize_search("replay",[r for r in replay if r["stage"]!="high"]))
    for tag in ("rise","neutral","plus","flat"):
        folder = root/tag
        steps = sorted(folder.glob("step*.npz"))
        assert all(p.name==f"step{i:04d}.npz" for i,p in enumerate(steps,1))
        cost = table(folder/"cost.csv")[-1]
        audits = table(folder/"audit.csv")
        attempts = table(folder/"attempts.csv")
        geometry = table(folder/"geometry.csv")
        history = table(folder/"history.csv")
        search = table(folder/"screen.csv")
        assert int(cost["step"])==len(steps)==len(history)==len(audits)//2
        assert total(attempts,"corrections")==int(cost["corrections"])
        assert total(attempts,"checks")==len(search)
        assert len(search)==int(cost["calls"])+sum(r["stage"]=="parent" for r in search)
        assert int(cost["attempts"])==len(attempts)
        assert int(cost["retries"])==sum(r["outcome"]=="retry" for r in attempts)
        assert not (tag=="plus" and int(cost["reduced"]))
        if tag in ("neutral","plus"):
            assert not total(audits,"work_S") and bool(total(audits,"work_P"))==(tag=="plus")
        assert len(table(data/f"match-{tag}.csv"))>60
        items["search"].append(summarize_search(tag,search))
        rejected = [r for r in attempts if r["outcome"]=="retry"]
        items["cost"].append(dict(tag=tag,**cost,rejected_cpu=total(rejected,"cpu"),
                  rejected_corrections=int(total(rejected,"corrections")),
                  dt_min_us=1.e6*min(float(r["dt"]) for r in audits),
                  dt_max_us=1.e6*max(float(r["dt"]) for r in audits),
                  final_labels=int(history[-1]["labels"]),
                  final_columns=int(history[-1]["columns"]),
                  bytes=sum(f.stat().st_size for f in folder.glob("*.npz"))))
        for key in (*bounds,"min_C","ratio_age","wall_margin","untouched","error_S","error_P",
                    "gap_S","gap_P","counterflow","defect"):
            select = min if key in ("min_C","wall_margin","untouched") else max
            index = select(range(len(audits)),key=lambda i:abs(float(audits[i][key])))
            a = audits[index]
            v = float(a[key])
            if key in bounds:
                assert 0<=v<bounds[key]
            items["gates"].append(dict(tag=tag,key=key,step=a["step"],stage="end" if index%2 else "mid",
                    us=float(a["time"])*1.e6,value=a[key],wall_row=a["wall_row"] if key=="wall_margin" else ""))
        items["work"].append(dict(tag=tag,**{k:total(audits[1::2],k) for k in
            ("work_S","work_P","friction","radiation","defect")},**{k:audits[-1][k] for k in
            ("spring","fracture","bulk")}))
        paths = {name:sorted(folder.glob(name+"*.npz")) for name in ("step","high","parent","failed","split")}
        items["native"].append(dict(tag=tag,manifest=digest(folder/"manifest.json"),
            initial=digest(folder/"start.npz"),**{name:chain(files) for name,files in paths.items()},
            **{k:digest(folder/(k+".csv")) for k in ("audit","attempts","screen","geometry","history","cost","events")}))
        rows = dict(attempts=attempts,stages=audits,allocations=geometry,
                    decisions=search,events=table(folder/"events.csv"))
        if rejected:
            rows["retries"] = table(folder/"retries.csv")
        for stem,values in rows.items():
            items[stem].extend(dict(tag=tag,**r) for r in values)
    items["search"].append(summarize_search("live",items["decisions"]))
    for label,rows in items.items():
        if label in ("stages","decisions","allocations","attempts"):
            with gzip.GzipFile(filename="",fileobj=(data/(label+".csv.gz")).open("wb"),mode="wb",mtime=0) as f:
                with io.TextIOWrapper(f,encoding="utf8") as text:
                    writer = csv.DictWriter(text,rows[0],lineterminator="\n")
                    writer.writeheader()
                    writer.writerows(rows)
        else:
            save(data/(label+".csv"),rows)


if __name__=="__main__":
    consolidate(Path(sys.argv[1]))
