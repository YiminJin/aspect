"""Totals by solver and interval, with brackets, failed attempts and audits kept visible."""
from collections import defaultdict

from campaign import native_blocks, failed_match
from clocks import summary
from hold_fe import read, write, wide


def costs(output,paths,preparation):
    rows = {r["path"]:r for r in read(output/"blocks.csv")}
    groups = {"failed-native-match":[failed_match],
              "native-ramp":[p for p in native_blocks() if "/ramp" in p],
              "native-free-ramp":[p for p in native_blocks() if "/free-" in p]}
    groups.update({name+"-loading":labels for name,labels in preparation.items()})
    groups.update({name+"-hold":labels for name,labels in paths.items()})
    known = {k for blocks in groups.values() for k in blocks}
    for path in rows:
        if path not in known:
            group = "failed-prefixes" if int(rows[path]["failed"]) else path.split("/")[0]
            groups.setdefault(group,[]).append(path)
    assert sum(map(len,groups.values()))==len(rows)
    totals = []
    for name,blocks in groups.items():
        records = [rows[p] for p in blocks]
        if not records:
            continue
        if name.endswith(("-hold","-loading")) or name=="native-ramp":
            for a,b in zip(records,records[1:]):
                assert a["end"]==b["start"],(a["path"],b["path"])
        def values(key):
            return [wide(r[key]) for r in records if r.get(key)]
        item = dict(name=name,blocks=len(records),start=min(values("start")),end=max(values("end")),
                    min_dt=min(values("min_dt")),max_dt=max(values("max_dt")),KiB=max(values("KiB")))
        for key in ("steps","pairs","factors","rejected","failed","formations","corrections","margin_failures"):
            if values(key):
                item[key] = int(sum(values(key)))
        for key in ("elapsed","audit","cpu"):
            if values(key):
                item[key] = sum(values(key))
        for key in records[0]:
            if key.startswith(("max_","match_","least_")) and values(key):
                item[key] = (min if key.startswith("least_") else max)(values(key))
        totals.append(item)
    write(output/"costs.csv",totals)


def accuracy(location,tests,output):
    groups = defaultdict(list)
    for name,left,right,_ in tests:
        tag = left.split("/")[0]
        if tag!=right.split("/")[0]:
            groups[tag].extend(read(location/"comparisons"/(name+".csv.gz")))
    rows = []
    for grid,samples in groups.items():
        for label,key,value in (("all",None,None),("internal","left_stage","0"),
                                ("endpoint","left_stage","1"),("smooth","smooth","1"),
                                ("switch","smooth","0")):
            data = [r for r in samples if key is None or r[key]==value]
            if data:
                rows.append(dict(grid=grid,part=label,**summary(data)))
    write(output/"paired.csv",rows)


def decisions(output):
    rows = []
    groups = defaultdict(list)
    for r in read(output/"travel_tests.csv"):
        key = (r["left"].split("/")[0],r["origin"],r["level"],r["side"])
        groups[key].append(r)
    for (name,origin,level,side),items in groups.items():
        worst = max(items,key=lambda r:wide(r["ratio"]))
        row = dict(grid=name,origin=origin,level=level,side=side,ratio=worst["ratio"],
                   key=worst["key"],time=worst["time"],max_gap=max(wide(r["max_gap"]) for r in items))
        for k in ("common","samples","mismatches","times"):
            row[k] = sum(int(r[k]) for r in items)
        rows.append(row)
    write(output/"classifications.csv",rows)
