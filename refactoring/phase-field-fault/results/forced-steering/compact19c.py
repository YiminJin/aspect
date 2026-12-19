"""Collect verified signed histories and retained controls without editing archives."""
from collections import defaultdict
from pathlib import Path
import csv
import gzip
import io
import json
import sys
import numpy as np
from steering import archive, here
from parents import digest, generated, source
from post import products, observers, series, check_report
from reflect import limits
from decisions import aggregate, reduce, verified
from chart import table, save, ell
from summary19 import chain, cost, physical
from evolve import key
from verify19c import bounds
from history19c import History
from balance19c import recover

large = {"vertical","horizontal","band","feet","stations","rows","drive","responses","decisions"}


def output(dest,label,records):
    if label in large:
        with (dest/(label+".csv.gz")).open("wb") as stream:
            with gzip.GzipFile(filename="",fileobj=stream,mode="wb",compresslevel=5,mtime=0) as zipped:
                with io.TextIOWrapper(zipped,encoding="utf8") as text:
                    writer = csv.DictWriter(text,records[0],lineterminator="\n")
                    writer.writeheader()
                    writer.writerows(records)
    else:
        save(dest/(label+".csv"),records)


def read(dest,series):
    if series in large:
        with gzip.open(dest/(series+".csv.gz"),"rt") as text:
            return list(csv.DictReader(text))
    return table(dest/(series+".csv"))


def clocks(h):
    """Locate motion on original and newly clocked material labels separately."""
    o = h.o
    old = h.start.theta>0
    # The physical area weights contain J. Undo it and use the slip measure.
    weights = o.w/o.metric.J**2
    for us in (32,40,44):
        if us>h.times[-1]+1.e-9:
            continue
        s = h.sample(us)
        live = s.theta>0
        assert np.all(live[old]) and np.array_equal(s.birth[old],h.start.birth[old])
        active = live & ~old
        assert np.all(s.birth[active]>=h.start.time)
        d = o.N@s.d
        gain = o.N@(s.d-h.start.d)
        A = recover(h.solver,s)["A"]
        motion = s.local-h.start.local
        assert np.all(motion>=0) and np.all(motion[d==0]==0)
        assert np.all(A[~live[o.station]]==0)
        for side in (-1,1):
            for label,group in (("old",old),("new",active)):
                keep = (side*o.x.x>0)&group
                if not np.any(keep):
                    continue
                points = keep[o.station]
                w = weights*points
                slip = o.ds[keep]@s.slip[keep]
                assert abs(w@A-slip)<1.e-15
                amount = w@motion
                def center(v):
                    mass = w@v
                    return 1.e3*(w@(v*o.metric.y))/mass if mass>0 else np.nan
                yield dict(name=h.tag,side=side,us=us,clock=label,labels=sum(keep),
                           first=min(abs(o.x.x[keep]))/ell,last=max(abs(o.x.x[keep]))/ell,
                           peak_d=max(d[points]),peak_slip_um=max(abs(s.slip[keep]))*1.e6,
                           slip_mm2=slip*1.e6,absolute_mm2=(w@abs(A))*1.e6,
                           gain_y_mm=center(gain),motion_y_mm=center(motion),
                           motion_mm2=amount*1.e6,
                           inside=(w@(motion*(d>=.020)))/amount if amount>0 else np.nan)


def collect(root,dest):
    data = root/"data"
    paths = sorted(data.glob("checked-*.json"))
    cert = defaultdict(list)
    names = []
    for path in paths:
        tag = path.stem.removeprefix("checked-")
        name,signed = tag.split("@")
        dose = int(signed)
        names.append((name,dose))
        stop = (root/"work"/tag/"failed.npz").exists()
        reports = products(data,name,dose,stop)
        files = reports+[here/(s+".py") for s in observers]
        check_report(path,files)
        if dose or name=="3_f_0_split":
            folder = root/"work"/tag
            record, = table(data/f"native-{tag}.csv")
            assert int(record["stop"])==int(stop)
            assert digest(folder/"audit.csv")==record["audit"]
            assert record["native"]==chain(sorted(folder.glob("step*.npz")))
            assert record["manifest"]==digest(root/"manifests"/(tag+".json"))
            gate, = table(data/f"gates-{tag}.csv")
            assert all(float(gate[k])<v for k,v in bounds.items())
            assert float(gate["wall_margin"])>0 and float(gate["ratio_age"])<=.43
            if dose:
                entries = table(data/f"release-{tag}.csv")
                assert len(entries)==len(table(folder/"events.csv"))
            if (folder/"retries.csv").exists():
                for r in table(folder/"retries.csv"):
                    cert["retries"].append(dict(name=tag,**r))
        if not dose:
            folder = source(root,name)
            prior = json.loads((root/"parent"/(name+".json")).read_text())
            assert all(prior[k]==v for k,v in archive.hashes(folder).items())
            cert["parents"].append(prior)
            if name in generated:
                cert["neutral_cost"].append(cost(folder))
                cert["neutral_checks"].append(physical(folder))
        for file in reports:
            label = file.name.split("-")[0]
            if label not in large:
                cert[label].extend(table(file))
    # No partially written branch may be mistaken for a completed case.
    actual = {p.name for p in (root/"work").iterdir() if p.is_dir()}
    assert actual=={key(n,d) for n,d in names if d}|{key("3_f_0_split",0)}
    for p in sorted(data.glob("mirror-*.csv")):
        row, = table(p)
        assert verified(row),p
        for tag in (row["left"],row["right"]):
            n, = [n for n in cert["native"] if n["name"]==tag]
            assert int(row["stages"])==2*(int(n["steps"])+1)
        cert["mirrors"].append(row)
    manifests = {r["name"]:json.loads((root/"manifests"/(r["name"]+".json")).read_text())
                 for r in cert["native"]}
    (dest/"manifests.json").write_text(json.dumps(manifests,sort_keys=True,indent=2)+"\n")
    cert["restart"] = table(data/"restart.csv")
    cert["cycle"] = [r for p in sorted(data.glob("cycle-*.csv")) for r in table(p)]
    cert["pilot"] = [dict(name=key("3_f_0_split",d),**r) for d in (2,-2)
                     for r in table(root/"work"/key("3_f_0_split",d)/"cost.csv")
                     if abs(float(r["time"])*1.e6-32)<1.e-9 or abs(float(r["time"])*1.e6-34)<1.e-9
                     or abs(float(r["time"])*1.e6-30)<1.e-9]
    for label,rows in cert.items():
        if rows:
            output(dest,label,rows)
    for label in sorted(large & set(series)):
        rows = [r for name,dose in names for r in table(data/f"{label}-{key(name,dose)}.csv")]
        output(dest,label,rows)
        del rows
    output(dest,"clocks",[r for name,dose in names for r in clocks(History(root,name,dose))])
    pairs = reduce(data,names)
    output(dest,"responses",list(aggregate(pairs)))
    for row in pairs:
        for k in ("odd","common","positive","negative","plus","neutral","minus"):
            row.setdefault("angle_"+k,"")
    output(dest,"decisions",pairs)
    print(len(names),len(pairs),"certified histories and comparison rows")


if __name__=="__main__":
    collect(Path(sys.argv[1]),here/"data")
