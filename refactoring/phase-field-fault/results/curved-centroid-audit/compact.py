"""Compact archived and current diagnostics without modifying the inputs."""
from pathlib import Path
import sys
import numpy as np

from archive import archived,jobs,save,table,previous
from records19b2 import opposite
from decide import tags
from drive import markers

names = archived+list(jobs.values())


def rounded(rows):
    for r in rows:
        out = {}
        for key,v in r.items():
            try:
                out[key] = format(float(v),".11g") if key not in ("name","tag") else v
            except ValueError:
                out[key] = v
        yield out


def maximum(rows,key):
    return max(abs(float(r[key])) for r in rows if r[key]!="")


def data(root,name,key):
    return table(root/"data"/(key+"-"+name+".csv"))


def work(root,out):
    results = []
    for name in ["3_p_0",*jobs.values()]:
        rows = data(root,name,"ramp")
        worst = max(rows,key=lambda r:abs(float(r["old_gap"])))
        before = next(r for r in rows if abs(float(r["us"])-.875)<1.e-9)
        results.append(dict(name=name,steps=len(rows),at875=before["old_gap"],
                            correction875=before["omitted"],new875=before["gap"],
                            old_peak=worst["old_gap"],us=worst["us"],
                            **{k:maximum(rows,k) for k in ("gap","alternative","additivity","action","omitted")}))
    save(out/"work.csv",results)


def paired_drive(root,out):
    split,trace,checks,weak = [],[],[],[]
    for n in names:
        records = data(root,n,"drive")
        balance = data(root,n,"balance")
        sums = ("W","shear","normal","resistance")
        err = max(abs(float(r["delta"])-sum(float(r[k]) for k in sums)) for r in records)
        assert err<1.e-12
        paired = [r for r in records if float(r["z"])<=.75]
        supported = [r for r in paired if min(float(r[k]) for k in ("live_l","live_u"))>.999999]
        lower = min(float(r["E_l"]) for r in supported)
        upper = min(float(r["E_u"]) for r in supported)
        assert min(upper,lower)>0 and min(float(r["f_MPa"]) for r in supported)>0
        if "_f_" not in n:
            sign = 1 if "_p_" in n else -1
            # All probes lie at |ξ| below the inflection at 2.75 ℓ.
            assert all(sign*int(r["side"])*float(r["resistance"])>0 for r in supported)
        def lookup(row):
            return tuple(row[k] for k in ("side","end_us","stage","x","z","mode"))
        # The physical mirror reverses β too. Compare components separately.
        other = {lookup(r):r for r in data(root,opposite(n),"drive")}
        reflection = swap = 0.
        for r in records:
            mirror = other[lookup(r)]
            reflection = max(reflection,*[abs(float(r[k])+float(mirror[k])) for k in (*sums,"delta")])
            swap = max(swap,abs(float(r["lower"])-float(mirror["upper"])))
        checks.append(dict(name=n,stages=len(balance),identity=err,mirror=reflection,swap=swap,
                           probes=len(paired),supported=len(supported),min_E_MPa=min(upper,lower),
                           min_moving=min(float(r[k]) for r in paired for k in ("moving_l","moving_u")),
                           **{k:maximum(balance,k) for k in ("ratio","row_error_tol","err_Z","err_A")},
                           min_bound=min(float(r["min_bound"]) for r in balance)))
        for r in records:
            if r["side"]=="1" and r["mode"]=="mean" and r["z"]=="0.5" and (
                r["end_us"]=="40" and r["stage"]=="e" or r["x"]=="2.25" and n in ("3_p_0","4_p_0")):
                split.append(r)
            if n in ("3_p_0","4_p_0") and r["side"]=="1" and r["stage"]=="e" and (
                r["end_us"]=="40" or r["x"]=="2.25" and r["end_us"] in ("34","44")):
                trace.append(r)
        if n=="3_p_0":
            weak.extend(r for r in data(root,n,"rows") if r["side"]=="1" and r["end_us"]=="40")
    save(out/"drive.csv",list(rounded(split)))
    save(out/"probes.csv",list(rounded(trace)))
    save(out/"balance.csv",checks)
    save(out/"weak_rows.csv",weak)


def localization(root,out):
    parts,feet,profiles,matched,tracking,bands,checks = [],[],[],[],[],[],[]
    for n in names:
        rows = data(root,n,"parts")
        parts.extend(r for r in rows if r["tag"] in tags or "_f_" not in n)
        full = {(r["side"],r["tag"]):r for r in rows}
        feet_rows = data(root,n,"feet")
        feet.extend(r for r in feet_rows if (r["tag"] in tags and r["where"] in ("exact","nearest")) or
                    (n in ("3_p_0","4_p_0") and r["side"]=="1"))
        stations = data(root,n,"station")
        band = data(root,n,"band")
        def key(r):
            return r["side"],r["tag"],r["x"],r["where"]
        markers_by_foot = {key(r):r for r in feet_rows if r["where"]!="exact"}
        offsets = {(key(r),r["measure"],r["field"]):r for r in stations}
        samples = []
        for identity,r in markers_by_foot.items():
            side,tag,x,where = identity
            if tag=="u70":
                continue
            for measure in ("equal","area","slip"):
                record = dict(name=n,side=side,tag=tag,x=x,where=where,xi=r["xi"],measure=measure,
                              width=r["width"],center=r["center"],low=r["low"],high=r["high"])
                for field in ("D","A","motion","net"):
                    s = offsets[identity,measure,field]
                    record[field+"_mm"] = s["z_mm"]
                    record[field+"_mass_mm"] = s["mm"]
                    assert float(s["mm"])>0
                    value = float(s["z_mm"])
                    record[field+"_width"] = value/float(r["width"]) if r["width"] else ""
                if measure=="equal":
                    assert abs(float(r["normal"])-float(record["D_mm"]))<1.e-7
                    samples.append(record)
                if where=="outward" and ((n in ("3_p_0","4_p_0") and side=="1") or
                                         (measure=="equal" and tag in tags)):
                    profiles.append(record)
        resolved = [r for r in samples if r["width"]]
        outside = [r for r in resolved if any(not float(r["low"])<=float(r[k+"_mm"])<=float(r["high"])
                   for k in ("D","A","motion"))]
        def observer_error(domain):
            key0 = "physical_y" if domain=="section" else "y_mm"
            return max(abs(float(r["y_mm"])-float(full[r["side"],r["tag"]][key0]))
                       for r in band if r["domain"]==domain and r["measure"]=="area" and r["field"]=="D")
        summary = dict(name=n,samples=len(samples),resolved=len(resolved),outside=len(outside),
                       D_width=maximum(resolved,"D_width"),A_width=maximum(resolved,"A_width"),
                       motion_width=maximum(resolved,"motion_width"),slip_error=maximum(band,"slip_error"),
                       max_dz=maximum(stations,"err_z_mm"),band_dz=maximum(band,"err_z_mm"),
                       clip_B=observer_error("B"),clip_full=observer_error("section"),
                       refined="",interpolation="",integration="")
        if "_f_" not in n:
            estimate = data(root,n,"clipped")
            tracking.extend(data(root,n,"track"))
            refined = []
            for r in estimate:
                if r["field"]!="D":
                    continue
                ref = full[r["side"],r["tag"]]
                if r["domain"]=="section" and r["measure"]=="equal":
                    refined.append(abs(float(r["z_mm"])-float(ref["normal"])))
                if r["domain"]=="B" and r["measure"]=="area":
                    refined.append(abs(float(r["y_mm"])-float(ref["y_mm"])))
            summary.update(refined=max(refined),
                           interpolation=max(maximum(estimate,k) for k in ("interpolation_z_mm","interpolation_y_mm")),
                           integration=max(maximum(estimate,k) for k in ("integration_z_mm","integration_y_mm")))
            assert max(refined)<1.e-5
            matched.extend(r for r in estimate if r["side"]=="1")
        checks.append(summary)
        if n in ("3_p_0","4_p_0"):
            bands.extend(r for r in band if r["side"]=="1")
    for label,rows in (("parts",parts),("feet",feet),("station",profiles),("clipped",matched),
                       ("tracking",tracking),("native_band",bands),("support",checks)):
        save(out/(label+".csv"),list(rounded(rows)))


if __name__=="__main__":
    root = Path(sys.argv[1])
    out = root/"review"
    work(root,out)
    paired_drive(root,out)
    localization(root,out)
