"""Empirical sign tests in mm with explicit control sets and propagated errors."""
from collections import defaultdict
import math
import numpy as np
from steering import archive  # install the immutable 19B import path
from chart import table, save
from evolve import key
from reflect import limits

standard = {"3","4","3h"}
extra = {"q","warp+","warp-"}
required = standard|extra


def control(name):
    mesh,guide,beta,*panels = name.split("_")
    if beta!="0":
        return "warp+" if beta=="1" else "warp-"
    return "q" if "q" in panels else mesh


def kind(name):
    return name.split("_")[1]


def sign(values,false,error,valid):
    """The caller supplies one value per independent discretization."""
    if (not valid or not len(values) or not all(math.isfinite(v) for v in [*values,false,error])
            or min(false,error)<0):
        return 0,np.nan
    threshold = 2*(max(values)-min(values)+false+error)
    if min(values)>threshold:
        return 1,threshold
    if max(values)<-threshold:
        return -1,threshold
    return 0,threshold


def verified(row):
    return all(math.isfinite(float(row[k])) and 0<=float(row[k])<limit for k,limit in limits.items())


def contrasts(plus,zero,minus):
    return dict(odd=(plus-minus)/2,common=(plus+minus)/2-zero,
                positive=plus-zero,negative=minus-zero,plus=plus,neutral=zero,minus=minus)


def errors(plus,zero,minus):
    return dict(odd=(plus+minus)/2,common=(plus+minus)/2+zero,
                positive=plus+zero,negative=minus+zero,plus=plus,neutral=zero,minus=minus)


def observations(data,tag):
    def rows(series):
        return table(data/f"{series}-{tag}.csv")
    for r in rows("horizontal"):
        if int(r["us"]) not in (40,44):
            continue
        for k in ("B","F"):
            yield (int(r["side"]),r["us"],k,float(r["height"]),float(r["level"])),(
                float(r[k]),float(r["err_"+k]),bool(int(r["supported"])))
    for r in rows("secant"):
        if (r["us"],r["x"]) in (("40","2.25"),("44","2.4")):
            yield (int(r["side"]),r["us"],"secant",float(r["x"]),.020),(
                float(r["delta"]),float(r["error"]),bool(int(r["supported"])))
    for r in rows("aligned"):
        yield (int(r["side"]),r["tag"],"B",.3,.020),(
            float(r["B"]),float(r["error"])+2.e-8,np.isfinite(float(r["B"])))
    for r in rows("moments"):
        if r["us"] in ("40","44"):
            for k in ("y_mm","normal"):
                yield (int(r["side"]),r["us"],k+"_"+r["field"],0.,0.),(
                    float(r[k]),float(r["error"])+.0032,True)
    # Compare new damage and active motion on exactly the same feet.
    # Keep the slip measure separate from the unweighted normal integral.
    for r in rows("band"):
        if r["us"] in ("40","44") and r["domain"]=="section" and r["measure"] in ("equal","slip"):
            field = "section_"+r["measure"]+"_"+r["field"]
            yield (int(r["side"]),r["us"],field,0.,0.),(
                float(r["y_mm"]),float(r["err_y"])+.0032,float(r["amount_mm2"])>0)


def reduce(data,names):
    controls = {name for name,dose in names}
    obs = {(name,dose):dict(observations(data,key(name,dose))) for name,dose in names}
    pairs = {(name,dose) for name,dose in names if dose>0 and (name,-dose) in obs}
    mirrors = set()
    for path in data.glob("mirror-*.csv"):
        row, = table(path)
        if verified(row):
            mirrors.add((row["left"],row["right"],row["reflection"]))
    records = []
    for name,dose in sorted(pairs):
        tag = key(name,dose)
        n = obs[name,0]
        p,m = obs[name,dose],obs[name,-dose]
        paired = (tag,key(name,-dose),"central") in mirrors
        for index,(zero,err_z,ok_z) in n.items():
            side,reg,field,x,level = index
            if index not in p or index not in m:
                continue
            a,ea,ok_a = p[index]
            b,eb,ok_b = m[index]
            # Neutral flat artifact uses both ends and all available alignments.
            flats = [abs(obs[f,0][(s,reg,field,x,level)][0])
                     for f in controls if kind(f)=="f" for s in (-1,1)
                     if (s,reg,field,x,level) in obs[f,0]]
            false = max(flats) if flats and np.isfinite(flats).all() else np.nan
            valid = all((ok_z,ok_a,ok_b,paired))
            values,err = contrasts(a,zero,b),errors(ea,err_z,eb)
            record = dict(geometry=name,bend=kind(name),control=control(name),dose=dose,side=side,
                          reg=reg,field=field,x=x,level=level,valid=int(valid),false=false,**values,
                          **{"err_"+k:v for k,v in err.items()})
            if field=="secant":
                angles = [math.degrees(math.atan(v/(62.5*(x-2)))) for v in (a,zero,b)]
                record.update({"angle_"+k:v for k,v in contrasts(*angles).items()})
            records.append(record)
    return records


def responses(records):
    index = {}
    for r in records:
        item = (r["control"],r["dose"],r["side"],r["reg"],r["field"],r["x"],r["level"])
        if (r["bend"],item) in index:
            raise ValueError(("Repeated comparison",r["bend"],item))
        index[r["bend"],item] = r
    for (bend,item),r in index.items():
        for q in ("odd","common","positive","negative","plus","neutral","minus"):
            base = {k:r[k] for k in ("control","dose","side","reg","field","x","level")}
            yield dict(**base,bend=bend,quantity=q,value=r[q],error=r["err_"+q],
                       false=r["false"],valid=r["valid"])
            if bend=="p" and ("f",item) in index:
                f = index["f",item]
                yield dict(**base,bend="p-f",quantity=q,value=r[q]-f[q],
                           error=r["err_"+q]+f["err_"+q],false=r["false"],valid=r["valid"]*f["valid"])


def aggregate(records):
    groups = defaultdict(list)
    keys = ("bend","dose","side","reg","field","x","level","quantity")
    for r in responses(records):
        groups[tuple(r[k] for k in keys)].append(r)
    for key,rows in sorted(groups.items()):
        flags = {r["control"] for r in rows}
        values = [r["value"] for r in rows]
        valid = (all(r["valid"] for r in rows) and len(flags)==len(rows)
                 and all(np.isfinite([r["error"],r["value"],r["false"]]).all() for r in rows))
        maximum = max(r["error"] for r in rows)
        false = max(r["false"] for r in rows)
        orientation,limit = sign(values,false,maximum,valid)
        yield dict(**dict(zip(keys,key)),controls="|".join(sorted(flags)),supported=int(valid),
                   minimum=min(values),maximum=max(values),spread=max(values)-min(values),
                   false=false,error=maximum,threshold=limit,empirical=orientation,
                   main=orientation if standard<=flags else 0,
                   full=orientation if required<=flags else 0)


def tests():
    assert sign([.5,.6],.05,.05,True)[0]==1
    assert sign([-.5,-.6],.05,.05,True)[0]==-1
    for args in [([.5,.6],.1,.1,True),([.5,.75],0.,0.,True),
                 ([.5,-.1],0.,0.,True),([np.nan],0.,0.,True),([.5],0.,0.,False),
                 ([.5],np.nan,0.,True),([.5],0.,np.inf,True),([],0.,0.,True)]:
        assert sign(*args)[0]==0
    assert contrasts(3,1,-1)["common"]==0 and contrasts(3,1,-1)["odd"]==2
    assert errors(1,2,3)["negative"]==5
    assert not verified({k:v for k,v in limits.items()})
    assert verified({k:0 for k in limits})
    print("sign, strict equality, dispersion, missing support, mirror and propagation tests pass")


if __name__=="__main__":
    tests()
