"""Compare only after the measured solves. Archive data are never initial guesses."""
import csv
from pathlib import Path
import sys

from endpoint import save,check


def rows(path):
    with path.open() as stream:
        for row in csv.DictReader(stream):
            for k,v in row.items():
                try:
                    row[k] = float(v)
                except ValueError:
                    pass
            yield row


def select(records, **keys):
    matches = [r for r in records if all(r[k]==v for k,v in keys.items())]
    assert len(matches)==1,keys
    return matches[0]


def archive(out, folder):
    results = []
    for actual in rows(out/"elastic.csv"):
        cells = int(actual["cells"])
        mesh = ("fine-" if cells==2048 else "base-")+str(cells)
        target = select(rows(folder/(mesh+".csv")),n=actual["n"])
        deltas = []
        for left,right in (("T","T"),("J","J"),("simpson","simpson_defect"),("trapezoid","trap_defect")):
            check(actual[left],target[right])
            deltas.append(abs(actual[left]-target[right]))
        results.append(dict(mesh=mesh,n=actual["n"],T=deltas[0],J=deltas[1],
                            simpson=deltas[2],trap=deltas[3]))
    save(out,"spatial_reference",results)

    for table in ("common","line"):
        matches = []
        for r in rows(out/"fixed.csv"):
            if r["profile"]!="original" or r["path"]!=("common" if table=="common" else "paired"):
                continue
            key = dict(law=r["law"],method="mid" if r["method"]=="M" else "tr",n=r["n"])
            if table=="line":
                key.update(part=r["part"])
            ref = select(rows(folder/(table+".csv")),**key)
            differences = {}
            for k in ("U","age","travel","variation","positive","negative","work","fric","defect"):
                differences[k] = abs(r[k]-ref[k])
                check(r[k],ref[k],1.e-12 if k!="age" else 1.e-10,1.e-9)
            matches.append(dict(**key,**differences))
        print(table,len(matches))
        save(out,table+"_reference",matches)


def verify(out):
    for r in rows(out/"tangent.csv"):
        if r["eps"]==1.e-5:
            assert r["stable"] < 1.e-10+1.e-9*r["scale"]
            assert r["frozen"] > r["stable"]
    for r in rows(out/"quiet.csv"):
        assert r["failed"]==-1 and max(r["travel"],r["local"])<1.e-12
    for r in rows(out/"adaptive.csv"):
        if r["law"]=="signed":
            assert max(r["travel_error"],r["fric_error"],100*r["age_error"]) < r["budget"]
    for r in rows(out/"publication.csv"):
        if r["profile"]=="compatible" and r["mode"]!="stationary":
            projected = select(rows(out/"projected.csv"),cells=128,step=r["step"])
            check(projected["local"],r["local"],1.e-15)
            assert r["local"]>1.e-12
    for r in rows(out/"legs.csv"):
        if r["mode"]=="projection":
            assert abs(r["change"])+abs(r["signed"])+abs(r["absolute"])<1.e-15
            assert r["projected"]<1.e-10
    # Successive physical refinement levels are independent copies of the
    # original growing parent. Apply step doubling to the first interval.
    records = list(rows(out/"coupled.csv"))
    decisions = []
    for method in ("M","TR"):
        for cells in (1024,2048):
            ref = select(rows(out/"turn.csv"),cells=cells,samples=16)
            for n in (1,2,4,8,16):
                def trial(k):
                    return select(records,method=method,cells=cells,n=k)
                full,half = trial(n),trial(2*n)
                # Full trajectory budget. Neither the obstacle work nor the
                # scalar power alone can bound local redistribution errors.
                ratio = max(abs(half[k]-full[k])/max(abs(half[k]),1.e-12)
                            for k in ("travel","fric","work","local","growth"))
                ratio = max(ratio,100*abs(half["age"]-full["age"])/half["age"],
                            abs(half["defect"])/half["fric"])
                assert half["kkt"]<5.e-10 and half["balance"]<1.e-10
                accepted = ratio<1.e-3
                decisions.append(dict(method=method,cells=cells,n=n,indicator=ratio,accepted=int(accepted),
                    **{k+"_error":abs(half[k]/ref[k]-1) for k in ("travel","age","fric","work")}))
                if accepted:
                    break
            assert accepted
    save(out,"doubling",decisions)


if __name__=="__main__":
    out,folder = map(Path,sys.argv[1:3])
    archive(out,folder)
    verify(out)
