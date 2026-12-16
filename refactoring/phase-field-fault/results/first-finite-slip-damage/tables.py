"""Collect compact tables and estimate errors in paired quantities."""
from collections import defaultdict
import csv
from pathlib import Path
import sys


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def compact(value):
    try:
        return f"{float(value):.12g}"
    except ValueError:
        return value


def dump(path,rows):
    with path.open("w") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        for row in rows:
            # Keep the unrounded pair when a difference of large raw
            # reactions is itself comparable to the residual tolerance.
            writer.writerow(row if path.name=="offsets.csv" else {k:compact(v) for k,v in row.items()})


def timing(base):
    grouped = {}
    for line in (base/"progress").read_text().splitlines():
        tag,q,travel,speed,solves,factors,evaluations,z,bound,seconds = line.split()
        grouped[tag] = dict(last_q=q,total_solves=int(solves),total_factors=int(factors),
                            evaluations=int(evaluations),max_z=z,max_bound=bound,total_seconds=float(seconds))
    old = dict(total_solves=0,total_factors=0,evaluations=0,total_seconds=0.)
    for tag,row in grouped.items():
        yield dict(group=tag,seconds=row["total_seconds"]-old["total_seconds"],
                   corrections=row["total_solves"]-old["total_solves"],
                   factors=row["total_factors"]-old["total_factors"],**row)
        old = row


def transfer(n,law,stages):
    """Regress the eight-step endpoint against archived Stage 16A output."""
    prior = Path(__file__).resolve().parent.parent/"first-coupled-damage-increment"
    row, = [r for r in read(prior/"data/paths.csv") if (int(r["nx"]),r["mode"],r["parts"])==(n,law,"8")]
    mid,end = stages[14:16]
    assert float(end["q"])==1/16 and int(end["free"])==int(row["moving"])
    for k,j in [("phase","peak_b"),("f_Pa","f_Pa"),("v_m_s","diagnostic_m_s"),("age_s","age_s"),
                ("travel_m","travel_m"),("local_variation_m","variation_m")]:
        assert abs(float(end[k])/float(row[j])-1)<1.e-8,(k,end[k],row[j])
    assert abs(float(mid["v_m_s"])/float(row["midpoint_m_s"])-1)<1.e-8


def sensitivity(tables):
    """Compare equal clocks first. Report raw changes, without assuming an order."""
    values = defaultdict(dict)
    for r in tables["events"]:
        if r["side"] in ("lo","hi"):
            key = (r["law"],int(r["nx"]),int(r["pre"]),int(r["parts"]))
            name = r["event"]+"_D"
            values[key][name] = values[key].get(name,0.)+float(r["q"])/2
    for r in tables["paired"]:
        if float(r["q"])==3.75:
            key = (r["law"],int(r["nx"]),int(r["pre"]),int(r["parts"]))
            for name in ["dtravel_m","dwork_J_m","dphase","max_dphase","dGamma_J_m","darea_m2",
                         "df_Pa","fixed_travel","fixed_phase","fixed_work","fixed_age","fixed_reaction"]:
                values[key][name] = float(r[name])
    for (law,n,pre,parts),fine in values.items():
        if parts!=128:
            continue
        medium,coarse = (values[law,n,pre,count] for count in (64,32))
        early = values[law,n,2,64]
        other = values[law,24-n,pre,parts]
        for name,v in fine.items():
            change = v-medium[name]
            previous = medium[name]-coarse[name]
            yield dict(nx=n,law=law,quantity=name,fine=v,step64_32=previous,step128_64=change,
                       ratio=abs(previous/change) if change else "",
                       approach=early[name]-medium[name],mesh16_8=(v-other[name])*(1 if n==16 else -1))


def collect(root):
    tables = defaultdict(list)
    for n in [8,16]:
        for law in ["strength","weak"]:
            key = f"{n}-{law}"
            path = root/key
            def add(table,rows):
                for row in rows:
                    tables[table].append(dict(nx=n,law=law,**row))
            add("reference",timing(path))
            for name in ["paired","events","branches","prefix","budget","cuts","normal"]:
                add(name,read(path/f"si-{name}.csv"))
            for name in ["work","errors","tangent","subtraction","stages","offsets","brackets","cost"]:
                source = path/f"driver-{name}.csv"
                if name=="offsets" and not source.exists():
                    continue
                rows = read(source)
                if name=="stages":
                    transfer(n,law,rows)
                if name=="cost":
                    seconds,rss = (root/"brackets"/key/"cost").read_text().split()
                    lines = (root/"brackets"/key/"iterations.csv").read_text().splitlines()
                    assert len(lines)==8
                    rows[0].update(trial_s=seconds,trial_rss_KiB=rss,
                                   trial_solves=sum(int(line.split(",")[2]) for line in lines))
                add(name,rows)
    tables["sensitivity"] = list(sensitivity(tables))
    for name,rows in tables.items():
        dump(root/f"data/{name}.csv",rows)
        print(name,len(rows))


if __name__=="__main__":
    collect(Path(sys.argv[1]))
