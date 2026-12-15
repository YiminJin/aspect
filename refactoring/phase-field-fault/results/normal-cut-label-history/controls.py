"""Audit each real Simulator attempt, including the failed warm starts."""
from pathlib import Path
import sys
import re
import numpy as np

here=Path(__file__).resolve().parent
archive=here.parent/"normal-cut-signed-work"
sys.path.insert(0,str(archive))
import evidence as old
from audit import read,cell_data,table,peak,Trial
import checks
import reference as r


def replay(w,cache):
    y=w/"replay"
    # Material transfer discrepancy at fixed recorded incoming ages.
    from trajectory import history
    history(y/"t55-32",[])
    labels=w/"measure/labels_comparison.csv"
    assert labels.read_bytes()==(archive/"labels_comparison.csv").read_bytes()
    rows=[]
    for f in sorted(y.glob("*/cost")):
        case=f.parent
        old_case=cache/case.name
        if old_case.exists():
            files=[p for p in case.glob("*.txt") if p.name!="time.txt"]
            for p in files:
                assert p.read_bytes()==(old_case/p.name).read_bytes(),p
        else:
            files=[]
        rows.append(dict(case=case.name,accepted=len(old.accepted(case)),files_equal=len(files)))
    table(w/"measure/replay.csv",rows)
    # The unmodified archive includes the two last accepted parents.
    import gzip
    for label in ("t55-8","t110-8"):
        data=b"".join(("# "+f.name+"\n").encode()+f.read_bytes()
                      for f in sorted((y/label).glob("*-4-*.txt")))
        assert data==gzip.open(archive/(label+".txt.gz"),"rb").read()
    import csv
    with gzip.open(archive/"profiles.csv.gz","rt") as stream:
        rows=[[float(row[k]) for k in ("x","rate","traction","age")]
              for row in csv.DictReader(stream) if row["case"]=="t55-32"]
    for step,target in enumerate(np.array(rows).reshape(32,48,4),1):
        columns=read(y/"t55-32","columns",step)
        instant=read(y/"t55-32","instant",step)
        actual=np.column_stack([columns[:,0],columns[:,5],columns[:,7],instant[:,0]])
        np.testing.assert_allclose(actual,target,rtol=5.e-15,atol=2.e-15)


def costs(w):
    scope={}
    # Use the existing parser's direct factorization and per-rank timings.
    src=(old.prior/"checks.py").read_text().split("def work(")[0]
    src=src.replace("elif status==124:",'''elif "Nonfinite local balance" in log:
        reason="nonfinite"
    elif "Local rate disagrees" in log:
        reason="local"
    elif "Incompatible prescribed net velocity flux" in log:
        reason="flux"
    elif "Cold start requires" in log:
        reason="walls"
    elif "restore_continuity" in log and "prescribed_row_tolerance" in log:
        reason="projection"
    elif status==124:''')
    src=src.replace("assert (len(history)>0)==(status==0)","assert status!=0 or len(history)>0")
    exec(src,scope)
    cases,runs,projection,checksums=[],[],[],[]
    for build in ("replay","experiment"):
        for file in sorted((w/build).glob("*/cost")):
            case=file.parent
            log=(case/"run.log").read_text(errors="replace")
            summary=scope["cost"](case)
            rule="station" if (case/"own").exists() else "polynomial"
            summary.update(build=build,rule=rule)
            cases.append(summary)
            details=dict(summary)
            if details["status"]=="nonfinite":
                details["status"]="local"
            events=list(old.attempts(case,details))
            if not events:
                assert summary["status"] in ("walls","flux")
                events=[dict(step=1,outcome=summary["status"])]
            for row in events:
                if summary["status"]=="nonfinite":
                    row["outcome"]="nonfinite"
                runs.append(dict({"build":build,"case":case.name,"rule":rule},**row))
            if build=="replay":
                continue
            path=case/"projection.txt"
            if path.exists():
                records=np.loadtxt(path,ndmin=2)
                before=log.split("Midpoint continuity before projection:")[1:]
                assert len(before)==len(records)
                for (t,gauge,gauge_value,withheld,norm,scale),part in zip(records,before):
                    match=re.search(r"final condensed free residual ([^,]+), residual polishes (\d+)",part)
                    rel,polish=match.groups()
                    projection.append(dict(case=case.name,time=t,gauge=int(gauge),value=gauge_value,
                                           gauge_row_m2=withheld,all_m2=norm,free_m2=scale,
                                           rel=rel,polishes=polish,final_mixed=float(rel)*scale,
                                           passed=int(float(rel)<=8.e-13)))
                    if not case.name.startswith("warm"):
                        assert norm==scale==float(rel)==0
            if summary["status"] in ("accepted","local","projection"):
                assert (case/"local.txt").exists(),case
            if (case/"local.txt").exists():
                local=np.loadtxt(case/"local.txt",ndmin=2)
                ranks=summary["ranks"]
                count=sum(e["outcome"] in ("accepted","discarded","local") for e in events)
                assert local.shape==(count,2+ranks),(case,local.shape,count,ranks)
                n,q=summary["n"],summary["order"]
                assert np.all(local[:,2:]>0) and np.all(local[:,2:].sum(axis=1)==3*n*n*q//2)
                collocated=np.loadtxt(case/"collocated.txt",ndmin=2)
                assert np.all(collocated[:,1]==3*n*q//4)
                checksums.append(dict(case=case.name,ranks=ranks,recoveries=count,
                                      points=int(sum(local[0,2:])),min_owned=int(local[:,2:].min()),
                                      local_per_s=max(local[:,1]),load_m=max(collocated[:,2]),
                                      capacity_m_Pa=max(collocated[:,3]),endpoint_m=max(collocated[:,4])))
                assert (summary["status"]=="local")==(max(local[:,1])>=1.e-14)
    out=w/"measure"
    table(out/"cost.csv",cases)
    keys=dict.fromkeys([k for row in runs for k in row],"")
    table(out/"attempts.csv",[{**keys,**row} for row in runs])
    table(out/"initialization.csv",projection)
    table(out/"local.csv",checksums)
    expected={"weight":"work","force":"work","redistribute":"local","bad-check":"nonfinite",
              "split-negative":"local","flux":"flux","lift":"walls","warm55":"projection",
              "warm110":"projection","t55-8":"projection","t110-8":"projection"}
    for row in cases:
        name=row["case"]
        assert row["status"]==expected.get(name,"accepted"),row
        if row["status"]=="projection":
            assert row["accepted"]==4
        if row["status"]=="accepted":
            assert row["rejected"]==int("retry" in name),row
    return cases


def publication(root,out):
    records=[]
    for a,b,steps in [("slow","retry",[1]),("strong-clean","strong-retry",[1]),
                      ("history","restart",[2]),("history","repartition",[2]),("slow","split",[1])]:
        left,right=root/a,root/b
        for step in steps:
            pairs=list(old.compare(left,right,step))
            def inventory(c):
                data=np.loadtxt(c/f"inventory-{step}.txt",dtype=np.longdouble)
                return data[:,1]+data[:,2]
            u,v=inventory(left),inventory(right)
            diff=abs(u-v)
            ratio=diff/(1.e-10+1.e-9*abs(u))
            j=np.argmax(ratio)
            pairs.append(dict(first=a,second=b,step=step,field="station_inventory",identical=int(np.array_equal(u,v)),
                              absolute=peak(diff),outside=sum(ratio>1),gate_ratio=peak(ratio),worst_index=j,old=u[j],new=v[j]))
            if b in ("retry","strong-retry","restart"):
                assert all(row["identical"] for row in pairs)
                for path in (f"inventory-{step}.txt",f"native-{step}-0.txt",f"sections-{step}-0.txt"):
                    assert (left/path).read_bytes()==(right/path).read_bytes()
            assert all(row["outside"]==0 for row in pairs if row["field"]!="trailing")
            records.extend(pairs)
    table(out/"publication.csv",records)
    table(out/"tangent.csv",[row for name in ("fd","fd55") for row in checks.tangent(root/name)])
    for name,full in (("retry","history"),("strong-retry","fd")):
        assert (root/name/"work.txt").read_text().splitlines()[0]==(root/full/"work.txt").read_text().splitlines()[0]
    coverage=[]
    for name in ("split","split-negative"):
        owners=np.zeros(48)
        for path in (root/name).glob("native-1-*.txt"):
            samples=np.loadtxt(path)
            owners[np.unique(samples[samples[:,7]>0,0]).astype(int)]+=1
        assert np.min(owners)>0 and sum(owners>1)>0
        contributions=np.loadtxt(root/name/"local.txt",ndmin=2)[0,2:]
        coverage.append(dict(case=name,cuts=len(owners),formed_splits=int(sum(owners>1)),
                             points_by_rank=" ".join(str(int(i)) for i in contributions)))
    table(out/"coverage.csv",coverage)


def paired(w,cache):
    """First step, collocation and every previously interrupted continuation."""
    import csv
    root=w/"experiment"
    out=w/"measure"
    for load in [55,110]:
        for path in (w/"replay"/f"t{load}-8").glob("*.txt"):
            if path.name!="time.txt":
                assert path.read_bytes()==(root/f"warm{load}"/path.name).read_bytes()
    rows=[]
    for a,b,steps in [("warm55","poly55-8",4),("warm110","poly110-8",4),
                      ("poly-match","own-match",4),("poly55-8","own55-8",1),
                      ("poly110-8","own110-8",1),("poly55-32","own55-32",1),
                      ("poly110-32","own110-32",1),("poly110-8","parallel",8),
                      ("poly110-32","parallel32",32)]:
        for i in range(1,steps+1):
            rows.extend(old.compare(root/a,root/b,i))
    table(out/"comparison.csv",rows)
    # Changing the projection guess is a sensitivity experiment. Compare
    # those starts separately with the condensed physical reference.
    for row in rows:
        if row["field"]!="trailing" and not row["first"].startswith("warm"):
            assert row["outside"]==0,row
    mapping={"fine110":"parallel32","fine55":"poly55-64","finer110":"poly110-64",
             "labels110-8":"l110-512-long","labels55-1":"l55-64-long",
             "p110-1":"l110-64","p110-8":"l110-512","p55-1":"l55-64",
             "parallel110":"parallel","q55-8":"poly-q8","t110-32":"poly110-32",
             "t110-8":"poly110-8","t55-8":"poly55-8"}
    with (archive/"projection.csv").open() as file:
        failed=list(csv.DictReader(file))
    assert len(failed)==len(mapping)==13
    rows=[]
    for row in failed:
        name=mapping[row["case"]]
        states=old.accepted(root/name)
        dt=states[0,2]
        assert states[-1,1]==.5 and np.all(states[:,1]==dt*np.arange(1,len(states)+1))
        assert float(row["failed_time"]) in states[:,1]
        parent=cache/row["case"]
        errors={}
        if parent.is_dir():
            # A direct reference build may not have the earlier run cache.
            for state in old.accepted(parent):
                i=int(state[0])
                assert state[1]==states[i-1,1]
                for key,field,index in (("rate_m_s","columns",5),("reaction_Pa","columns",7),
                                        ("age_s","ages",None),("station_rate_m_s","stations",5)):
                    a,b=[old.values(folder,field,i,16) for folder in (parent,root/name)]
                    delta=abs(a-b)
                    errors[key]=max(errors.get(key,0.),peak(delta if index is None else delta[:,index]))
        rows.append(dict(original=row["case"],cold=name,old_failure_s=row["failed_time"],
                         dt=dt,accepted=len(states),last=states[-1,1],worst_norm=max(states[:,4]),**errors))
    keys=dict.fromkeys([k for row in rows for k in row],"")
    table(out/"completed.csv",[{**keys,**row} for row in rows])


if __name__=="__main__":
    w=Path(sys.argv[1])
    replay(w,Path(sys.argv[2]))
    costs(w)
    publication(w/"experiment",w/"measure")
    paired(w,Path(sys.argv[2]))
