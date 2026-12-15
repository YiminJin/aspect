"""Read every execution attempt, including failed continuations and retries."""
from pathlib import Path
import re
import mpmath as mp
import sys
import numpy as np

here=Path(__file__).resolve().parent
prior=here.parent/"nonuniform-normal-cuts"
sys.path.insert(0,str(prior))
import checks
from audit import Trial, read, cell_data, peak, table
from damage import metrics, damage


def accepted(path):
    file=path/"accepted.txt"
    return np.loadtxt(file,ndmin=2) if file.exists() else np.empty((0,11))


def cost_reader():
    # Extend Stage 12's parser for the injected local error and partial paths.
    scope={}
    code=(prior/"checks.py").read_text().split("def work(")[0]
    code=code.replace("elif status==124:",'''elif "MPI_ERR_TRUNCATE" in log:
        reason = "MPI reduction"
    elif "Local rate disagrees" in log:
        reason = "local"
    elif "restore_continuity" in log and "prescribed_row_tolerance" in log:
        reason = "continuity projection"
    elif status==124:''')
    code=code.replace("assert (len(history)>0)==(status==0)","assert status!=0 or len(history)>0")
    exec(code,scope)
    return scope["cost"]


def attempts(case,summary):
    parts=re.split(r"\*\*\* Timestep (\d+):  t=(\S+) seconds, dt=(\S+) seconds",
                   (case/"run.log").read_text(errors="replace"))[1:]
    works=iter(checks.work(case))
    high=case/"precision.txt"
    extended=iter(high.read_text().splitlines() if high.exists() else [])
    published=iter(accepted(case))
    for k,t,dt,log in zip(*[iter(parts)]*4):
        if k=="0":
            continue
        discarded="Repeating the current time step" in log
        outcome=("discarded" if discarded else "accepted" if log!=parts[-1] else summary["status"])
        iters=re.findall(r"Midpoint iteration (\d+), mechanics ([^,]+)",log)
        residuals=re.findall(r"final condensed free residual ([^,]+)",log)
        row=dict(step=int(k),time_s=t,dt_s=dt,outcome=outcome,
                 corrections=int(iters[-1][0]) if iters else 0,
                 last_norm=iters[-1][1] if iters else "",solves=len(residuals),
                 last_linear=residuals[-1] if residuals else "",
                 polishes=sum(map(int,re.findall(r"residual polishes (\d+)",log))))
        if outcome=="accepted":
            a=next(published)
            np.testing.assert_allclose(a[:3],[int(k),float(t),float(dt)],rtol=5.e-6)
            assert a[4]<summary["tolerance"] and a[5]==0
        if outcome in ("accepted","discarded","work","local"):
            work=next(works)
            assert work["passed"]==(outcome!="work")
            row.update(work)
            if high.exists():
                _,_,count,bulk,line,absolute,cast,legacy,legacy_line,defect=next(extended).split()
                # Recover 113 bits before casting. A decimal rounded directly
                # to binary64 can break an exact halfway tie in the wrong direction.
                with mp.workprec(113):
                    assert float(mp.mpf(bulk))==work["area_J_m"]
                    assert float(mp.mpf(line))==work["line_J_m"]
                row.update(wide_returns=count,wide_defect=defect,absolute=absolute,
                           cast_only=cast,old_bulk=legacy,old_line=legacy_line)
        yield row
    assert next(published,None) is None and next(works,None) is None and next(extended,None) is None


def logs(root,out):
    costs=[]
    runs=[]
    pairs=[]
    parse=cost_reader()
    for label in ("original","frozen","initial-mpi","candidate","recheck/candidate"):
        for file in sorted((root/label).glob("*/cost")):
            case=file.parent
            info=parse(case)
            costs.append(dict(build=label,**info))
            runs.extend(dict({"build":label,"case":case.name},**row) for row in attempts(case,info))
            if case.name=="split":
                owners=np.zeros(48)
                for file in case.glob("native-1-*.txt"):
                    data=np.loadtxt(file)
                    owners[np.unique(data[data[:,7]>0,0]).astype(int)]+=1
                assert max(owners)>1
            if (case/"pairs.txt").exists():
                data=np.loadtxt(case/"pairs.txt",ndmin=2,dtype=np.longdouble)
                for time in np.unique(data[:,0]):
                    part=data[data[:,0]==time]
                    pairs.append(dict(build=label,case=case.name,time_s=float(time),n=len(part),split=int(sum(part[:,2]>1)),
                                      max_abs_product_sum=float(peak(part[:,5])),
                                      max_cut_cast_error=float(peak(part[:,6]-part[:,4])),
                                      max_old_defect=float(peak(part[:,7]-part[:,4]))))
    for test in sorted((root/"recheck/candidate").glob("*/cost")):
        case=test.parent
        for pattern in ("work.txt","accepted.txt","state-*.txt","native-*.txt","ages-*.txt"):
            for f in case.glob(pattern):
                assert f.read_bytes()==(root/"candidate"/case.name/f.name).read_bytes()
    table(out/"cost.csv",costs)
    keys=dict.fromkeys([k for row in runs for k in row],"")
    table(out/"attempts.csv",[{**keys,**row} for row in runs])
    table(out/"pairs.csv",pairs)


def values(case,key,step,n):
    if key in ("state","fields"):
        return cell_data(case,key,n,step)
    if key=="ages":
        files=sorted(case.glob(f"ages-{step}-*.txt"))
        for f in files[1:]:
            np.testing.assert_array_equal(np.loadtxt(files[0]),np.loadtxt(f))
        return np.loadtxt(files[0])
    if key in ("native","physical","trailing"):
        a=read(case,"native",step)
        a=a[np.lexsort((a[:,2],a[:,0]))]
        if key=="native":
            return a[:,:9]
        if key=="trailing":
            return a[:,9:]
        order=int(np.loadtxt(case/"case.txt")[2])
        high=cell_data(case,"state",n,step).reshape(n//2,n,order,4,4)
        high=high[:,n//8:7*n//8].transpose(1,2,0,3,4).reshape(-1,4)
        return high.astype(np.longdouble)+a[:,9:]*[1,2,1,1]
    if key=="accepted":
        return next(a for a in accepted(case) if int(a[0])==step)
    return read(case,key,step)


def compare(a,b,step,baseline=False):
    n,_,_,cut,_=np.loadtxt(b/"case.txt",dtype=int)
    keys=["state","fields","ages","stations","columns","vertices","accepted"]
    if cut:
        keys+=["instant"]
        if not baseline:
            keys+=["native","physical","trailing"]
    for key in keys:
        u,v=[values(c,key,step,n) for c in (a,b)]
        delta=np.abs(u-v)
        ratio=delta/(1.e-10+1.e-9*abs(u))
        at=np.unravel_index(np.argmax(ratio),ratio.shape)
        yield dict(first="Stage12" if baseline else a.name,second=b.name,step=step,field=key,
                   identical=int(np.array_equal(u,v)),absolute=peak(delta),outside=np.sum(ratio>1),
                   gate_ratio=peak(ratio),worst_index=" ".join(map(str,at)),old=u[at],new=v[at])


def publication(root,out,archive):
    y=root/"candidate"
    rows=[]
    for a,b,steps in [("slow","slow-retry",[1]),("clean","retry",[1]),("history","restart",[2]),
                      ("history","changed-ranks",[2]),("slow","slow-two",[1]),("fd","two",[1]),
                      ("t55-4","continued",[2,3,4]),("slow","t55-4",[1]),("slow","split",[1]),
                      ("slow","repeat",[1]),("slow","repeat-retry",[1]),
                      ("history","repeat-history",[1,2]),("fd","repeat-fd",[1])]:
        for step in steps:
            assert step in accepted(y/b)[:,0]
            rows.extend(compare(y/a,y/b,step))
    for file in sorted(y.glob("*/accepted.txt")):
        case=file.parent
        previous=root/"original"/case.name
        if not previous.exists():
            previous=archive/case.name
        for step in accepted(previous)[:,0]:
            if step in accepted(case)[:,0]:
                rows.extend(compare(previous,case,int(step),True))
    assert all(row["identical"] for row in rows if row["first"]!="Stage12" and
               row["second"] in ("slow-retry","retry","restart","repeat","repeat-retry","repeat-fd","repeat-history"))
    assert all(row["outside"]==0 for row in rows if row["first"]!="Stage12" and row["field"]!="trailing")
    table(out/"publication.csv",rows)
    table(out/"tangent.csv",[r for case in ("fd","mild-fd","two") if (y/case/"tangent.txt").exists() for r in checks.tangent(y/case)])


def equations(y,out):
    rows,errors,signs,bernstein=[],[],[],[]
    for name in ["clean","slow","cut-p4","cut-q8","refine-q8","default-cut","nodal-p4","default-nodal",
                 "mild-n16"]+[f"{load}-n{n}" for load in ("mild","cut") for n in (32,48,64)]:
        t=Trial(y/name)
        a=accepted(t.case)[0]
        row=t.equilibrium()
        assert abs(row["residual"]-a[4])<2.e-16 and row["accepted_age_s"]<1.e-12
        assert row["end_stress_Pa"]<3.e-6 and row["phase_J_m"]<1.e-10
        assert row["load_m_s"]<1.e-16 and row["label_rate_m_s"]<1.e-14 and row["end_inventory"]<1.e-16
        assert row["continuity"]<1.e-15 and row["law"]<1.e-6
        rows.append(dict(**row,energy_J_m=a[9]-a[8]-a[6]))
        if t.scale==1:
            errors.append(metrics(t,row))
            for action in damage(t):
                signs.append(action)
                if action["span"]=="fixed" and action["side"]=="left":
                    i=int(t.n*action["x_m"])
                    bernstein.append(dict(case=name,front=action["front"],x_m=action["x_m"],i=i,j=0,
                                          raw_J_m=t.fields[0,i,22]*60000,projected=0))
    for name,data in zip(("equations","accuracy","damage","bernstein"),(rows,errors,signs,bernstein)):
        table(out/(name+".csv"),data)


if __name__=="__main__":
    root=Path(sys.argv[1])
    out=root/"measure"
    logs(root,out)
    publication(root,out,Path(sys.argv[2]))
    equations(root/"candidate",out)
