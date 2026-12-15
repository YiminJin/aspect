"""Match signed returns on their own inputs. Localize old vs new outliers."""
from pathlib import Path
from decimal import Decimal as D, getcontext
import sys
import gzip
import hashlib
import numpy as np
from evidence import accepted, read, table, peak, Trial
import reference as r


def discrete(case):
    rows=[]
    for i,_,dt,*_ in accepted(case):
        for name in ("columns","stations"):
            data=read(case,name,int(i))
            _,_,age,b,C,v,f=data[:,:7].T
            V,F=r.signed(b,age,dt/2,C)
            for key,u,ref in [("V",v,V),("f",f,F)]:
                relative=np.abs(u-ref)/(1.e-10+1.e-9*np.abs(ref))
                rows.append(dict(case=case.name,step=int(i),field=name,key=key,
                                 absolute=peak(u-ref),ratio=peak(relative),outside=sum(relative>1)))
    return rows


def difference(old,new,initial_f):
    """At tiny |f| compare the first nonmatching number with the change
    expected from the two free moments. Keep midpoint and endpoint distinct."""
    a,b=Trial(old),Trial(new)
    for key in ("columns","stations","instant"):
        x,y=read(old,key),read(new,key)
        outside=abs(x-y)>1.e-10+1.e-9*abs(x)
        for i,j in np.argwhere(outside):
            assert j in {"columns":[6,7],"stations":[6],"instant":[2]}[key]
            loadfield="stations" if key=="stations" else "columns"
            p,q=read(old,loadfield)[i],read(new,loadfield)[i]
            # M reduces to f_e = 2 f_mid on the compatible initial parent,
            # up to the actual parent rounding. Do not replace the observed f_e.
            multiplier=1 if j==6 else 2
            predicted=multiplier*(q[3]/q[4]-p[3]/p[4])
            end_error=abs(x[i,j]-y[i,j]+predicted)
            yield dict(case=new.name,field=key,row=i,column=j,x=p[0],old=x[i,j],new=y[i,j],
                       delta=y[i,j]-x[i,j],db=q[3]-p[3],dC=q[4]-p[4],linearized=predicted,
                       remainder=end_error,delta_z=peak(a.z-b.z),
                       old_local=p[6]-p[3]/p[4],new_local=q[6]-q[3]/q[4],
                       parent_Pa=initial_f,old_M=x[i,j]-(2*p[6]-initial_f) if j!=6 else "",
                       new_M=y[i,j]-(2*q[6]-initial_f) if j!=6 else "")


def preserve(root,out):
    rows=[]
    for cost in sorted((root/"candidate").glob("*/cost")):
        case=cost.parent
        log=(case/"run.log").read_text(errors="replace")
        if "prescribed_row_tolerance" not in log:
            continue
        a=accepted(case)
        step=int(a[-1,0])
        attempt=log.rsplit("*** Timestep ",1)[-1]
        assert "restore_continuity" in attempt and "Midpoint iteration" not in attempt
        continuity=attempt.split("before projection: residual ")[1]
        record=hashlib.sha256()
        prefix=case.name in ("t55-8","t110-8")
        stream=gzip.GzipFile(str(out/(case.name+".txt.gz")),"wb",mtime=0) if prefix else None
        for path in sorted(case.glob(f"*-{step}-*.txt")):
            block=("# "+path.name+"\n").encode()+path.read_bytes()
            record.update(block)
            if stream:
                stream.write(block)
        if stream:
            stream.close()
        rows.append(dict(case=case.name,last_accepted=a[-1,1],failed_time=a[-1,1]+a[-1,2],
                         residual_m2=continuity.split()[0],scale_m2=continuity.split("scale ")[1].split()[0],
                         relative=attempt.split("final condensed free residual ")[1].split(",")[0],
                         state_sha256=record.hexdigest()))
    table(out/"projection.csv",rows)


def main(root,archive):
    out=root/"measure"
    y=root/"candidate"
    cases=[p.parent for p in sorted(y.glob("*/accepted.txt")) if np.loadtxt(p.parent/"case.txt")[3]]
    data=[row for case in cases for row in discrete(case)]
    summary=[]
    for case in cases:
        for field in ("columns","stations"):
            for key in ("V","f"):
                rows=[row for row in data if row["case"]==case.name and row["key"]==key and row["field"]==field]
                peak_row=max(rows,key=lambda row:row["ratio"])
                summary.append(dict(**peak_row,maximum=max(row["absolute"] for row in rows)))
    table(out/"returns.csv",summary)
    assert all(row["outside"]==0 for row in data)
    getcontext().prec=64
    frozen=np.loadtxt(out/"frozen.txt.gz")
    row=frozen[frozen[:,8]>0][0]
    G,m,d,t,a=[D(float(row[k])) for k in (6,7,8,11,17)]
    initial_f=float(t-2*a*G*(1-d)**2/(m*d*(1+d)))
    differences=[row for name in ("cut-n64","mild-n64") if (archive/name).exists()
                 for row in difference(archive/name,y/name,initial_f)]
    if differences:
        table(out/"differences.csv",differences)
    contributions=[]
    for case in ("slow","slow-retry","slow-two","split"):
        for line in (y/case/"pairs.txt").read_text().splitlines():
            time,k,owners,bulk,work,absolute,cast,previous=line.split()
            contributions.append(dict(case=case,time=time,k=k,owners=owners,bulk=bulk,line=work,absolute=absolute,
                                      bulk_defect=D(bulk)-D(work),cast=cast,previous=previous))
    table(out/"accepted_cuts.csv",contributions)
    preserve(root,out)


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]))
