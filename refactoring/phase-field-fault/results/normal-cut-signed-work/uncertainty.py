"""Frozen native-point reference. All floats enter mpmath as their binary values."""
from pathlib import Path
import math
import sys
import functools
import operator
import numpy as np
import mpmath as mp

M = mp.mpf
here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/"nonuniform-normal-cuts"))
from audit import table


def bracket(b,C,age,h):
    """Independent signed bisection in V. The logarithmic law is monotone here."""
    lo,hi = sorted([M(0),b])
    direct = M(".0137")
    for _ in range(mp.mp.prec+115):
        v = (lo+hi)/2
        if v==lo or v==hi:
            break
        z = abs(v)*h*10**6
        theta = age*mp.exp(-z)-h*mp.expm1(-z)/z if z else age+h
        f = 959000*mp.asinh(v*500000*mp.exp((M(".75")+M(".01")*mp.log(theta))/direct))+M("4203173.4")*v
        if v+C*f>b:
            hi = v
        else:
            lo = v
    if not b:
        return M(0),M(0)
    return v,f


def point(row):
    _,_,_,area,l,h,G,m,d,_ = row[:10]
    stress,a,strain,P = [row[i:i+6] for i in (10,16,22,28)]
    contract = lambda u: sum(k*x*y for k,x,y in zip((1,2,2,1,2,1),u,P))
    t,an,gamma = contract(stress),2*contract(a),2*contract(strain)
    num = m*d*(1+d)
    F = num/(num+(1-d)**2)
    return area/l,(F*(t/G+gamma)-(1-F)*an)/h,F/(G*h)


def rounded(v):
    return M(float(v))


def evaluate(data,digits):
    with mp.workdps(digits):
        rows = [[M(float(x)) for x in row] for row in data]
        _,x,_,_,l,h,G,m,_,theta = rows[0][:10]
        _,_,_,fo,vo,bo,Co = rows[0][34:41]
        points = list(map(point,rows))
        w,q0,mu = zip(*points)
        total = lambda values: mp.fdot(w,values)
        b,C = total(q0),total(mu)
        v,f = bracket(b,C,theta,h)
        q = [u-z*f for u,z in zip(q0,mu)]
        bulk = 2*h*f*mp.fdot([p[3] for p in rows],q)
        line = 2*h*l*f*v
        scale = 2*h*l*fo
        vb,fb = bracket(bo,Co,theta,h)
        resisted = [p[36] for p in rows]
        old_bulk = scale*total(resisted)
        # Telescope the old discrepancy, holding f_old fixed through each
        # constitutive and reduction change. Split the final root error.
        local = total([p[35]-p[34]*fo/(G*h) for p in rows])
        rounded_weights = sum(rounded(z)*(p[35]-rounded(p[34]/rounded(G*h))*fo) for z,p in zip(w,rows))
        pieces = dict(point_response=total(resisted)-(b-C*fo),
                      free_output=b-C*fo-local,weight_mu=local-rounded_weights,
                      reduction=rounded_weights-(bo-Co*fo),cast_root=C and Co*(fb-rounded(fb)),
                      stopping=Co*(rounded(fb)-fo)+vb-vo)
        assert abs(sum(pieces.values())-(total(resisted)-vo))<M("1e-60")
        # Rounded input comparison with the ideal uniform parent. Keep the
        # recorded FE strain and incoming age fixed throughout.
        idealG = M(80e9)/3
        idealm = 2*idealG*60000/85000000**2
        ideal = [(p[3]/l,idealm,p[8],2*p[23]) for p in rows]
        bideal = sum(dy*m0*d*(1+d)/(m0*d*(1+d)+(1-d)**2)*gamma/h for dy,m0,d,gamma in ideal)
        return dict(cut=int(rows[0][0]),x_m=x,free=b,C=C,rate=v,force=f,bulk=bulk,line=line,
                    absolute=2*h*l*abs(f)*total(list(map(abs,q))),precise_defect=bulk-line,
                    old_bulk=old_bulk,old_line=scale*vo,old_defect=old_bulk-scale*vo,
                    ideal_input_db=b-bideal,rounded_db=bo-b,rounded_dC=Co-C,
                    old_root_rate_error=vo-vb,rounded_moment_work=2*h*l*fb*vb,
                    only_force=2*h*l*rounded(f)*(b-C*rounded(f))-line,
                    only_rates=2*h*l*f*total(list(map(rounded,q)))-line,
                    **{name:scale*value for name,value in pieces.items()})


def main(case,out):
    data = np.loadtxt(case/"primitive-0.txt")
    assert data.shape==(1536,46)
    cuts = [data[data[:,0]==k] for k in range(48)]
    low = [evaluate(c,75) for c in cuts]
    high = [evaluate(c,100) for c in cuts]
    with mp.workdps(110):
        totals = []
        for key in list(high[0])[2:]:
            vals = [u[key] for u in high]
            totals.append(dict(quantity=key,total=sum(vals),sum_abs=sum(map(abs,vals)),maximum=max(map(abs,vals)),
                               precision_change=max(abs(a[key]-b[key]) for a,b in zip(low,high))))
        for name,records in [("arithmetic",totals),("cuts",high)]:
            table(out/(name+".csv"),[{k:mp.nstr(v,21) if isinstance(v,M) else v for k,v in row.items()}
                                      for row in records])
        assert abs(sum(row["precise_defect"] for row in high))<M("1e-85")
        old = float(sum(row["old_bulk"] for row in high))
        terms = np.array([2*h*area*f*q for area,h,q,f in data[:,[3,5,36,37]]])
        sequential = lambda x: functools.reduce(operator.add,map(float,x),0.)
        # Change only the partition of an identical list of rounded products.
        bottom=data[:,2]<.25
        orders = dict(two_parts=sequential(terms[bottom])+sequential(terms[~bottom]),ledger=np.loadtxt(case/"work.txt")[2],sequential=sequential(terms),
                      reverse=sequential(terms[::-1]),compensated=math.fsum(terms),
                      extended=np.sum(terms,dtype=np.longdouble),exact_products=old)
        table(out/"sum.csv",[dict(method=name,bulk=float(value),defect=float(value)-np.loadtxt(case/"work.txt")[3])
                              for name,value in orders.items()])
        worst = sorted(range(48),key=lambda i:abs(high[i]["old_defect"]),reverse=True)[:3]
        print("Worst cuts",worst)
        print("Original bulk and line",old,float(sum(row["old_line"] for row in high)))
        print("Reference bulk and line",*[float(sum(row[k] for row in high)) for k in ("bulk","line")])
        check_replay(out,high)
        # Retain all points with compressed, round-trip-safe text.
        import gzip
        with gzip.GzipFile(filename=str(out/"frozen.txt.gz"),mode="wb",mtime=0) as stream:
            np.savetxt(stream,data,fmt="%.17g")
        np.testing.assert_array_equal(data,np.loadtxt(out/"frozen.txt.gz"))


def check_replay(out,high):
    root=out.parent
    verror=ferror=M(0)
    for line in (root/"points").read_text().splitlines():
        k,v,f=line.split()
        row=high[int(k)]
        verror=max(verror,abs(M(v)-row["rate"]))
        ferror=max(ferror,abs(M(f)-row["force"]))
    line,bulk,absolute,cast,split=map(M,(root/"frozen-work").read_text().split())
    target=sum(row["line"] for row in high)
    gate=abs(target)*M("1e-11")
    assert verror<M("1.e-46") and ferror<M("1.e-23")
    assert abs(line-target)<gate and abs(bulk-line)<gate<min(abs(cast-line),abs(split-line))
    record=dict(line=line,bulk=bulk,absolute=absolute,gate=gate,defect=bulk-line,
                line_error=line-target,bulk_error=bulk-target,cast_q_error=cast-line,
                split_error=split-line,max_V_error=verror,max_f_error=ferror)
    table(out/"replay.csv",[{k:mp.nstr(v,36) for k,v in record.items()}])
    names=["synthetic","reversed","rest","tiny","unequal","no_mobility"]
    results=[]
    for line in (root/"controls").read_text().splitlines():
        i,b,C,v,f,slope,q1,q2,work=map(M,line.split())
        v0,f0=bracket(b,C,M(1),M(1)/16)
        assert abs(v-v0)<M("1e-29") and abs(f-f0)<M("1e-22")
        if i in (0,1,2,4):
            assert abs((q1+q2)/16-v)<M("1e-34") and q1*q2<0
        if i==0:
            assert abs(work-M("1.56848039269e-11"))<M("1e-21")
        if i==2:
            assert v==f==0
        if i==3:
            assert 0<v<M("1e-25")
        if i==5:
            assert v==b and C==0
        results.append(dict(case=names[int(i)],b=b,C=C,V=v,f=f,work=work,err_V=v-v0,err_f=f-f0))
    table(out/"synthetic.csv",[{k:mp.nstr(v,17) if isinstance(v,M) else v for k,v in row.items()}
                               for row in results])


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]))
