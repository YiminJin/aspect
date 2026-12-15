"""Independent space and time checks on accepted states only. SI throughout."""
from pathlib import Path
import sys
import numpy as np

from evidence import accepted, Trial, table, peak, read, cell_data, checks
from audit import load, gradients, scatter
import reference as r


def lerp(t,values,x):
    """Local polynomial through actual Gauss samples, independently in Legendre form."""
    X=t.n*x-t.n//8
    cells=X.astype(int)
    P=np.polynomial.legendre.legvander
    weights=P(2*(X-cells)-1,t.q-1)@np.linalg.inv(P(2*r.gauss(t.q)[0]-1,t.q-1))
    return np.einsum("ij,ij->i",weights,values.reshape(-1,t.q)[cells])


def equilibrium(z,pressure,shear,n,x,wx,y,wy,scale,amplitude):
    """Deviatoric normal strains from the cumulative displacement. Gauge drops out."""
    xx,yy,_=gradients(z,n,x,y)
    div=xx+yy
    X,dX=r.basis(x)
    Y,dY=r.basis(y)
    p=np.einsum("abij,iy,jx->abxy",pressure,np.array([1-y,y]),np.array([1-x,x]))
    def integrate(a,A,B):
        return np.einsum("abxy,iy,jx->abij",a,A*wy,B*wx,optimize=True)/n
    external=load(n,amplitude)*scale
    gx=integrate(2*(xx-div/3)-p,Y,dX)+integrate(shear/r.G,dY,X)-external[:,:,0]
    gy=integrate(2*(yy-div/3)-p,dY,X)+integrate(shear/r.G,Y,dX)-external[:,:,1]
    norm=max(peak(scatter(a,2)[1:-1,1:-1]) for a in (gx,gy))
    return norm,r.G*(xx**2+yy**2-div**2/3)+shear**2/(2*r.G)


def history(case,diagnostics):
    t=Trial(case)
    n,q=t.n,t.q
    x,wx=r.gauss(q)
    y,wy=r.gauss(4)
    shape=n//2,n,q,4
    old_t=np.full(shape,r.prestress)
    old_a=np.zeros(shape)
    old_a[t.band,t.active]=r.H*r.prestress/r.G
    stored=lambda density: np.sum(density@wy@wx)/n**2
    previous_bulk=stored(old_t**2/(2*r.G))
    previous_spring=stored(old_a**2*(r.G/(2*r.H)))
    u=P=work=station_work=refined=slip=0.
    previous_f=previous_label=0.
    paths={}
    for a in accepted(case):
        step=int(a[0])
        time,dt=a[1:3]
        h=dt/2
        assert h==t.step
        endpoint=checks.endpoint(case,step)
        fields=cell_data(case,"fields",n,step)
        t.z=fields[:,:,:18].reshape(n//2,n,2,3,3)
        p=fields[:,:,18:22].reshape(n//2,n,2,2)
        state=cell_data(case,"state",n,step).reshape(shape+(4,))
        stress,shear,signed,travel=np.moveaxis(state,-1,0)
        s,ds,age,b,C,v,f,fe,_=read(case,"columns",step).T
        sx,sw,parent,sb,sc,sv,sf=read(case,"stations",step).T
        t.age=parent
        theta,instant,_=read(case,"instant",step).T
        labels=np.loadtxt(case/f"ages-{step}-0.txt")
        # Elastic midpoint and endpoint stresses agree with the average and
        # endpoint recovered independently from the previous physical parent.
        scale=lambda tau: 8*min(tau,.5-tau)
        mid=scale(time-h)
        momentum,_=equilibrium(u+t.z,p,(old_t+stress)/2,n,x,wx,y,wy,mid,t.amplitude)
        u=u+2*t.z
        P=2*p-P
        residual,density=equilibrium(u,P,stress,n,x,wx,y,wy,scale(time),t.amplitude)
        bulk=stored(density)
        spring=stored(shear**2*(r.G/(2*r.H)))
        change=bulk-previous_bulk+spring-previous_spring
        external=2*r.G*mid*np.sum(load(n,t.amplitude)*t.z)
        slip=slip+dt*v
        section=lambda field: np.sum(field[:,t.active]@wy,axis=0).ravel()/n
        U=section(shear)
        signed_U=section(signed)
        travel_U=section(travel)
        spring_balance=stress[t.band,t.active]-r.G/r.H*shear[t.band,t.active]
        local=peak(spring_balance-fe.reshape(1,-1,q,1))
        # Independent virtual field on all active native points. Evaluate
        # the pushforward by cut and pull the return back by physical x.
        native=read(case,"native",step)
        k=native[:,0].astype(int)
        virtual=np.random.default_rng(7400+step).standard_normal(len(k))
        # Derive the two line indices from x and the transverse test
        # measure from the independent Q4 rule, without using either
        # the C++ area or its cut index in the line integral.
        physical=np.searchsorted((s[1:]+s[:-1])/2,native[:,1])
        np.testing.assert_array_equal(physical,k)
        batch=virtual[np.lexsort((native[:,2],physical))].reshape(len(s),n//2,4)
        integrated=(batch@wy).sum(axis=1)/n
        virtual_error=abs(ds@(integrated*f)-native[:,3]@(virtual*native[:,5]))
        rate_error=peak(native[:,4]-(native[:,6]-native[:,7]*native[:,5]))
        # Interpolation implementation vs information lost by transferring a
        # non-polynomial old reaction. The off-grid diagnostic sees the SAME
        # FE increments and actual parent ages. It has no independent clock.
        direct_b=t.sample(sx)[0]+t.capacity*previous_label
        reconstructed=t.sample(sx)[0]+t.capacity*lerp(t,np.broadcast_to(previous_f,s.shape),sx)
        label_v,label_f=r.signed(direct_b,parent,h,t.capacity)
        native_load=t.sample(s)[0]+t.capacity*previous_f
        assert peak(native_load-b)<1.e-15
        if case.name=="t55-32" and step==13:
            direct_age=r.advance(label_v,parent,dt)
            table(case.parent.parent/"measure/labels_comparison.csv",
                  [dict(x_m=sx[i],age=labels[i],offgrid_age=direct_age[i],fe_b=sb[i],direct_b=direct_b[i],
                        V=sv[i],direct_V=label_v[i],parent=parent[i]) for i in range(len(sx))])
        previous_label=2*label_f-previous_label
        previous_f=fe
        rule=lambda order: r.split(.125,.875,np.r_[np.arange(n+1)/n,sx],order)
        def work_integral(order):
            xx,ww=rule(order)
            velocity,force=r.signed(lerp(t,b,xx),np.interp(xx,sx,parent),h,lerp(t,C,xx))
            return dt*(ww@(velocity*force))
        fine=work_integral(10)
        work+=a[6]
        station_work+=dt*(sw@(sv*sf))
        refined+=fine
        row=dict(**endpoint,t_s=time,dt=dt,load_MPa=t.amplitude/1e6,stations=len(labels),
                 max_U=peak(U),max_slip=peak(signed_U),max_absolute=peak(travel_U),min_age=min(labels),
                 peak_mid_Pa=peak(f),peak_endpoint_Pa=peak(fe),peak_mid_Dc=peak(v)*dt/1e-6,
                 peak_label_Dc=peak(sv)*dt/1e-6,mid_row=momentum,end_row=residual,spring_Pa=local,
                 step_work=a[6],work=work,station_work=station_work,refined_work=refined,quad=abs(fine-work_integral(6)),
                 external=external,bulk=bulk-previous_bulk,spring=spring-previous_spring,
                 external_error=external-a[9],storage_error=change-a[8],balance=external-change-a[6],
                 travel_drift=peak(signed_U-slip),inventory_drift=peak(U-section(old_a)-dt*v),
                 virtual=virtual_error,local_rate_s=rate_error,
                 C_interp=peak(sc-lerp(t,C,sx)),b_interp=peak(sb-reconstructed),
                 offgrid_b=peak(sb-direct_b),offgrid_f=peak(sf-label_f),offgrid_v=peak(sv-label_v),
                 direct_native_b=peak(native_load-b),
                 worst_label_m=sx[np.argmax(np.abs(labels-r.advance(label_v,parent,dt)))],
                 offgrid_age=peak(labels-r.advance(label_v,parent,dt)))
        diagnostics.append(row)
        assert max(momentum,residual)<2.e-12 and local<1.e-5
        assert row["b_interp"]<1.e-15 and row["C_interp"]<1.e-21
        assert row["virtual"]<2.e-8 and row["local_rate_s"]<1.e-15
        assert abs(row["external_error"])<1.e-6 and abs(row["storage_error"])<1.e-6
        paths[time]=dict(x=s,ds=ds,U=U,age=labels,sx=sx,signed=signed_U,absolute=travel_U,
                         f=fe,mid=f,v=instant,V=v,work=work,dt=dt)
        previous_bulk,previous_spring=bulk,spring
        old_t,old_a=stress,shear
    return paths


def comparisons(paths,left,right,kind):
    for time in sorted(paths[left].keys()&paths[right].keys()):
        a,b=paths[left][time],paths[right][time]
        row=dict(case=left,reference=right,comparison=kind,t_s=time,work=a["work"]-b["work"])
        for key in ("U","age","signed","absolute","f","v","mid","V"):
            # Age lives at fixed labels. For distinct station grids sample
            # their interpolants at the same physical coordinates.
            if key=="age" and len(a["sx"])!=len(b["sx"]):
                x=np.linspace(.125,.875,4097)
                diff=np.interp(x,a["sx"],a[key])-np.interp(x,b["sx"],b[key])
                rms=np.sqrt(np.mean(diff**2))
            else:
                diff=a[key]-b[key]
                rms=np.sqrt(np.mean(diff**2) if key=="age" else a["ds"]@diff**2/.75)
            row[key+"_max"]=peak(diff)
            row[key+"_rms"]=rms
        yield row


def main(root):
    y=root/"candidate"
    out=root/"measure"
    diagnostics=[]
    paths={}
    comparisons_to_run=[]
    for load in [55,110]:
        base=["history" if load==55 else "t110-2"]+[f"t{load}-{n}" for n in [4,8,16,32]]
        other=[f"parallel{load}",f"q{load}-8"]+[f"{label}{load}-{p}" for label in ("p","short") for p in (1,8)]
        extra=["fine55"] if load==55 else ["split110","fine110","finer110"]
        labels=[f"labels{load}-{p}" for p in (1,8)]
        for case in base+other+extra+labels:
            if (y/case/"accepted.txt").exists():
                paths[case]=history(y/case,diagnostics)
        for a,b in zip(base,base[1:]):
            comparisons_to_run.append((a,b,"halving"))
        for a in base[:3]+[other[0]]:
            for b in base[3:]:
                comparisons_to_run.append((a,b,"time"))
        comparisons_to_run.append((base[2],other[0],"partition"))
        comparisons_to_run.extend([(base[4],extra[-1],"halving"),(base[3],extra[-1],"time")])
        comparisons_to_run.append((base[1],("parallel55" if load==55 else "split110"),"time"))
        if load==110:
            comparisons_to_run.extend([(base[2],"split110","partition"),(base[4],"fine110","partition"),
                                       ("split110",base[3],"time"),("split110",base[4],"time")])
        for case in labels:
            comparisons_to_run.append((case,base[3],"labels"))
        for i in (2,3,4,5):
            comparisons_to_run.append((other[i],base[2 if i<4 else 1],"labels"))
    for case in ["slow","clean","cut-n32","mild-n32","cut-n64","mild-n64","cut-q8"]:
        if (y/case/"accepted.txt").exists():
            history(y/case,diagnostics)
    table(out/"evolution.csv",diagnostics)
    table(out/"matched.csv",[row for a,b,kind in comparisons_to_run if a in paths and b in paths
                             for row in comparisons(paths,a,b,kind)])
    results=[]
    for case,records in paths.items():
        for time,value in records.items():
            for i,x in enumerate(value["x"]):
                results.append(dict(case=case,time=time,x=x,rate=value["V"][i],instant=value["v"][i],
                                    traction=value["f"][i],age=np.interp(x,value["sx"],value["age"])))
    import gzip
    with gzip.GzipFile(str(out/"profiles.csv.gz"),"wb",mtime=0) as stream:
        import io,csv
        with io.TextIOWrapper(stream) as text:
            writer=csv.DictWriter(text,fieldnames=results[0].keys(),lineterminator="\n")
            writer.writeheader()
            writer.writerows(results)


if __name__=="__main__":
    main(Path(sys.argv[1]))
