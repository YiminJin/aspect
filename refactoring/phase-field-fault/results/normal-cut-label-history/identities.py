"""Fixed-band controls before interpreting the feedback experiment."""
from decimal import Decimal as D, getcontext
from controls import np, Path, r, read, sys, table
from inventory import states


def section_cases(out):
    """Construct exact signed midpoint speeds independently of the return.

    Choose a section reaction and a depth profile with known integral. This
    prescribes gamma pointwise. Native t and a are updated without using
    either the condensed endpoint reaction or the condensed inventory.
    """
    rows=[]
    z,w=r.gauss(4)
    w=w*.125
    h=.0125
    for mode in ("uniform","variable"):
        if mode=="uniform":
            F=np.full_like(z,r.fraction)
            stress=np.full_like(z,r.prestress)
        else:
            F=.13+.11*z
            stress=r.prestress*(.8+.4*z)
        c=w@F/r.G
        previous=0.
        a=F/(1-F)*stress/r.G
        d=0.
        age=1.
        for step,requested in enumerate((.0006,-.0003,-.00055,.0002),1):
            f=r.resistance(np.array(requested),age,h)
            rate=requested/w.sum()
            if mode=="variable":
                rate+=.017*(z-.5)
            gamma=(a+h*rate)/F-a-(stress-f)/r.G
            increment=w@(F*gamma)
            velocity,force=r.signed((d+increment)/h,age,h,c/h)
            d+=2*(increment-h*velocity)
            before=w@a
            a=a+2*h*rate
            stress=stress+2*r.G*(gamma-h*rate)
            local=stress-r.G*(1-F)/F*a
            target=2*f-previous
            native=w@(F*(stress/r.G+a)-a)
            rows.append(dict(profile=mode,step=step,V=requested,force_Pa=f,age=age,
                             speed_error=abs(velocity-requested),force_error=abs(force-f),
                             direct_m=abs(native-d),endpoint_Pa=max(abs(local-d/c)),
                             reflection_Pa=abs(target-d/c),slip_m=abs(w@a-before-2*h*velocity)))
            previous=target
            age=r.advance(velocity,age,2*h)
    for row in rows:
        assert max(row["speed_error"],row["direct_m"],row["slip_m"])<2.e-15
        assert max(row["force_error"],row["endpoint_Pa"],row["reflection_Pa"])<2.e-5
    table(out/"synthetic.csv",rows)


def mapped(case,out):
    """Explain the 48-column diagnostic using only the actual exported weights."""
    getcontext().prec=60
    ds=read(case,"columns")[:,1]
    direct=D((case/"sections-1-0.txt").read_text().splitlines()[0].split()[1])
    mapped=[D(0)]*len(ds)
    for line in (case/"native-1-0.txt").read_text().splitlines():
        point=line.split()
        k=int(point[0])
        mapped[k]+=D(float(point[3]))*D(point[7])*D(".125")/D(float(ds[k]))
    rows=[dict(cut=i,c_m_Pa=direct,mapped_m_Pa=value,error_m_Pa=value-direct,
               relative=(value-direct)/direct) for i,value in enumerate(mapped)]
    worst=max(rows,key=lambda row:abs(row["error_m_Pa"]))
    assert worst["cut"]==73 and abs(float(worst["error_m_Pa"])+3.339104146397413e-27)<1.e-39
    table(out/"measure_check.csv",[worst])


def ledgers(root,out):
    """Include the low parts of native history, including during unloading."""
    from controls import archive
    data=np.loadtxt(archive/"frozen.txt.gz")
    shear=2*D(float(data[data[:,8]>0,17][0]))
    names=["slow","split","history","strong-clean","poly-match","own-match"]
    names+=[f"{rule}{load}-32" for rule in ("own","poly") for load in (55,110)]
    rows=[row for name in names for row in states(root/name,shear)]
    assert all(row["ratio"]<1 and row["inventory_m"]<1.e-30 for row in rows)
    table(out/"native.csv",rows)


if __name__=="__main__":
    w=Path(sys.argv[1])
    section_cases(w/"measure")
    mapped(w/"experiment/mesh55-48",w/"measure")
    ledgers(w/"experiment",w/"measure")
