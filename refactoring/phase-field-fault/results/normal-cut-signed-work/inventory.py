"""Independently reintegrate accepted travel and work from emitted native values."""
from decimal import Decimal as D, getcontext
from pathlib import Path
import sys
import numpy as np
from evidence import cell_data, read, accepted, table

getcontext().prec=60


def native_rows(case,step):
    rows=[line.split() for path in case.glob(f"native-{step}-*.txt") for line in path.read_text().splitlines()]
    return sorted(rows,key=lambda r:(int(r[0]),float(r[2])))


def states(case,initial):
    n,_,q,_,_=np.loadtxt(case/"case.txt",dtype=int)
    previous={}
    precision=(case/"precision.txt").read_text().splitlines()
    cumulative=D(0)
    for a in accepted(case):
        step=int(a[0])
        dt=D(float(a[2]))
        high=cell_data(case,"state",n,step).reshape(n//2,n,q,4,4)
        high=high[:,n//8:7*n//8].transpose(1,2,0,3,4).reshape(-1,4)
        native=native_rows(case,step)
        assert len(native)==len(high)
        cols=read(case,"columns",step)
        bulk=signed_defect=travel_defect=spring_defect=max_rate_error=D(0)
        signed=absolute=rounded=delta=local_balance=D(0)
        for i,(row,state) in enumerate(zip(native,high)):
            k=int(row[0])
            assert k==i//(2*n) and abs(cols[k,0]-float(row[1]))<1.e-14
            area=D(float(row[3]))
            rate,force,free,mu=map(D,row[4:8])
            stress,strain,slip,travel=[D(float(v))+factor*D(float(low))
                                       for v,factor,low in zip(state,(1,2,1,1),row[9:])]
            key=(k,row[2])
            old_strain,old_slip,old_travel=previous.get(key,(initial if mu else D(0),D(0),D(0)))
            signed_defect=max(signed_defect,abs((slip-old_slip)-dt*rate))
            travel_defect=max(travel_defect,abs((travel-old_travel)-dt*abs(rate)))
            max_rate_error=max(max_rate_error,abs(free-mu*force-rate))
            previous[key]=strain,slip,travel
            bulk+=area*force*dt*rate
            signed+=area*force*(slip-old_slip)
            rounded+=area*force*(D(float(state[2]))-D(float(old_slip)))
            absolute+=area*abs(rate)*dt
            delta+=area*(strain-old_strain)
            local_balance+=area*dt*rate
            if (i+1)%(2*n)==0:
                spring_defect=max(spring_defect,abs(delta-local_balance)/D(float(cols[k,1])))
                delta=local_balance=D(0)
        record=precision[step-1].split()
        cumulative+=signed-D(record[4])
        allowance=D("1.e-11")*max(D("1.e-12"),abs(D(record[4])))
        yield dict(case=case.name,step=step,bulk_error=float(bulk-D(record[3])),
                   local_rate=float(max_rate_error),local_signed=float(signed_defect),
                   local_absolute=float(travel_defect),inventory_m=float(spring_defect),
                   absolute_area=float(absolute),from_signed=float(signed-D(record[4])),
                   leading_only=float(rounded-D(record[4])),gate=float(allowance),
                   ratio=float(abs(signed-D(record[4]))/allowance),drift=float(cumulative))


if __name__=="__main__":
    w=Path(sys.argv[1])
    data=np.loadtxt(w/"measure/frozen.txt.gz")
    shear=2*D(float(data[data[:,8]>0,17][0]))
    cases=("slow","clean","history","t55-4","t55-8","t55-16","t55-32",
           "t110-2","t110-4","t110-8","t110-16","t110-32","parallel55","parallel110",
           "split","split110","fine55","fine110","finer110")
    rows=[row for name in cases if (w/"candidate"/name/"accepted.txt").exists()
          for row in states(w/"candidate"/name,shear)]
    assert all(row["ratio"]<1 and row["inventory_m"]<1.e-30 for row in rows)
    table(w/"measure/inventory.csv",rows)
