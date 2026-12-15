"""Read-only mechanical queries between labels with evolving material ages.

Use piecewise affine, positive interpolation on this single formed segment.
Withhold each interior station in turn as a diagnostic of spatial resolution.
The accepted trajectory always uses all 32 actual material stations.
"""
from pathlib import Path
import sys

import numpy as np

from cut_reference import reference, drive
from queries import labels
from scalar_check import save

root=Path(sys.argv[1])
work=root/"between"
count=len(labels)
size=2*count-1
base=np.loadtxt(root/"clocks/sequence").reshape(-1,count,7)
if sys.argv[2]=="prepare":
    midpoints=.5*(base[:,:-1,:]+base[:,1:,:])
    np.savetxt(work/"sequence",np.hstack([midpoints,base]).reshape(-1,7),fmt="%.17g")
    (work/"between").touch()
    sys.exit()


def responses(cuts,ages):
    return np.array([reference(b,c,None,age) for (_,b,c,*_),age in zip(cuts,ages)])


rows=[]
for n in (32,64,128):
    for ranks in (1,2):
        case=f"sequence-{n}-{ranks}"
        control=root/"clocks"/case
        folder=work/case
        values=np.loadtxt(folder/"cuts.txt").reshape(len(base),size,-1)
        original=np.loadtxt(control/"cuts.txt").reshape(len(base),count,-1)
        np.testing.assert_array_equal(values[:,count-1:,:],original)
        assert (control/"ages.txt").read_bytes()==(folder/"ages.txt").read_bytes()
        if ranks==1:
            serial=values
        else:
            np.testing.assert_allclose(values,serial,atol=1.e-10,rtol=1.e-9)
        accepted=1+.25*labels
        for i,(data,actual) in enumerate(zip(values,original)):
            probes=data[:count-1]
            expected=responses(probes,.5*(accepted[:-1]+accepted[1:]))
            np.testing.assert_allclose(probes[:,[5,6,9]],expected,rtol=1.e-9,atol=1.e-10)
            gap=probes[:,5]*probes[:,6]-probes[:,13]
            np.testing.assert_allclose(probes[:,13],probes[:,5]*probes[:,6],rtol=1.e-9,atol=1.e-10)
            # Separate interpolation of age from evaluation of the FE load.
            # Keep b,C exactly as measured at the test station.
            alpha=(labels[1:-1]-labels[:-2])/(labels[2:]-labels[:-2])
            interpolated=(1-alpha)*accepted[:-2]+alpha*accepted[2:]
            estimate=responses(actual[1:-1],interpolated)
            observed=actual[1:-1][:,[5,6,9]]
            delta=estimate-observed
            error=interpolated-accepted[1:-1]
            j=np.argmax(abs(delta[:,1]))
            wrong=(1-drive(estimate[:,1]))*(1-drive(observed[:,1]))<0
            rows.append(dict(n=n,ranks=ranks,step=i+1,front=base[i,0,2],amplitude=base[i,0,3],
                             force_check_Pa=max(abs(probes[:,6]-expected[:,1])),
                             age_check_s=max(abs(probes[:,9]-expected[:,2])),power_gap=max(abs(gap)),
                             omitted_x_m=labels[j+1],supplied_s=accepted[j+1],inferred_s=interpolated[j],
                             actual_Pa=observed[j,1],inferred_Pa=estimate[j,1],wrong=sum(wrong),
                             max_parent_s=max(abs(error)),max_force_Pa=max(abs(delta[:,1])),
                             max_speed_m_s=max(abs(delta[:,0])),max_end_s=max(abs(delta[:,2]))))
            accepted=actual[:,9]
save(root/"measure/between.csv",rows)
