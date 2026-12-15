"""Exercise the accepted material clocks over a prescribed free-load sequence."""
from pathlib import Path
import sys

import numpy as np
from cut_reference import C, h, reference, load
from queries import labels, rule
from scalar_check import save

root=Path(sys.argv[1])
work=root/"clocks"
history=[(.51,1.),(.42,1.),(.33,1.),(.33,0.),(.33,0.),(.33,-1.),(.42,-1.),(.51,-1.)]
if sys.argv[2]=="prepare":
    np.savetxt(work/"sequence",[(23,.37,p,amp,s,0.,8) for p,amp in history for s in labels],"%.17g")
    sys.exit()

rows=[]
for n in (32,64,128):
    for ranks in (1,2):
        path=work/f"sequence-{n}-{ranks}"
        actual=np.loadtxt(path/"cuts.txt").reshape(len(history),len(labels),-1)
        accepted=np.loadtxt(path/"ages.txt").reshape(len(history),len(labels))
        np.testing.assert_allclose(actual[:,:,9],accepted,atol=2.e-15,rtol=1.e-14)
        if ranks==1:
            control=actual
        else:
            np.testing.assert_allclose(actual,control,atol=1.e-10,rtol=1.e-9)
        _,weights=rule(4,8)
        travel,physical=np.zeros((2,len(labels)))
        incoming=initial=1+.25*labels
        continuous=initial
        for step,(front,amp) in enumerate(history):
            state=actual[step]
            v,f=state[:,5:7].T
            age=accepted[step]
            matched=np.array([reference(b,c,s,t) for b,c,s,t in zip(state[:,1],state[:,2],labels,incoming)])
            targets=np.array([reference(C*load(s,front,amp),C,s,t) for s,t in zip(labels,continuous)])
            np.testing.assert_allclose(state[:,[5,6,9]],matched,atol=1.e-10,rtol=1.e-9)
            if amp==0.:
                np.testing.assert_allclose(age,incoming+2*h,atol=2.e-15,rtol=1.e-14)
                assert np.all(v==0.) and np.all(f==0.)
            travel+=2*h*abs(v)
            physical+=2*h*abs(targets[:,0])
            assert np.all(age>0.)
            i=np.argmax(travel)
            rows.append(dict(n=n,ranks=ranks,step=step+1,front=front,amplitude=amp,
                             travel_m=max(travel),travel_error_m=max(abs(travel-physical)),
                             min_age_s=min(age),age_error_s=max(abs(age-targets[:,2])),
                             matched_age_s=max(abs(age-matched[:,2])),
                             signed_m=2*h*(weights@v),work_J_m=2*h*(weights@(f*v)),
                             work_gap_J_m=2*h*(weights@(f*v-state[:,13])),
                             label=i,s=labels[i],rate=v[i],force=f[i],age=age[i]))
            incoming=matched[:,2]
            continuous=targets[:,2]
save(root/"measure/sequence.csv",rows)
