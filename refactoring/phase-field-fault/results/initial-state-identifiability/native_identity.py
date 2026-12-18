"""Prescribed-rate checks from actual unit-label birth and hold states."""
import numpy as np

from hypotheses import case, history, root, loading, coupled
from resistance import a, b, N, Dc, eta, friction
from native import save, table, ell


def test():
    spec = case("3","I",1)
    source,_ = history(spec)
    op = spec.plane()
    seed = np.repeat(op.initial,8)
    left = np.searchsorted(op.s,1.5*ell)-1
    indices = np.array([np.flatnonzero(seed)[-1],left,left+1])
    assert np.array_equal(seed[indices],[True,False,False])
    event = table(source/"events.csv")[0]
    step = int(event["step"])
    parent = loading.read(source/f"step{step:04d}.npz")[1]
    mid = loading.read(source/f"step{step+1:04d}.npz")[0]
    assert not parent.theta[left:left+2].any() and np.all(mid.birth[left:left+2] == parent.time)
    end = loading.read(sorted(source.glob("step*.npz"))[-1])[1]
    rows = []
    for sign in (-1.,1.):
        mu = case("3","P",sign).plane().mu[indices]
        k = np.where(seed[indices],1.,10.**sign)
        for start in ("birth","late"):
            state = parent if start == "birth" else end
            B = np.exp(-state.travel[indices]/Dc)
            Q = np.where(state.theta[indices]>0,state.theta[indices]-B,0.)
            assert np.all(Q>=0)
            actual = B+Q
            initial = k*B+Q
            # Use the recorded late signed rates as a prescribed experiment.
            # These are diagnostic continuations only, never accepted steps.
            V = end.V[indices]
            assert np.all(V > 0)
            for stage,rate,h in (("probe",V,0.), ("advance",V,1.e-7), ("rest",0.*V,3.e-6),
                                 ("reverse",-V,1.e-7), ("probe_after",V,0.)):
                x = h*abs(rate)/Dc
                B = B*np.exp(-x)
                Q = Q*np.exp(-x)+h*np.divide(-np.expm1(-x),x,out=np.ones_like(x),where=x!=0)
                actual = coupled.age(actual,rate,h)
                initial = coupled.age(initial,rate,h)
                ri = coupled.resistance(N,rate,initial,.75)-eta*rate
                rp = coupled.resistance(N,rate,actual,mu)-eta*rate
                assert np.max(abs(actual-(B+Q))) < 1.e-13
                assert np.max(abs(initial-(k*B+Q))) < 1.e-13
                assert np.max(abs(rp-friction(rate,k*(B+Q)))) < 1.e-5
                assert np.max(abs(ri-friction(rate,k*B+Q))) < 1.e-5
                assert abs(rp[0]-ri[0]) < 1.e-6
                if stage == "probe" and start == "birth":
                    assert np.max(abs(ri-rp)) < 1.e-6
                if stage == "rest":
                    assert not rp.any() and not ri.any()
                for i,j in enumerate(indices):
                    rows.append(dict(z=sign,start=start,time=state.time,stage=stage,label=j,x=op.s[j]/ell,
                        prepared=int(seed[j]),h=h,V=rate[i],B=B[i],Q=Q[i],theta_I=initial[i],
                        theta_P=actual[i],effective=k[i]*actual[i],I=ri[i],P=rp[i]))
    save(root/"data/native_identity.csv",rows)


if __name__ == "__main__":
    test()
