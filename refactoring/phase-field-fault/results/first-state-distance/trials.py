"""Distinguish an aged-inverse bracket rejection from mechanical failure."""
from pathlib import Path
import sys

import numpy as np

from resolve import Continuation, D, Dc, G, advance, incoming, peak, size
from mixed_path import age, inverse
from damage_reference import wide, write


class Audit(Continuation):
    def station_rate(self,a,f,parent,h):
        try:
            return inverse(a,f,parent,h)
        except ArithmeticError as error:
            reason,k = error.args[0]
            assert reason=="Outside certified inverse"
            theta = wide(parent[k])
            high = .5*a/.010*Dc/h
            damping = 4203173.4

            def forward(v):
                th = age(theta,np.asarray(v,wide),h)
                scale = 2.e-6*np.exp(-(.75+.010*np.log(th))/a)
                return 70.e6*a*np.arcsinh(v/scale)+damping*v

            th = age(theta,np.asarray(high,wide),h)
            z = h*high/Dc
            log_derivative = ((theta*(1-z)+h)*np.exp(-z)-th)/th
            scale = 2.e-6*np.exp(-(.75+.010*np.log(th))/a)
            slope = damping+70.e6*(a+.010*log_derivative)/np.hypot(high,scale)
            dv = high*1.e-5
            fd = (forward(high+dv)-forward(high-dv))/(2*dv)
            assert slope>0 and abs(fd/slope-1)<1.e-8 and forward(high)<abs(f[k])
            self.failure = dict(k=k,x_m=self.op.x.x[k],iteration=self.iteration,h_s=h,
                                parent_s=theta,target_Pa=f[k],lower=0.,upper=high,
                                age_at_upper=th,limit_Pa=forward(high),gap_Pa=abs(f[k])-forward(high),
                                slope_Pa_s_m=slope,fd_Pa_s_m=fd,z=z,bound=self.max_bound)
            raise


def check(root):
    s = Audit(root/"input",8,"weak")
    p = incoming(root,8,"weak",1,"coupled")
    for i in range(6):
        _,p = advance(s,p,p.q+1/32,"coupled")
    assert p.q==3.9375
    original = {k:v.copy() for k,v in vars(p.state).items()}
    try:
        advance(s,p,p.q+1/32,"coupled")
        raise AssertionError("Expected bracket failure")
    except ArithmeticError:
        failure = s.failure
        assert s.factor is None and s.iteration==0 and s.refresh
        failure.update(left=p.q,right=p.q+1/32,U_Dc=size(p),peak_m_s=peak(p.rate))
    # A separate phase trial violates the sufficient bound below d=1.
    # Its maximum must remain visible without poisoning later candidates.
    state = p.state
    bad = state.b.copy()
    bad[s.admissible] = (.95-s.initial)[s.admissible]
    assert min(bad-state.b)>=0
    try:
        s.rows(state.x,bad,state.load,state,s.a,D/128,state.slip)
        raise AssertionError("Expected compliance failure")
    except ArithmeticError as error:
        assert error.args[0][0]=="Weakening guard"
        s.factor = None
        failure["rejected_bound"] = s.max_bound
    assert all(np.array_equal(original[k],v) for k,v in vars(state).items())
    # A half trial can itself be too wide. Keep all of these attempts
    # private and compare the first success with a clean restart.
    clean = Continuation(root/"input",8,"weak")
    for denominator in (64,128,256):
        try:
            result = advance(s,p,p.q+1/denominator,"coupled")
        except ArithmeticError:
            s.factor = None
            continue
        for actual,replayed in zip(result,advance(clean,p,p.q+1/denominator,"coupled")):
            assert all(np.array_equal(v,vars(replayed.state)[k]) for k,v in vars(actual.state).items())
            assert np.array_equal(actual.rate,replayed.rate)
        failure.update(retry_D=1/denominator,retry_U=size(result[-1]),clean_bound=clean.max_bound)
        break
    assert "retry_D" in failure
    print(failure)
    write(root/"failure.csv",[failure])


if __name__=="__main__":
    check(Path(sys.argv[1]))
