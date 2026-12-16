"""Separate changing the integration rule from re-solving equilibrium."""
from pathlib import Path
import sys
import numpy as np
from reduced import System,State,r,k,c,age,peak,table,beta
from records import events,fields,state

norm = np.linalg.norm


def passive(m,p,time,z):
    """Prescribe the current Q2 half-increment. All locations advance
    from their own history by signed scalar bisection, with no feedback.
    """
    dt = time-p.t
    h = dt/2
    free = c*p.traction+m.B@z
    v,f = r.signed(1.e-6*free/h,p.theta,h,1.e-12*c/h)
    v,f = 1.e6*v,1.e-6*f
    end = State(time,2*f-p.traction,age(v,p.theta,dt),p.slip+dt*v,
                p.travel+dt*abs(v),p.work+dt*(m.ds@(f*v)),p.offset)
    return end,v,f


def compare(root):
    out = root/"measure"
    case = root/"serial"
    q8,q16,q24 = models = [System(j) for j in (8,16,24)]
    solved = [m.initial() for m in models]
    observers = [m.initial() for m in models]
    projected = q16.initial()
    corrections,motion,profiles = [],[],[]
    for j,a in enumerate(events(case),1):
        if a.veto:
            continue
        start = state(case/f"parent-{j}")
        record = fields(case,j)
        z = record.z[q8.free]*1.e6
        # Only displacement is incremental. The pressure is already the
        # entire midpoint value. Keep the previous error as a control.
        wrong_pressure = start.x[q8.free]*1.e6+z
        mid = wrong_pressure.copy()
        mid[1922:] = z[1922:]
        actual = record.correction[q8.free]*1.e6
        X,weak = [],[]
        for index,m in enumerate(models):
            end,v,f = passive(m,observers[index],a.end,z)
            observers[index] = end
            weak.append(m.correction(mid,f))
            if index==0:
                assert peak(weak[0]-actual)<1.e-9 and peak(v-1.e6*record.v)<1.e-7
            p = solved[index]
            trial = m.trial(p,a.end)
            x = m.fields(trial.end)
            X.append(x)
            if index==0:
                projected,passive_v,passive_f = passive(q16,projected,a.end,.5*(x-m.fields(p)))
            if index==1:
                own_v,own_f = trial.v,trial.f
            solved[index] = trial.end

        correction = weak[1]-actual
        full = q16.K0@mid+weak[1]-beta(a.end-.5*a.dt)*q16.l
        full[1922:] = (q16.K0@z)[1922:]
        wrong = full+q16.K0@(wrong_pressure-mid)
        assert norm(full)*1.e-6<1.e-13 and peak(1.e-6*full-record.residual[q8.free])<1.e-15
        i = np.argmax(abs(correction))
        row = np.flatnonzero(q8.free)[i]
        corrections.append(dict(step=a.step,time=a.end,base_m=1.e-6*norm(actual),
                                Q8_repeat_m=1.e-6*norm(actual-weak[0]),Q16_m=1.e-6*norm(correction),
                                relative=norm(correction)/norm(weak[1]),Q16_row_m=1.e-6*correction[i],
                                x=(row//2%33)/32,y=(row//2//33)/32,component=row%2,
                                Q16_full_m=1.e-6*norm(full),wrong_pressure_m=1.e-6*norm(wrong),
                                Q16_Q24_m=1.e-6*norm(weak[2]-weak[1]),
                                Q8_work=observers[0].work,Q16_work=observers[1].work,Q24_work=observers[2].work))
        a8,a16,a24 = X
        p16 = solved[1]
        motion.append(dict(step=a.step,time=a.end,Q8_Q16_um=peak(a8[:1922]-a16[:1922]),
                           Q16_Q24_um=peak(a16[:1922]-a24[:1922]),Q8_Q16_p_Pa=1.e6*peak(a8[1922:]-a16[1922:])/k,
                           Q8_Q16_norm=norm(a8[:1922]-a16[:1922]),base_norm=norm(a8[:1922]),
                           Q16_Q24_norm=norm(a16[:1922]-a24[:1922]),
                           common_slip_um=peak(projected.slip-p16.slip),
                           common_age_s=peak(projected.theta-p16.theta),common_f_MPa=peak(passive_f-own_f),
                           common_v_um_s=peak(passive_v-own_v),sim_slip_um=peak(observers[1].slip-p16.slip),
                           sim_age_s=peak(observers[1].theta-p16.theta),Q8_work=solved[0].work,
                           Q16_work=p16.work,Q24_work=solved[2].work))
        if a.step==15:
            profiles = [dict(s=s,sim_Q16_um=obs,Q8_on_Q16_um=sim,Q16_um=ref,age_s=theta)
                        for s,obs,sim,ref,theta in zip(q16.s,observers[1].slip,projected.slip,p16.slip,p16.theta)]
    assert len(corrections)==15 and len(profiles)==704
    assert max(row["Q16_m"] for row in corrections)<1.e-15
    assert max(row["sim_slip_um"] for row in motion)<1.e-6
    table(out/"passive.csv",corrections)
    table(out/"motion.csv",motion)
    table(out/"profile.csv",profiles)


if __name__=="__main__":
    compare(Path(sys.argv[1]))
