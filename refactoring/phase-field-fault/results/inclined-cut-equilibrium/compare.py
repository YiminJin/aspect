"""Independent history on the real Simulator clock including rejected trials."""
from pathlib import Path
import sys
import numpy as np
from reduced import System,r,k,c,F,age,beta,peak,table,nv,forcing
from records import fields,state,events

nfree = 2*31**2
norm = np.linalg.norm


def velocity(x):
    return x[:nfree]


def pressure(x):
    return x[nfree:]/k


def check_mesh(case,m):
    a = np.fromfile(case/"layout.bin").reshape(-1,6)
    rr = (m.xy-.5)@np.array([-.5,np.sqrt(.75)])
    assert np.array_equal(a[:,0],m.ray) and np.array_equal(a[:,1],m.cell)
    locations = np.c_[m.s[m.ray],m.ds[m.ray],rr,m.dr]
    error = peak(a[:,2:]-locations)
    assert error<1.e-14
    load = np.loadtxt(case/"mesh.txt",skiprows=2)[m.free]*1.e12
    exact = forcing(m.ids,12)[m.free]
    assert norm(load-m.l)<1.e-13*norm(m.l) and norm(m.l-exact)<1.e-13*norm(exact)
    assert peak(state(case/"parent-1").age-m.initial().theta)<1.e-14
    return dict(layout_m=error,load_relative=norm(load-m.l)/norm(m.l),
                Q8_Q12=norm(m.l-exact)/norm(exact),symmetry=m.asymmetry)


def storage(m,x,reaction):
    disp = x.copy()
    disp[nfree:] = 0.
    return .5*(disp@(m.K@disp)/k+c*(m.ds@reaction**2))


class Replay:
    """Each replay starts at the initial state and branches only on acceptance."""
    def __init__(self,model,perturb):
        self.m = model
        self.p = model.initial()
        self.absolute = np.zeros_like(model.dr)
        self.perturb = perturb

    def step(self,a,trial,child):
        m,p = self.m,self.p
        assert abs(a.parent-p.t)<1.e-16
        # Momentum residual is on the absolute midpoint, continuity on z.
        # Add the preceding endpoint continuity to form the absolute defect.
        error = trial.residual[m.free]*1.e6
        error[nfree:] += (m.K@p.offset)[nfree:]
        x_shift = m.factor.solve(error) if self.perturb else None
        result = m.trial(p,a.end,x_shift)
        q = result.end
        start,end = m.fields(p),m.fields(q)
        mid = .5*(start+end)
        increment = end-start
        h = a.dt/2
        strain = m.strain@end
        reaction = q.traction[m.ray]
        # In microstrain the native change relative to initial shear is
        # F*(gamma(U)-k*f_end), independent of cumulative traction loss.
        signed = F*(strain-k*reaction)
        delta = F*(m.strain@increment-k*(q.traction-p.traction)[m.ray])
        absolute = self.absolute+np.abs(delta)
        stress = r.prestress*1.e-6+(strain-signed)/k
        shear = r.H*r.prestress/r.G+1.e-6*signed
        measured = child.x[m.free]*1.e6
        stage = trial.z[m.free]*1.e6
        weak = m.correction(mid,result.f)
        row = dict(attempt=a.attempt,veto=a.veto,perturbed=int(self.perturb),
                   displacement_m=1.e-6*peak(velocity(end-measured)),
                   velocity_m_s=1.e-6*peak(velocity(.5*increment-stage))/h,
                   pressure_Pa=1.e6*peak(pressure(mid-stage)),
                   end_pressure_Pa=1.e6*peak(pressure(end-measured)),
                   f_Pa=peak(1.e6*result.f-trial.f),end_f_Pa=peak(1.e6*q.traction-trial.reaction),
                   speed_m_s=peak(1.e-6*result.v-trial.v),
                   T_s=peak(age(result.v,p.theta,h)-trial.T),age_s=peak(q.theta-child.age),
                   slip_m=peak(1.e-6*q.slip-child.slip),travel_m=peak(1.e-6*q.travel-child.travel),
                   stress_Pa=peak(1.e6*stress-child.stress),shear=peak(shear-child.shear),
                   native_signed=peak(1.e-6*signed-child.signed),
                   native_abs=peak(1.e-6*absolute-child.absolute),
                   integrated_m=peak(m.integral@(1.e-6*absolute-child.absolute)),
                   correction_m=peak(1.e-6*weak-trial.correction[m.free]),
                   work_J_m=abs(q.work-child.work),energy_J_m=abs(storage(m,end,q.traction)-child.energy),
                   section_um=result.residual,inventory_um=peak(m.B@end-c*q.traction-q.slip),
                   known_shift_m=peak(velocity(q.offset))*1.e-6)
        if not a.veto:
            self.p = q
            self.absolute = absolute
        return row


def audit_rows(m,a,old,trial,child):
    start = old.x[m.free]*1.e6
    end = child.x[m.free]*1.e6
    z = trial.z[m.free]*1.e6
    mid = z.copy()
    mid[:nfree] += velocity(start)
    f = trial.f*1.e-6
    fe = 2*f-trial.d*1.e6/c
    correction = m.correction(mid,f)
    body = beta(a.end-a.dt/2)*m.l
    rows = m.K0@mid+correction-body
    rows[nfree:] = (m.K0@z)[nfree:]
    endpoint = m.K@end+m.column@fe-beta(a.end)*m.l
    # This deliberately wrong control uses the stage reaction at t_end.
    wrong = endpoint+m.column@(f-fe)
    normal = m.B@z
    recovered = m.integral@(F*(child.stress/r.G+child.shear)-child.shear)
    initial = m.integral@(F*(old.stress/r.G+old.shear)-old.shear)
    external = beta(a.end-a.dt/2)*(m.l@(end-start))/k
    # With the signed mixed residual R, external - change - work =
    # -2 G (z.R_u - pi.R_p), in the SI scaled system.
    energy_from_rows = -2*(velocity(z)@velocity(rows)-z[nfree:]@rows[nfree:])/k
    row = dict(attempt=a.attempt,veto=a.veto,
               midpoint_m=norm(rows)*1.e-6,endpoint_m=norm(endpoint)*1.e-6,
               row_delta_m=peak(rows*1.e-6-trial.residual[m.free]),
               end_delta_m=peak(endpoint*1.e-6-trial.endpoint[m.free]),
               correction_m=peak(1.e-6*correction-trial.correction[m.free]),
               correction_norm_m=norm(correction)*1.e-6,
               wrong_reaction_m=norm(wrong)*1.e-6,wrong_sign_m=norm(rows-2*correction)*1.e-6,
               increment_m=peak(1.e-6*normal-trial.g),initial_m=peak(initial-trial.d),
               inventory_m=peak(recovered-trial.de),local_m=peak(trial.de-trial.d-2*trial.g+a.dt*trial.v),
               cut_slip_m=peak(1.e-6*(m.B@end-c*fe)-child.slip),
               external_J_m=abs(external-a.external),
               work_J_m=abs(a.dt*(m.ds@(trial.f*trial.v))-a.work),
               energy_from_rows=energy_from_rows,energy_unexplained=a.energy_error-energy_from_rows)
    assert max(row[q] for q in ("row_delta_m","end_delta_m","correction_m","initial_m","inventory_m",
                                "increment_m","cut_slip_m"))<1.e-15,row
    assert row["work_J_m"]<=a.gate and row["external_J_m"]<1.e-7
    assert abs(row["energy_unexplained"])<1.e-7,row
    return row


def replay(root):
    case = root/"serial"
    out = root/"measure"
    model = System(8)
    table(out/"mesh.csv",[check_mesh(case,model)])
    paths = [Replay(model,False),Replay(model,True)]
    comparisons,actions = [],[]
    for j,a in enumerate(events(case),1):
        trial = fields(case,j)
        child = state(case/f"candidate-{j}")
        old = state(case/f"parent-{j}")
        for path in paths:
            comparisons.append(path.step(a,trial,child))
        actions.append(audit_rows(model,a,old,trial,child))
    table(out/"replay.csv",comparisons)
    table(out/"rows.csv",actions)
    # Both replays fit even the arithmetic allowance alone.
    for row in comparisons:
        for name in ("displacement_m","slip_m","travel_m","integrated_m","correction_m"):
            assert row[name]<1.e-12,(name,row)
        for name in ("velocity_m_s","speed_m_s","work_J_m"):
            assert row[name]<1.e-6,(name,row)
        for name in ("pressure_Pa","end_pressure_Pa","f_Pa","end_f_Pa","stress_Pa"):
            assert row[name]<1.,(name,row)
        assert max(row["shear"],row["native_signed"],row["native_abs"])<1.e-12,row
        assert row["energy_J_m"]<1.e-6 and row["section_um"]<=1.e-11,row
        assert max(row["T_s"],row["age_s"])<1.e-7,row


if __name__=="__main__":
    replay(Path(sys.argv[1]))
