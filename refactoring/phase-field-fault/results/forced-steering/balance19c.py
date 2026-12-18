"""Independent reconstruction at the section and intact mixed quadratures."""
from dataclasses import replace
import numpy as np
from scipy.sparse.linalg import splu
from steering import G, wide, magnitude, peak, eta, strain
from chart import loading
from physical import check


def recover(solver,s):
    o,modes = solver.o,solver.modes
    P = solver.spec.amplitude(s.time)
    m = o.metric
    u,v = np.split(s.u[:o.nu],2)
    e,b = strain(m)
    ex,ey = o.ax@u+P/G*e,o.ay@v-P/G*e
    shear = o.ay@u+o.ax@v+s.shear/G+P/G*b
    Z = m.cos2*shear+m.sin2*(ey-ex)
    d = o.N@s.d
    H = magnitude*d*(1+d)/(1-d)**2
    F = H/(1+H)
    A = F*(Z-s.f[o.station]*o.R/G)
    T = G*(Z-A)
    tau = T-s.f[o.station]*o.R
    row = o.direct(s.d)
    phase = row-o.N.T@(o.w*magnitude*(1+3*d)*tau*tau/(2*G*(1-d)**3))
    p = o.pressure_nodes(s.u)
    pressure = o.Q1@p
    normal = G*((ex+ey)/3+(ey-ex)*m.cos2-shear*m.sin2)
    # Never mix physical measures for the intact and section terms.
    x,y = o.exx@u+P/G*modes.e,o.eyy@v-P/G*modes.e
    g = o.eyy@u+o.exx@v+s.shear/G+P/G*modes.b
    div = x+y
    w = o.mixed_weights.astype(wide)
    bulk = G/2*(w@(2*(x*x+y*y)-2/3*div**2+g*g)+o.w@(A*A-2*Z*A))
    spring = o.w@(H*tau*tau)/(2*G)
    fracture = .5*s.d@(row+o.mass)
    mean = 2/3*G*div+o.pressure@p
    xx,yy,xy = 2*G*x-mean,2*G*y-mean,G*g

    def action(dx,dy,dg,B):
        return w@(xx*dx+yy*dy+xy*dg)-G*o.w@(A*B)

    Q = np.array([[action(*test) for test in tests] for tests in modes.tests])
    # Full stress test including the Q1 mean shift and every divergence row.
    wx,wy,wg = (o.mixed_weights*(t/G) for t in (xx,yy,xy))
    sc = o.w*A*m.cos2
    sn = o.w*A*m.sin2
    rx = o.exx.T@wx+o.eyy.T@wg-o.ay.T@sc+o.ax.T@sn
    ry = o.exx.T@wg+o.eyy.T@wy-o.ax.T@sc-o.ay.T@sn
    momentum = max(peak(rx),peak(ry))
    divergence = peak(o.pressure.T@(o.mixed_weights*div))
    gauge = abs(o.mean@p)
    return dict(H=H,F=F,Z=Z,A=A,T=T,tau=tau,phase=phase,surface=row,pressure=pressure,
                normal=normal,bulk=bulk,spring=spring,fracture=fracture,Q=Q,
                resultant=Q[0,0],reaction=Q[0,1],momentum=momentum,divergence=divergence,
                gauge_Pa=gauge)


def audit(case,solver,old,start,mid,end):
    o = solver.o
    dt = end.time-old.time
    assert np.array_equal(mid.birth,end.birth)
    assert dt > 0 and abs(mid.time-old.time-dt/2) < 1.e-17
    rates = loading.check_increment(case,solver.N,old,mid,end)
    before,previous = start,old
    records = []
    for state,h in ((mid,dt/2),(end,dt)):
        P = case.amplitude(state.time)
        assert abs(state.shear-case.shear(state.time)) < 1.e-6
        fields = recover(solver,state)
        # Reuse the complete 19B check on the correction relative to the
        # *discrete* intact field. Its only use of u is in linear mixed rows.
        if P and not hasattr(solver,"intact"):
            solver.intact = splu(o.K.tocsc()).solve(-solver.modes.action)
            assert peak(o.K@solver.intact+solver.modes.action)<1.e-13
        relative = replace(state,u=state.u-P/G*solver.intact) if P else state
        row = check(o,solver,old,previous,relative,start,before,fields,mid.V,h)
        for key in ("momentum","divergence","gauge_Pa"):
            row[key] = max(row[key],fields[key])
        assert max(row["momentum"],row["divergence"])<1.e-13 and row["gauge_Pa"]<1.e-5
        wall = np.argmin(np.where(o.allowed,np.inf,fields["phase"]/o.mass))
        Q = fields["Q"]
        # Also compare virtual works during a hold, per 1 MPa probe.
        errors = np.max(abs(Q[:,1:]-Q[:,:1]),axis=1)
        assert max(errors)*1.e6/G<1.e-9
        records.append(dict(time=state.time,dt=dt,P=P,wall_row=wall,**row,**rates,
                            Q_S=Q[0,0],Q_P=Q[1,0],error_S=errors[0],error_P=errors[1],
                            slip_error=peak(state.slip-old.slip-h*mid.V),
                            **{k:fields[k] for k in ("bulk","spring","fracture")}))
        before,previous = fields,state
    du = dt*mid.V
    loads = np.array([end.shear-old.shear,case.amplitude(end.time)-case.amplitude(old.time)])
    work = loads[:,None]/(2*G)*(start["Q"]+fields["Q"])
    wall = sum(work[:,0])
    errors = np.max(abs(work[:,1:]-work[:,:1]),axis=1)
    gap = max(peak(work.sum(axis=0)-wall),max(errors))
    radiation = eta*o.ds@(mid.V*du)
    friction = o.ds@((mid.f-eta*mid.V)*du)
    stored = sum(fields[k]-start[k] for k in ("bulk","spring","fracture"))
    defect = wall-stored-friction-radiation
    polarized = o.ds@((.5*(old.f+end.f)-mid.f)*du)
    polarized += o.w@(start["tau"]*fields["tau"]*(fields["H"]-start["H"]))/(2*G)
    polarized -= fields["fracture"]-start["fracture"]
    assert min(friction,radiation) >= 0
    assert gap < 1.e-9 and abs(defect-polarized) < 1.e-9,(defect,polarized,gap)
    assert loads.any() or wall == 0
    totals = dict(wall=wall,work_S=work[0,0],work_P=work[1,0],gap_S=errors[0],gap_P=errors[1],
                  radiation=radiation,friction=friction,defect=defect,
                  identity=abs(defect-polarized),wall_error=gap)
    return records,totals,fields
