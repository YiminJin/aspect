"""Uncondensed stage checks, physical stress and polarized work in the full box."""
import numpy as np
from scipy.ndimage import label

from chart import columns, peak, wide, G, Dc, a, b, eta, magnitude, loading

nodes,weights = np.polynomial.legendre.leggauss(10)


def recover(o,s):
    m = o.metric
    u,v = np.split(s.u[:o.nu],2)
    ex,ey = o.ax@u,o.ay@v
    shear = o.ay@u+o.ax@v+s.shear/G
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
    # Normal positive in tension. Pressure is positive in compression.
    normal = G*((ex+ey)/3+(ey-ex)*m.cos2-shear*m.sin2)
    volume = np.sum(o.w,dtype=wide)
    strain = s.u[:o.nu]
    bulk = G/2*(strain@(o.K0@strain)+volume*(s.shear/G)**2+o.w@(A*A-2*Z*A))
    spring = o.w@(H*tau*tau)/(2*G)
    fracture = .5*s.d@(row+o.mass)
    # Independently apply exterior reactions to the nodal unit wall lift.
    dx,dy = o.test
    normal_x = 2*(o.exx@u)-2/3*(o.div@strain)-o.pressure@p/G
    shear_xy = o.shear@strain+s.shear/G
    reaction = G*(o.mixed_weights.astype(wide)@(dx*normal_x+dy*shear_xy)-o.w@(A*o.boundary))
    # Constant and correction parts of intact XY stress integrate exactly.
    resultant = s.shear*volume-G*o.w@(A*m.cos2)
    return dict(H=H,F=F,Z=Z,A=A,T=T,tau=tau,phase=phase,surface=row,pressure=pressure,
                normal=normal,bulk=bulk,spring=spring,fracture=fracture,
                reaction=reaction,resultant=resultant)


def check(o,solver,old,previous,state,parent,before,now,V,h):
    live = columns(state.d,o)[o.x.cell]
    assert np.array_equal(live,np.isfinite(state.birth))
    active = old.theta > 0
    assert np.array_equal(old.birth[active],state.birth[active])
    assert np.all(state.birth[live & ~active] == old.time)
    for field in (state.theta,state.f,state.V,state.travel,state.slip):
        assert not field[~live].any()
    for field in (now["A"],now["F"],state.local):
        assert not field.reshape(-1,o.ns)[:,~live].any()
    assert (state.theta[live] > 0).all() and (state.f*state.V >= 0).all()
    theta = state.theta[live]
    z = abs(V[live])*h/Dc
    initial = np.where(active,old.theta,solver.birth_age)
    age_error = peak(theta-initial[live]*np.exp(-z)-h/2*(weights@np.exp(-np.outer(nodes+1,z)/2)))
    speed = state.V[live]
    friction = peak(state.f[live]-eta*speed-solver.N*a*np.arcsinh(
        speed/2.e-6*np.exp(.75/a)*theta**(b/a)))
    du = h*V
    variation = peak(state.local-previous.local-abs(now["A"]-before["A"]))
    travel = peak(state.travel-old.travel-abs(du))
    slip = peak(state.slip-old.slip-du)
    delta = now["A"]-parent["A"]
    C = o.integral(now["F"]*o.R)/G
    drive = o.integral(now["F"]*now["Z"]-parent["A"])
    defect = np.maximum(abs(drive-C*state.f-du),abs(o.integral(delta)-du))
    inventory = max(peak(defect),peak(o.integral(now["A"])-state.slip))
    relative = peak((defect/np.where(du!=0,abs(du),1.))[abs(du)>1.e-11])
    motion = o.integral(abs(delta))
    # Independently assemble shear return with both Cartesian components.
    source = o.w*now["A"]
    x = o.ay.T@(source*o.metric.cos2)-o.ax.T@(source*o.metric.sin2)
    y = o.ax.T@(source*o.metric.cos2)+o.ay.T@(source*o.metric.sin2)
    momentum = peak(o.K0@state.u[:o.nu]+o.C.T@(o.pressure_nodes(state.u)/G)-np.r_[x,y])
    divergence = peak(o.C@state.u[:o.nu])
    gauge = abs(o.mean@o.pressure_nodes(state.u))
    violation = o.violation(state.d,previous.d,now["phase"])
    margin = now["phase"]/o.mass
    projection = peak(np.minimum(state.d-previous.d,margin)[o.allowed])
    cells = state.d.reshape(o.ny,o.nx,9).max(axis=2)>0
    components = label(cells)[1]
    weak = peak(o.integral(now["H"]*o.R))*solver.N*b/(G*Dc)
    exterior = min(margin[~o.allowed])
    assert exterior > 0 and not (cells[[0,-1]].any() or cells[:,[0,-1]].any()), ("wall",exterior)
    assert components == int(cells.any()), ("island",components)
    assert friction < 1.e-4 and age_error < 1.e-13,(friction,age_error)
    assert max(travel,slip,variation,inventory) < 1.e-15,(travel,slip,variation,inventory)
    assert max(momentum,divergence) < 1.e-13 and gauge < 1.e-5
    assert violation < 1 and projection < 5.e-10,(state.time,violation,projection)
    assert weak < 1
    assert (C[live] > 0).all()
    untouched = ~columns(state.d,o)
    minimum = np.min(margin.reshape(o.shape)[:,untouched])
    return dict(momentum=momentum,divergence=divergence,gauge_Pa=gauge,ratio=violation,
                projection=projection,inventory=inventory,relative=relative,law_Pa=friction,
                age=age_error,travel=travel,local=variation,weak=weak,components=components,
                untouched=minimum,wall_margin=exterior,min_C=min(C[live],default=0.),
                counterflow=peak(motion-abs(o.integral(delta))),
                reaction=abs(now["resultant"]-now["reaction"]))


def audit(case,solver,old,start,mid,end):
    o = solver.o
    dt = end.time-old.time
    assert np.array_equal(mid.birth,end.birth)
    assert dt > 0 and abs(mid.time-old.time-dt/2) < 1.e-17
    rates = loading.check_increment(case,solver.N,old,mid,end)
    before,previous = start,old
    records = []
    for state,h in ((mid,dt/2),(end,dt)):
        assert abs(state.shear-case.shear(state.time)) < 1.e-6
        fields = recover(o,state)
        row = check(o,solver,old,previous,state,start,before,fields,mid.V,h)
        records.append(dict(time=state.time,dt=dt,**row,**rates,
                            **{k:fields[k] for k in ("bulk","spring","fracture")}))
        before,previous = fields,state
    du = dt*mid.V
    wall = (end.shear-old.shear)/(2*G)*(start["resultant"]+fields["resultant"])
    reaction = (end.shear-old.shear)/(2*G)*(start["reaction"]+fields["reaction"])
    radiation = eta*o.ds@(mid.V*du)
    friction = o.ds@((mid.f-eta*mid.V)*du)
    stored = sum(fields[k]-start[k] for k in ("bulk","spring","fracture"))
    defect = wall-stored-friction-radiation
    polarized = o.ds@((.5*(old.f+end.f)-mid.f)*du)
    polarized += o.w@(start["tau"]*fields["tau"]*(fields["H"]-start["H"]))/(2*G)
    polarized -= fields["fracture"]-start["fracture"]
    assert min(friction,radiation) >= 0
    assert abs(wall-reaction) < 1.e-9 and abs(defect-polarized) < 1.e-9,(defect,polarized,wall-reaction)
    assert old.shear != end.shear or wall == 0
    work = dict(wall=wall,radiation=radiation,friction=friction,defect=defect,
                identity=abs(defect-polarized),wall_error=abs(wall-reaction))
    return records,work,fields
