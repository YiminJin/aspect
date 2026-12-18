"""Independent analytic, mixed intact, passive drive and tangent probes."""
from dataclasses import replace
import sys
from pathlib import Path
import numpy as np
from scipy.sparse.linalg import splu
from steering import (Branch, archive, previous, Steering, strain, G, H, L, magnitude,
                      displacement, peak)
from mechanics import initial
from balance19c import recover, audit
from chart import ell, save, density, wide
from drive import paired, product, offsets
from sections19 import station


def exact():
    import sympy as sp
    x,y,S,P = sp.symbols("x y S P")
    U = sp.Matrix([-3*x**2/4+17*x**2*y**2/16+7*x**4/32+3*y**2/4-55*y**4/96,
                   3*x*y/2-17*x*y**3/24-7*x**3*y/8])
    v = sp.Matrix([y,0])
    grad = (S*v+P*U).jacobian([x,y])
    assert grad.trace().expand()==0
    p = P*19*x*(x**2-3*y**2)/12
    stress = (grad+grad.T-p*sp.eye(2)).expand()
    for i in range(2):
        assert (stress[i,0].diff(x)+stress[i,1].diff(y)).expand()==0
    e = x*(7*x**2+17*y**2-12)/8
    assert (stress[0,0]+p-2*P*e).expand()==0
    assert (stress[0,1]-S-P*y*(3-3*y**2-x**2/2)).expand()==0
    xmax = sp.Rational(3,2)
    def mean(t):
        return sp.integrate(t.expand(),(x,-xmax,xmax),(y,-1,1))/6
    assert mean(p)==0
    k = sp.Rational(104901,35840)
    assert mean((stress.T*grad).trace())==S**2+k*P**2
    for q,target in zip((sp.Matrix([1,0]),sp.Matrix([0,1]),sp.Matrix([-y,x]),v,U),
                        (0,0,0,6*S,6*k*P)):
        val = 0
        for i,(r,s,limit,span) in enumerate(((x,y,xmax,1),(y,x,1,xmax))):
            flux = q.dot(stress[:,i])
            val += sp.integrate((flux.subs(r,limit)-flux.subs(r,-limit)).expand(),(s,-span,span))
        assert sp.expand(val-target)==0
    points = np.random.default_rng(34).uniform(-1,1,(2,101))*np.array([[1.5],[1.]])
    assert peak(np.array(displacement(*(H*points)))/H-
                sp.lambdify((x,y),U,"numpy")(*points)[:,0])<2.e-15
    print("Exact force, torque, divergence, pressure, energies and actions pass",k,flush=True)


def intact(name):
    spec = Branch(**vars(archive.case(name+"_empty")),dose_MPa=2)
    o = spec.plane()
    solver = Steering(o,spec)
    mode = solver.modes
    old = initial(o,1.)
    lu = splu(o.K.tocsc())
    for dose in (0,-2,2):
        solver.spec = replace(spec,dose_MPa=dose)
        P,S = dose*1.e6,82.e6
        u = lu.solve(-P/G*mode.action)
        state = replace(old,u=u,time=34.e-6,shear=S)
        row = recover(solver,state)
        rm,rd,f,V,data = solver.evaluate(old,u,state.d,(S,P),.0625e-6,None)
        assert not any(t.any() for t in (state.d,f,V,row["A"],state.theta))
        assert not np.isfinite(state.birth).any()
        assert peak(rd-row["phase"])<1.e-10
        margin = min(rd/o.mass)
        assert margin>0 and min(rd)>0
        m = o.metric
        e,b = strain(m)
        projected = (S+P*b)*m.cos2-2*P*e*m.sin2
        Z = G*row["Z"]
        assert peak(projected)<84.310e6 and peak(Z)<85.e6
        X,Y = m.x/H,m.y/H
        dp = row["pressure"]-P*19*X*(X**2-3*Y**2)/12
        k = 104901/35840
        volume = 4*L*H
        energy = volume/(2*G)*(S**2+k*P**2)
        Q = row["Q"]
        wall = peak(Q[:,1:]-Q[:,:1])
        assert max(peak(rm),row["momentum"],row["divergence"])<1.e-13
        assert row["gauge_Pa"]<1.e-5 and wall*2.e6/G<1.e-9
        if name in ("3_p_0","4_p_0") and dose==2:
            assert abs(peak(Z)/1.e6-84.309)<.005 and abs(margin-.01625)<.0002
        yield dict(name=name,P_MPa=dose,rows=len(rd),margin=margin,critical=np.argmin(rd/o.mass),
                   exact_MPa=peak(projected)/1.e6,peak_MPa=peak(Z)/1.e6,
                   shear_error_Pa=peak(Z-projected),pressure_error_Pa=peak(dp),
                   drop_diagonal_Pa=peak(2*P*e*m.sin2),missing_load=peak(P/G*mode.action),
                   mixed=peak(rm),gauge_Pa=row["gauge_Pa"],energy_gap=row["bulk"]-energy,
                   action_S=Q[0,0]-volume*S,action_P=Q[1,0]-volume*k*P,wall_error=wall,
                   x_m=m.x[np.argmax(abs(Z))],y_m=m.y[np.argmax(abs(Z))])


def evaluate(p,s,P):
    """Physical components at fixed labels. P is an additive perturbation in Pa."""
    v = p.evaluate(s)
    e,b = strain(p.m)
    v["load_shear"] = P*b*p.m.cos2
    v["load_diagonal"] = -2*P*e*p.m.sin2
    v["shear"] += v["load_shear"]/G
    v["normal"] += v["load_diagonal"]/G
    v["E"] = G*(v["shear"]+v["normal"])-v["R"]*s.f[p.label]
    v["drive"] = v["W"]*v["E"]**2/density
    d = v["d"]
    H = magnitude*d*(1+d)/(1-d)**2
    v["A"] = H/(1+H)*v["E"]/G
    return v


def frozen():
    hist = archive.History(previous,"3_p_0")
    o = hist.o
    s = hist.sample("t40")[2]
    expected = [[.047249,.028462,.019034,.009584],[.032830,.016266,.007927,-.000448],
                [.024508,.008991,.001167,-.006701],[.019460,.004540,-.002993,-.010573]]
    for x,targets in zip((2,2.25,2.4,2.5),expected):
        j = station(o,1,x)
        z,w,points = paired(o,j,16)
        selected = z[:len(w)]<.5*ell
        for dose,target in zip((-2,0,1,2),targets):
            l,u = [evaluate(p,s,dose*1.e6) for p in points]
            split = product(s.f[j],l,u)
            delta = w[selected]@split["delta"][:len(w)][selected]/(.5*ell)
            i = -2*len(offsets)
            shear = sum(u[k][i]-l[k][i] for k in ("load_shear","load_diagonal"))/1.e6
            reaction = s.f[j]*(u["R"][i]-l["R"][i])/1.e6
            assert abs(delta-target)<2.e-5,(delta,target)
            if dose==2 and x==2.25:
                assert abs(shear-.6990)<.0001 and abs(reaction-.6751)<.0001
            yield dict(xi_ell=o.x.x[j]/ell,P_MPa=dose,mean=delta,expected=target,
                       error=abs(delta-target),contrast_MPa=shear,return_MPa=reaction)


def patch(dest):
    exact()
    save(dest/"passive.csv",list(frozen()))
    rows = []
    for name in ("3_f_0_split","3_p_0","4_p_0","3_p_0_q","3_p_1","3_m_-1","3_p_-1"):
        rows.extend(intact(name))
        print(name,rows[-1],flush=True)
    save(dest/"intact.csv",rows)


if __name__=="__main__":
    patch(Path(sys.argv[1]))
