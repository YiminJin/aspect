"""Private L continuation from the checked onset, with reflected physical history."""
from pathlib import Path
import sys
import numpy as np

from common import save, check, G, eta, compliance
from slab import Slab, energy, beta


def solve(s,tag,history):
    D = s.old.copy()
    for iteration in range(50):
        a = s.evaluate(D,tangent=True)
        r,J = a["r"],a["J"]
        pg = D-np.clip(D-r/s.mass,s.old,s.upper)
        i = np.argmax(abs(pg))
        history.append(dict(**tag,iteration=iteration,kkt=abs(pg[i]),row=i,
                            residual=r[i],min_row=min(r/s.mass),V=a["V"],max_mid=max(D)))
        if abs(pg[i])<5.e-10:
            return a
        # Stage 7 fixed-row Newton iteration. The stiffness scale varies
        # like ell^2 / cell width, while the check always uses row mass.
        trial = D-r/(4*s.ell**2*s.n)
        low = trial<=s.old
        high = trial>=s.upper
        free = ~(low|high)
        step = np.where(low,s.old-D,np.where(high,s.upper-D,0.))
        if free.any():
            step[free] = np.linalg.solve(J[free][:,free],(-r-J@step)[free])
        D = np.clip(D+step,s.old,s.upper)
    return None


def spring(d,a,ell):
    active = d>0
    assert np.all(a[~active]==0.)
    e = np.zeros_like(d)
    e[active] = .5*G*a[active]**2/compliance(d[active],ell)
    return e


def accept(s,a,tag,differences):
    D,r = a["mid"],a["r"]
    t,q,am = a["t"],a["q"],a["a"]
    w = s.w
    dp,tp,ap = 2*D-s.old,2*t-s.tn,2*am-s.an
    assert np.all((D>=s.old)&(D<s.upper)) and np.all((dp>=s.old)&(dp<1))
    free = D>s.old
    free_error = max(abs(s.Kf*r[free]),default=0.)
    reaction = min(s.Kf*r[~free],default=0.)
    assert free_error<1.e-10 and reaction>=-1.e-10
    fd_error = 0.
    if free.any():
        direction = (D-s.old)*np.cos(np.arange(len(D))/s.n)
        action = a["J"]@direction
        tolerance = 1.e-10+1.e-9*max(abs(action))
        for dtype in (float,np.longdouble):
            for eps in (1.e-3,1.e-4,1.e-5):
                plus,minus = [s.evaluate(D.astype(dtype)+sign*eps*direction) for sign in (1,-1)]
                fd = (plus["r"]-minus["r"])/(2*eps)
                errors = abs(fd-action)
                differences.append(dict(**tag,precision=np.dtype(dtype).name,eps=eps,
                                        error=max(errors),worst=np.argmax(errors),limit=tolerance))
                if eps==1.e-4 and dtype==np.longdouble:
                    fd_error = max(errors)
                    assert fd_error<tolerance,(tag,fd_error,tolerance)
    else:
        assert np.array_equal(dp,s.old)
    mechanical = s.mechanics(a)
    phase = s.P@dp
    old = s.P@s.old
    assert np.all(phase>=old)
    increment = phase-old
    change = spring(phase,ap,s.ell)-spring(old,s.an,s.ell)
    bulk = w@(tp**2-s.tn**2)/(2*G)
    surface = energy(dp,s.ell)-energy(s.old,s.ell)
    loss = s.dt*(w@(t*t))/eta
    spring_loss = s.dt*G/eta*(w@((t-a["f"])*am))
    friction = s.dt*beta*a["V"]**2
    defect = mechanical["body"]+mechanical["wall"]-bulk-w@change-surface-loss-spring_loss-friction
    remainder = w@((t-a["f"])*(ap-s.an)-change-a["Y"]*increment)
    obstacle = s.Kf*r@(dp-s.old)
    check(obstacle,surface-w@(a["Y"]*increment))
    corrected = defect-remainder+obstacle
    check(corrected,0.)
    # For a constant dead load the reflected stress can carry a parasitic
    # alternating component. Test with the continuous Q2 bubble 1-4z^2.
    probe = 1-4*s.z**2
    def equilibrium(stress):
        return s.w@(-8*s.z*stress-probe*s.body)
    old_error,stage_error,end_error = map(equilibrium,(s.tn,t,tp))
    check(stage_error,0.)
    check(old_error+end_error,0.)
    return dict(old_force_error=old_error,mid_force_error=stage_error,end_force_error=end_error,
                peak_rate=max(abs(q)),peak_gradient=max(abs(a["g"])),free=sum(free),free_error=free_error,reaction=reaction,fd_error=fd_error,
                peak=max(dp),wall_phase=dp[-1],min_inc=min(increment),integral=w@increment,
                V=a["V"],**mechanical,bulk=bulk,spring=w@change,surface=surface,loss=loss,
                spring_loss=spring_loss,friction=friction,defect=defect,remainder=remainder,
                obstacle=obstacle,corrected=corrected),(dp,tp,ap)


def main(root,dest):
    rows,history,differences = [],[],[]
    for n in (32,64,128):
        for family in ("uniform","concentrated"):
            for steps in (1,2,4,8,16):
                s = Slab(n,.25)
                s.loading(family)
                s.dt = .5/steps
                for i in range(steps):
                    tag = dict(n=n,family=family,steps=steps,step=i+1,dt=s.dt,end=(i+1)*s.dt)
                    a = solve(s,tag,history)
                    if a is None:
                        print("Stalled",tag,history[-1])
                        break
                    result,endpoint = accept(s,a,tag,differences)
                    rows.append(dict(**tag,kkt=history[-1]["kkt"],corrections=history[-1]["iteration"],**result))
                    if steps<=2 and n<=64:
                        label = f"{family}_{steps}_{i}"
                        with (root/f"accepted-0.25-{n}.txt").open("w" if label=="uniform_1_0" else "a") as out:
                            s.export(out,label,a)
                    s.parent(*endpoint)
                    if i+1==steps:
                        print(n,family,steps,result["wall_phase"],a["V"])
    save(dest,"advance",rows)
    save(dest,"iterations",history)
    save(dest,"actions",differences)
    assert len(rows)==186


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
