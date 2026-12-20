"""Directional derivatives with fixed masks at both stages of actual accepted pairs."""
import numpy as np
from stages import (root, ActivationPlane, Coupled, alpha, stage_base, restore, table, peak,
                    resistance, rate_scale, eta, compression, a, b, G, Dc, keys, tips)
from activation_plane import moments


def test(o,parent,g,e,pending,step,k):
    solver = Coupled(o)
    s,previous = (g,parent) if k==0 else (e,g)
    dt = e.time-parent.time
    h = alpha*dt
    base = stage_base(parent,dt,g if k else None)
    allowed = previous.theta>0
    if k==0:
        allowed[pending] = True
    solver.restrict(allowed)
    free = s.d>previous.d
    def evaluation(u,d):
        return solver.evaluate(parent,u,d,s.shear,h,base)
    rm,rd,f,v,data = evaluation(s.u,s.d)
    fixed,border = solver.blocks(data,free)
    active = s.theta>0
    # Secant in the active phase subspace. Keep both perturbed phases
    # strictly above the same lower rows at every scale.
    dd = (s.d-previous.d)*np.cos(np.arange(len(s.d)))
    du = s.u-previous.u
    direction = np.r_[du,dd[free]].astype(float)
    line = border.T@(border@direction)
    action = fixed@direction+line
    C,D = moments(o,s)
    frozen = data[4].copy()
    frozen[active] = G*(C[active]+h/(eta+compression*a/np.hypot(v[active],rate_scale(s.theta[active]))))
    _,wrong = solver.blocks((*data[:4],frozen,data[5]),free)
    omitted = fixed@direction+wrong.T@(wrong@direction)
    velocity = v[active]
    force,slope = resistance(velocity,base.age[active],h)
    theta = s.theta[active]
    derivative = -theta*h*np.sign(velocity)/(Dc+h*abs(velocity))
    for eps in (1.e-1,1.e-2,1.e-3,1.e-4,1.e-5):
        left,right = [evaluation(s.u+z*du,s.d+z*dd) for z in (-eps,eps)]
        change = (np.r_[right[0],right[1][free]/G]-np.r_[left[0],left[1][free]/G])/(2*eps)
        def error(vector):
            return peak(change-vector)/peak(action)
        def rate_change(sign):
            vel = velocity*(1+sign*eps)
            return resistance(vel,base.age[active],h)[0],(base.age[active]+h)/(1+h*abs(vel)/Dc)
        fl,tl = rate_change(-1)
        fr,tr = rate_change(1)
        yield dict(step=step,stage=k,eps=eps,rows=free.sum(),action=peak(action),
                   error=error(action),wrong_age=error(omitted),wrong_sign=error(action-2*line),
                   phase=peak((change-action)[len(du):])/peak(action[len(du):]),
                   mixed=peak((change-action)[:len(du)])/peak(action[:len(du)]),
                   return_error=peak((fr-fl)/(2*eps)-slope*velocity)/peak(slope*velocity),
                   age_error=peak((tr-tl)/(2*eps)-derivative*velocity)/peak(derivative*velocity))


if __name__=="__main__":
    o = ActivationPlane()
    folder = root/"fe/e16"
    results = []
    for j in (1,10,11,12):
        pair,pending = restore(folder/(f"step{j-1:03}.npz" if j>1 else "start.npz"),o)
        g,e = restore(folder/f"step{j:03}.npz",o)[0][:2]
        for k in (0,1):
            results.extend(test(o,pair[1],g,e,pending,j,k))
    table(root/"derivatives.csv",results)
    # On the broader incoming ramp the age term is much easier to
    # separate from subtraction error in the assembled mixed rows.
    incoming = root/"fe/ramp"
    pair,pending = restore(incoming/"step085.npz",o)
    g,e = restore(incoming/"step086.npz",o)[0][:2]
    table(root/"ramp-tangent.csv",[row for k in (0,1) for row in test(o,pair[1],g,e,pending,86,k)])
