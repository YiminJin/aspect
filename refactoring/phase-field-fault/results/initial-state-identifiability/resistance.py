"""Independent resistance, native-label replay and clock checks. SI throughout."""
import numpy as np

from hypotheses import coupled, case, root, native
from native import wide, peak, save

a, b, eta, Dc, N = .0137, .0156, 4203173.4, 1.e-6, 6.e6


def friction(speed, theta, z=0.):
    """Signed friction excluding radiation. Call only with positive ages."""
    assert np.all(theta > 0)
    argument = speed/2.e-6*np.exp(.75/a)*(theta*10.**z)**(b/a)
    return N*a*np.arcsinh(argument)


def checked_clock(spec, seed, L, Q, V, state, h):
    live = state.theta > 0
    assert np.array_equal(live & ~seed, live & (state.birth > 0))
    travel, unit, source = native.age_parts(L, Q, V, h, live)
    B = np.where(seed, 1., spec.birth_age)*unit
    theta = B+source
    R = state.f-eta*state.V
    z = spec.z*(~seed[live])
    err = peak(R[live]-friction(state.V[live], theta[live], z))
    clock = peak(theta-state.theta)
    assert err < 1.e-4 and clock < 1.e-13 and peak(travel-state.travel) < 1.e-15
    assert not (B[~live].any() or source[~live].any() or R[~live].any())
    return travel, B, source, dict(age=clock, resistance=err)


def reference(speed, start, h, z):
    """Integrate the unit source by Gauss quadrature at fixed speed."""
    t, w = np.polynomial.legendre.leggauss(12)
    x = h*abs(speed)/Dc
    theta = start*np.exp(-x)+h/2*(w@np.exp(-np.outer(1+t,x/2)))
    return friction(speed,theta,z)+eta*speed


def slope_check():
    """Check both the midpoint inverse and endpoint diagnostic on mixed labels."""
    rows = []
    for z in (-1.,0.,1.):
        op = case("3","P",z).plane()
        seed = np.repeat(op.initial, 8)
        idx = np.r_[np.flatnonzero(seed)[-2:], np.flatnonzero(~seed)[:4]]
        shift = z*(~seed[idx])
        start = np.array([1.,1.e-6,1.,1.e-6,.4,.2])
        speed = np.array([.7,-.25,.55,-.32,0.,1.e-17])
        for h in (0., 6.25e-8):
            c = np.full(len(idx),1.e-13)
            f = reference(speed,start,h,shift)
            v, force, tangent = coupled.balance(N,start,h,c,c*f+h*speed,op.mu[idx])
            assert peak(v-speed) < 1.e-12 and peak(force-f) < 1.e-5
            for eps in (1.e-3,1.e-4,1.e-5):
                dv = eps*np.maximum(abs(speed),coupled.scale(start+h,op.mu[idx]))
                up, down = [reference(v+sign*dv,start,h,shift) for sign in (1,-1)]
                fd = (up-down)/(2*dv)
                err = peak(fd/tangent-1)
                rows.append(dict(z=z,h=h,eps=eps,slope_relative=err,
                                 speed=peak(v-speed),force=peak(force-f)))
            assert rows[-1]["slope_relative"] < 1.e-7
    return rows


def clock_identity():
    """Birth, sliding, hold, reversal and late sliding on a non-seed label."""
    rows = []
    for z in (-1.,1.):
        k = 10.**z
        B, Q, theta_i, theta_p = 1., 0., k, 1.
        for name, speed, t in (("birth",.3,0.),("sliding",1.,2.e-6),("hold",0.,8.e-6),
                               ("reversal",-1.,2.e-6),("late",1.,24.e-6)):
            x = abs(speed)*t/Dc
            B *= np.exp(-x)
            Q = np.exp(-x)*Q+t*(-np.expm1(-x)/x if x else 1.)
            theta_i = coupled.age(theta_i, np.array([speed]), t)[0]
            theta_p = coupled.age(theta_p, np.array([speed]), t)[0]
            assert abs(theta_p-B-Q) < 1.e-14 and abs(theta_i-k*B-Q) < 1.e-14
            ri = coupled.resistance(N,speed,theta_i,.75)-eta*speed
            rp = coupled.resistance(N,speed,theta_p,.75+b*np.log(10.)*z)-eta*speed
            assert abs(ri-friction(speed,k*B+Q)) < 1.e-6
            assert abs(rp-friction(speed,k*(B+Q))) < 1.e-6
            if name == "birth":
                assert abs(ri-rp) < 1.e-6
            if name == "hold":
                assert ri == rp == 0 and theta_p > rows[-1]["theta_p"]
            if name == "late":
                assert abs(rp-ri) > 2.e5
            rows.append(dict(z=z,event=name,speed=speed,h=t,B=B,Q=Q,theta_i=theta_i,
                             theta_p=theta_p,effective=k*theta_p,I=ri,P=rp))
    return rows


if __name__ == "__main__":
    save(root/"data/slope.csv", slope_check())
    save(root/"data/algebra.csv", clock_identity())
