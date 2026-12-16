"""One invariant stationary cut. Displacement and native state are in SI."""
import sys

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from phase import G, maximum, precision, results

# The archived 9B and 15C solvers import different private modules named
# 'section'. Keep their existing bindings, and isolate the second import.
sys.path.insert(0, str(results/"stationary-transverse-profile"))
activation_section = sys.modules.pop("section")
from mechanics import shape, fraction, c as sharp_c
from transient import Law, age
from native import real, return_rate
sys.modules["section"] = activation_section


class Cut:
    """Shared Q2 displacement with lower wall pinned and one unit of strike."""
    def __init__(self, s, H):
        self.s = s
        self.w = s.weights.astype(precision)
        self.H = H
        self.F = H/(1+H)
        self.c = self.w@self.F/G
        self.upper = self.w@H/G
        assert 0 < self.c <= self.upper and np.all(self.F<1)
        # Integrate the whole slab. The empty flanks still store bulk energy.
        x = (1+s.strain.xi.astype(precision))/2
        derivative = shape(x)[1]/s.dz
        nodes = 2*np.repeat(np.arange(s.cells), s.order)[:, None]+np.arange(3)
        self.D = sparse.csr_matrix((np.tile(derivative, (s.cells,1)).ravel(),
                                    nodes.ravel(), np.arange(0,nodes.size+1,3)),
                                   shape=(len(self.w), 2*s.cells+1))[:,1:]
        self.B = self.D.T@(self.w*self.F)
        K = self.D.T@sparse.diags(self.w*(1-self.F))@self.D
        # Solve once for a unit wall stress divided by G, once for the
        # work-adjoint resistance at constrained walls. Do not assume c is flat.
        e = np.zeros(K.shape[0], precision)
        e[-1] = 1.
        self.unit = self.refine(splu(K.astype(float).tocsc()), e)
        self.fixed = splu(K[:-1,:-1].astype(float).tocsc())
        self.response = self.refine(self.fixed, self.B[:-1]/G)
        self.J = self.B@self.unit
        self.S = self.c+self.B@self.response
        assert abs(self.unit[-1]-s.length-self.J)<1.e-13
        assert abs(self.S-s.length*self.J/(G*(s.length+self.J))) < 1.e-24
        assert self.c <= self.S <= self.upper+1.e-25

    def refine(self, factor, rhs):
        """Solve in double and form corrections from the unmodified native weak form."""
        x = np.zeros(self.D.shape[1], precision)
        for _ in range(4):
            action = self.D.T@(self.w*(1-self.F)*(self.D@x))
            defect = rhs-action[:len(rhs)]
            x[:len(rhs)] += factor.solve(np.asarray(defect, float))
        return x

    def stress_rows(self, t):
        """All free interior rows, scaled by G, and the physical wall reaction."""
        rows = self.D.T@(self.w*t)
        return rows[:-1]/G, rows[-1]

    def inventory(self, t, A):
        return self.F*(t/G+A)-A

    def storage(self, t, A):
        assert not A[self.H==0].any()
        spring = np.divide(G*A*A, 2*self.H, out=np.zeros_like(A), where=self.H>0)
        return self.w@(t*t/(2*G)+spring)

    def absolute(self, U, f=0.):
        """Stress moments for a Q2 absolute displacement at prescribed U and f."""
        effective = G*U/self.J
        strain = (self.D@self.unit)*effective/G+f/G
        A = self.F*(strain-f/G)
        return effective+f, G*(strain-A), A

    def project(self, values):
        """Cell L² projection to the affine derivatives of Q2 displacements."""
        cells = values.reshape(self.s.cells, -1)
        w, xi = self.s.strain.w, self.s.strain.xi
        return ((cells@w)[:,None]+3*(cells@(w*xi))[:,None]*xi).ravel()

    def displacement(self, strain):
        """Integrate the two projected derivative moments to shared Q2 nodes."""
        cells = strain.reshape(self.s.cells, -1)
        mean = cells@self.s.strain.w
        slope = 3*cells@(self.s.strain.w*self.s.strain.xi)
        u = np.empty(2*self.s.cells+1, precision)
        u[0] = 0.
        u[2::2] = self.s.dz*np.cumsum(mean)
        u[1::2] = u[:-1:2]+self.s.dz*(mean/2-slope/4)
        return u[1:]

    def elastic(self, t, A, delta_U):
        """Relative displacement at f=0. A physical increment uses the new J."""
        dw = self.unit*(delta_U/self.J)
        strain = self.D@dw
        da = self.F*strain
        assert abs(self.w@da-delta_U)<1.e-16
        return t+G*(strain-da), A+da, dw[-1]

    def work_pair(self, U):
        """Nonzero resistance makes the c term observable even on an elastic path."""
        f = precision(10.e6)
        T, t, A = self.absolute(U, f)
        strain = t/G+A
        rows, reaction = self.stress_rows(t)
        d = self.w@self.inventory(t, A)
        # Weak virtual work, a signed and nonconstant normal gradient.
        virtual = np.sin(np.arange(len(self.B))*0.37)*1.e-5
        line = f*(self.B@virtual)
        area = self.w@(self.F*f*(self.D@virtual))
        stored = (G*(self.w@((1-self.F)*strain**2))+self.c*f*f)/2
        error = self.storage(t,A)-stored
        assert maximum(rows)<1.e-13 and abs(reaction-T)<1.e-5
        assert abs(d/self.c-f)<1.e-5 and abs(self.w@A-U)<1.e-16
        assert abs(line-area)<1.e-10 and abs(error)<1.e-9
        wrong = sharp_c*1.e-12
        return dict(c_um_MPa=self.c*1.e12, wall_um_MPa=self.S*1.e12, upper_um_MPa=self.upper*1.e12,
                    work=line, pairing_error=line-area, energy_error=error, correct_Pa=d/self.c-f,
                    wrong_MPa=(d/wrong-f)/1.e6, wrong_slip_um=(d-wrong*f)*1.e6,
                    wrong_energy_J_m2=(wrong-self.c)*f*f/2)

    def hold_step(self, t, A, theta, h, law):
        """One signed midpoint step. Both walls are fixed, h is half the duration."""
        local = self.inventory(t,A)
        rhs = -(self.D.T@(self.w*(t/G-local)))[:-1]
        free = self.refine(self.fixed, rhs)
        drive = self.w@local+self.B@free
        f, v = resistance(law, theta, h, self.S, drive)
        # The 15C native check solves directly for signed velocity in MPFR.
        # Its API accepts the actual compliance in micrometres per MPa.
        velocity, force = return_rate(real(0), real(str(1.e6*drive)), real(str(1.e12*self.S)),
                                      real(str(theta)), real(str(law.a)), real(h))
        force_error = abs(f-precision(str(force))*1.e6)
        velocity_error = abs(v-precision(str(velocity))*1.e-6)
        assert force_error<1.e-18 and velocity_error<1.e-16
        z = free-self.response*f
        strain = self.D@z
        hq = local+self.F*(strain-f/G)
        end_t = t+2*G*(strain-hq)
        end_A = A+2*hq
        end_age = age(v*1.e6, theta, 2*h)
        midpoint = self.stress_rows((t+end_t)/2)[0]
        endpoint = self.stress_rows(end_t)[0]
        line = 2*h*f*v
        area = 2*f*(self.w@hq)
        old_f = (self.w@local)/self.c
        end_f = (self.w@self.inventory(end_t,end_A))/self.c
        assert abs((2*f-old_f)-end_f)<1.e-6
        assert abs(area-line)<1.e-11*max(1.e-12,abs(line))
        assert abs(self.w@hq-h*v)<1.e-16
        return end_t, end_A, end_age, dict(slip_m=2*h*v, local_m=2*self.w@abs(hq),
            f_Pa=abs(f), midpoint=maximum(midpoint), endpoint=maximum(endpoint),
            line=line, line_area=abs(line-area), normal_m=abs(self.w@hq-h*v),
            signed_Pa=force_error, signed_m_s=velocity_error)


def resistance(law, theta, h, S, drive):
    """Stage 15C signed A in µm/s and MPa, with the measured wall compliance."""
    scale = S*1.e12
    x = np.zeros(1)
    for _ in range(24):
        f, v, df, dv = law.midpoint(x, theta, h)
        error = h*v+scale*f-1.e6*drive
        if abs(error[0])<1.e-27:
            return precision(f[0])*1.e6, precision(v[0])*1.e-6
        x -= error/(h*dv+scale*df)
    raise ArithmeticError(error)


def hold(cut, stress, shear, steps, phase=None):
    """One physical second from a fresh finite age. No phase advance."""
    assert cut.upper*7.e11 < 1.
    law = Law(.009)
    t, A, theta = stress, shear, 1.
    energy = cut.storage(t,A)
    log = []
    for _ in range(steps):
        t, A, theta, row = cut.hold_step(t, A, theta, .5/steps, law)
        row.update(stress_Pa=maximum(t-stress), shear=maximum(A-shear),
                   energy=abs(cut.storage(t,A)-energy))
        log.append(row)
    travel = sum(abs(r["slip_m"]) for r in log)
    local = sum(r["local_m"] for r in log)
    worst = {k:max(r[k] for r in log) for k in log[0] if k not in ("slip_m","local_m","line")}
    assert travel<1.e-12 and local<1.e-12 and abs(theta-2)<1.e-10
    assert worst["midpoint"]<1.e-13 and worst["endpoint"]<2.e-12
    assert worst["energy"]<1.e-9 and worst["stress_Pa"]<1.e-5
    after = ""
    if phase is not None:
        after = min(cut.s.original_rows(phase,t,(cut.w@cut.inventory(t,A))/cut.c)[1:-1])
        assert after >= -1.e-10
    return dict(steps=steps, age_s=theta, travel_m=travel, local_m=local,
                work=sum(r["line"] for r in log), phase_min=after, **worst)
