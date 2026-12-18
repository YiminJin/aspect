"""Station condensation and bound-constrained full-domain Newton corrections."""
import time

import numpy as np
from scipy import sparse as sp
from scipy.sparse.linalg import splu
from sparse19 import Factor, parity

from chart import G, ell, magnitude, columns, balance, age, wide, State, peak, scale, a, b, eta


def initial(o,seconds):
    zero = np.zeros(o.ns,wide)
    live = o.initial[o.x.cell]
    return State(0.,0.,np.zeros(o.K.shape[0]),o.base,zero,zero,live.astype(float)*seconds,
                 zero,zero,np.zeros(len(o.w),wide),np.where(live,0.,np.inf))


class Mechanics:
    def __init__(self,o,compression,birth_age):
        self.o,self.N,self.birth_age = o,compression,birth_age
        self.calls = self.corrections = self.iterations = 0
        self.assembly = self.factor = self.backsolve = 0.
        self.fill = 0
        self.library = None
        self.analysis = 0.
        self.reduced = 0
        self.lift = None
        self.unconverged = None
        self.stop_cycles = False

    def evaluate(self,parent,u,d,S,h,target):
        o = self.o
        phi = o.N@d
        H = magnitude*phi*(1+phi)/(1-phi)**2
        Hp = magnitude*(1+3*phi)/(1-phi)**3
        F = H/(1+H)
        Z = S/G*o.metric.cos2+o.B@u
        c = o.integral(F*o.R)/G
        live = c > 0
        drive = o.integral(F*Z)
        f = np.zeros_like(c)
        denominator = G*c
        V = None
        if h:
            V = np.zeros_like(c)
            # An intact row has zero force. The derivative at 0+ is used
            # only for the trial search on a newly permitted column.
            theta = np.where(parent.theta > 0,parent.theta,self.birth_age)
            if live.any():
                V[live],f[live],slope = balance(self.N,theta[live],h,c[live],
                                                drive[live]-parent.slip[live])
                denominator[live] += G*h/slope
            slope0 = eta+self.N*a*np.exp((.75+b*np.log(self.birth_age+h))/a)/2.e-6
            denominator[~live] = G*h/slope0
        else:
            assert not target[~live].any()
            f[live] = (drive[live]-target[live])/c[live]
        tau = (G*Z-f[o.station]*o.R)/(1+H)
        plastic = H*tau/G
        rm = o.K@u-o.B.T@(o.w*plastic)
        rd = o.variation(d)-o.N.T@(o.w*Hp*tau**2/(2*G))
        return rm,rd,f,V,(phi,F,tau,Hp,denominator,plastic)

    def blocks(self,data,free):
        """Fixed-reaction Hessian plus one scaled row per participating station."""
        o = self.o
        phi,F,tau,Hp,denominator,_ = data
        participating = free.reshape(-1,9).any(axis=1)
        use = (F > 0) | participating[o.cell]
        station = o.station[use]
        active = np.unique(station)
        B,P = o.B[use],o.N[use][:,free].astype(float)
        phi,F,tau,Hp = (np.asarray(v[use],float) for v in (phi,F,tau,Hp))
        w = o.w[use]
        cross = Hp*(1-F)*tau/G
        Hpp = float(magnitude)*6*(1+phi)/(1-phi)**4
        drive = (Hpp-2*Hp**2*(1-F))*(tau/G)**2/2
        flux = scale(w*F,B)
        coupling = scale(w*cross,P)
        bulk = o.K-B.T@flux
        off = -B.T@coupling
        phase = o.L[free][:,free]/G-P.T@scale(w*drive,P)
        fixed = sp.bmat([[bulk,off],[off.T,phase]],format="csc")
        mass = np.asarray(o.ds[active]*denominator[active],float)
        assert np.all(mass > 0)
        integral = sp.csr_matrix((o.R[use],(station,np.arange(len(station)))),
                                 shape=(o.ns,len(station)))[active]
        Q = integral@sp.hstack([flux,coupling],format="csr")
        return fixed,scale(1/np.sqrt(mass),Q)

    def correction(self,rm,rd,data,free,reduce=False):
        self.corrections += 1
        start = time.process_time()
        fixed,border = self.blocks(data,free)
        stiff = np.asarray(abs(border).max(axis=1).toarray()).ravel() > 1.
        if stiff.any():
            fixed += border[stiff].T@border[stiff]
            border = border[~stiff]
        rhs = -np.r_[rm,rd[free]/G].astype(float)
        projection = None
        live = data[1] > 0
        if (reduce and np.array_equal(free,free[::-1]) and np.array_equal(stiff,stiff[::-1])
                and np.array_equal(live,live[::-1])):
            # The bordered reaction increments are even under central
            # inversion. This restricts the correction only. Its acceptance
            # still depends on every original equation at both ends.
            projection = sp.block_diag((self.lift,parity(free.sum())),format="csr")
            fixed = projection.T@fixed@projection
            rhs = projection.T@rhs
            R = parity(border.shape[0])
            border = R.T@border@projection/np.sqrt(2.)
            self.reduced += 1
        n = border.shape[0]
        matrix = sp.bmat([[fixed,border.T],[border,-sp.eye(n)]],format="csc")
        scaling = np.maximum(1.,abs(matrix.diagonal()))
        matrix.data /= np.repeat(scaling,np.diff(matrix.indptr))
        rhs = np.r_[rhs,np.zeros(n)]
        assembled = time.process_time()
        if self.library is None:
            lu = splu(matrix,permc_spec="MMD_AT_PLUS_A",diag_pivot_thresh=.001)
        else:
            lu = Factor(self.library,matrix)
            self.analysis += lu.analysis
        factored = time.process_time()
        self.fill = max(self.fill,lu.nnz)
        delta = lu.solve(rhs)
        delta += lu.solve(rhs-matrix@delta)
        delta /= scaling
        self.assembly += assembled-start
        self.factor += factored-assembled
        self.backsolve += time.process_time()-factored
        delta = delta[:fixed.shape[0]]
        if projection is not None:
            delta = projection@delta
        return delta[:len(rm)],delta[len(rm):]

    def stage(self,parent,previous,S,h,target,permitted):
        o = self.o
        self.calls += 1
        self.unconverged = None
        allowed = o.allowed & np.broadcast_to(permitted[None,:,None,None],o.shape).ravel()
        lower = previous.d
        d,u = lower.copy(),previous.u.copy()
        if not h:
            d += previous.d-parent.d
            u += previous.u-parent.u
        recent = []
        cycle = 0
        for iteration in range(60):
            self.iterations += 1
            rm,rd,f,V,data = self.evaluate(parent,u,d,S,h,target)
            free = allowed & ((d > lower) | (rd < -o.tol*.5))
            if peak(rm) < 2.e-18 and peak(rd[free]/o.tol[free]) < .96:
                return u,d,f,V,rd,data[-1]
            if self.stop_cycles and iteration>=5:
                # End a failed search only. The next attempt uses the
                # unchanged parent and ordinary duration split.
                ratio = peak(rd[free]/o.tol[free])
                recent.append((free.copy(),d,u,ratio))
                recent = recent[-18:]
                cycle = repeated_search(recent)
                if cycle:
                    break
            # In the nearly singular search pivot at most one additional
            # bound per column. Always check all rows at convergence.
            stiff = np.maximum.reduceat(data[4],o.starts) < np.sqrt(np.finfo(float).eps)*ell
            for col in np.flatnonzero(stiff & free.reshape(o.shape).any(axis=(0,2,3))):
                idx = np.flatnonzero(free & np.broadcast_to(
                    (np.arange(o.nx)==col)[None,:,None,None],o.shape).ravel())
                moving = idx[d[idx]>lower[idx]]
                waiting = idx[d[idx]==lower[idx]]
                if waiting.size:
                    free[waiting] = False
                    if peak(rd[moving]/o.tol[moving]) < .96:
                        free[waiting[np.argmin(rd[waiting]/o.mass[waiting])]] = True
            while True:
                fixed = np.where(free,d,lower)
                if np.any(d != fixed):
                    rm,rd,_,_,data = self.evaluate(parent,u,fixed,S,h,target)
                du,change = self.correction(rm,rd,data,free,self.lift is not None and iteration < 5)
                new = lower.copy()
                new[free] = d[free]+change
                crossing = new < lower
                if not crossing.any():
                    break
                free[crossing] = False
            if new.max() >= 1:
                raise ArithmeticError("phase singularity")
            u,d = u+du,new
        self.unconverged = dict(pressure_and_displacement=u,phase=d,obstacle=lower,
                                shear=S,h=h,permitted=permitted,
                                target=target if target is not None else np.array([]))
        if cycle:
            raise ArithmeticError(("Newton cycle",cycle,iteration+1,S,h,peak(rm),
                                   peak(rd[free]),np.argmax(abs(rd)*free)))
        raise ArithmeticError(("Newton",S,h,peak(rm),peak(rd[free]),np.argmax(abs(rd)*free)))

    def trial(self,parent,time,S,release=None):
        o = self.o
        h = .5*(time-parent.time)
        permit = columns(parent.d,o)
        if release is not None:
            permit |= release
        Sm = .5*(parent.shear+S)
        u,d,f,V,rm,Am = self.stage(parent,parent,Sm,h,None,permit)
        live = columns(d,o)[o.x.cell]
        birth = np.where(live & (parent.theta==0),parent.time,parent.birth)
        theta = np.where(parent.theta>0,parent.theta,self.birth_age)
        # Local variation counts each half separately, including cancellation.
        phi = o.N@parent.d
        H = magnitude*phi*(1+phi)/(1-phi)**2
        An = H/(1+H)*(parent.shear/G*o.metric.cos2+o.B@parent.u-o.R*parent.f[o.station]/G)
        def state(t,load,u,d,f,speed,local):
            return State(parent.time+t,load,u,d,f,speed,np.where(live,age(theta,V,t),0.),
                         parent.slip+t*V,parent.travel+t*abs(V),local,birth)
        mid = state(h,Sm,u,d,f,V,parent.local+abs(Am-An))
        u,d,f,_,re,Ae = self.stage(parent,mid,S,0.,parent.slip+2*h*V,columns(d,o))
        speed = np.zeros_like(V)
        if live.any():
            speed[live] = balance(self.N,age(theta,V,2*h)[live],0.,np.ones(live.sum()),f[live])[0]
        end = state(2*h,S,u,d,f,speed,mid.local+abs(Ae-Am))
        return mid,end,rm,re


def repeated_search(recent):
    """Require three repetitions far outside tolerance, in full corrections."""
    def same(a,b):
        return (min(a[3],b[3])>1.e6 and abs(a[3]-b[3])<1.e-8*a[3]
                and np.array_equal(a[0],b[0]) and peak(a[1]-b[1])<1.e-13
                and peak(a[2]-b[2])<1.e-13)
    for p in range(1,len(recent)//3+1):
        if all(same(recent[-i],recent[-i-p]) for i in range(1,2*p+1)):
            return p
    return 0
