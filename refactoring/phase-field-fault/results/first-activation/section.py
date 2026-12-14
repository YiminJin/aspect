"""Bernstein section and a Q2 velocity solve with an unknown top traction.

Coordinates in metres, per metre of trace. Periodicity leaves only the
constant along-strike mode. Pressure is constant zero by the normal equation
and gauge. No pressure work, lift, rotation, advection or moving support.
"""
from math import fsum
from collections import defaultdict

import numpy as np
from scipy.sparse import csr_matrix, diags

from intact import G, eta, H, F, slope, Kf, close

dt, h, beta = .5, .25, 1.e5
B = eta/(eta+G*h)
kappa = G*h*B
ell = .25
k = 2*ell**2
W0, W1 = .0014620054391117042, .0024050851362321656


def surface_matrix(n):
    # Analytic volume stiffness for quadratic Bernstein polynomials.
    local = np.array([[4,-2,-2],[-2,4,-2],[-2,-2,4]])/3
    stiffness = np.kron(np.eye(n),local)
    jump = np.array([0,0,1,-1,0,0])
    flux = np.array([0,-1,1,-1,1,0])
    face = 90*np.outer(jump,jump)-np.outer(jump,flux)-np.outer(flux,jump)
    for i in range(n-1):
        j = slice(3*i,3*i+6)
        stiffness[j,j] += face
    return stiffness*k*n


def surface_energy(d,n):
    # Direct polynomial integrals and traces. Do not reuse K or the phase residual.
    left,mid,right = d.reshape(n,3).T
    a,b = 2*n*(mid-left),2*n*(right-mid)
    jump = right[:-1]-left[1:]
    volume = np.mean((left+mid+right)/3 + ell**2*(a*a+a*b+b*b)/3)
    faces = k*np.sum(45*n*jump**2-.5*(b[:-1]+a[1:])*jump)
    return Kf*(volume+faces)


def actual_surface(root,n,ranks):
    # Each C++ row occurs once. Sum all along-strike tests, divide by 2 m.
    entries = defaultdict(list)
    mass = np.zeros(3*n)
    for rank in range(ranks):
        folder = root/f"assemble-{n}-{ranks}/output"
        count = 0
        with (folder/f"stage7-{rank}.txt").open() as stream:
            for line in stream:
                if line.startswith("mass "):
                    _,i,m = line.split()
                    mass[int(i)] += float(m)/2
                    count += 1
                if line.startswith("matrix "):
                    _,i,j,a = line.split()
                    entries[int(i),int(j)].append(float(a))
        assert count>0
    K = np.zeros((3*n,3*n))
    for key,vals in entries.items():
        K[key] = fsum(vals)/2
    close(mass,1/(3*n),rtol=1.e-13,atol=0.)
    close(K,surface_matrix(n),rtol=1.e-13,atol=1.e-12)
    return mass,K


def interpolation(values,n):
    nodes = np.tile(values,(n,1))
    cells = np.repeat(np.arange(n),len(values))
    width = values.shape[1]
    columns = cells[:,None]*width+np.arange(width)
    rows = np.repeat(np.arange(len(nodes)),width)
    return csr_matrix((nodes.ravel(),(rows,columns.ravel())),shape=(len(nodes),width*n))


class Section:
    def __init__(self,n,order,root=None,ranks=1):
        assert n%8==0
        self.n,self.order = n,order
        if root is not None:
            self.mass,self.K = actual_surface(root,n,ranks)
        else:
            self.mass,self.K = np.full(3*n,1/(3*n)),surface_matrix(n)
        self.nodes = np.linspace(-.5,.5,n+1)
        # Bernstein coefficients of a square, including the exact zero cells.
        u = np.maximum(1-4*abs(self.nodes),0.)/4
        self.old = np.column_stack((u[:-1]**2,u[:-1]*u[1:],u[1:]**2)).ravel()
        self.old.setflags(write=False)
        self.upper = .5*(1+self.old)
        xi,w = np.polynomial.legendre.leggauss(order)
        x = .5*(1+xi)
        self.z = (self.nodes[:-1,None]+x/n).ravel()
        self.w = np.tile(w/(2*n),n)
        self.phi = interpolation(np.column_stack(((1-x)**2,2*x*(1-x),x*x)),n)
        self.gradient = interpolation(np.column_stack((np.ones(order),xi)),n)
        self.x = np.tile(x,n)
        self.body = (self.z>.125)&(self.z<.25)
        self.plateau = self.z>.25
        # The antiderivative of the applied body force from z to the top.
        self.integrated_body = -8*np.maximum(0.,.25-np.maximum(self.z,.125))
        self.wall_row = self.gradient.T@self.w
        close(self.phi@self.old,np.maximum(1-4*abs(self.z),0.)**2/16,atol=1.e-15)
        close(self.phi.T@self.w,self.mass,atol=1.e-15)

    def evaluate(self,mid,delta=600.,sign=1,law="L",tangent=False,equilibrate=True):
        """Solve equilibrium and the signed line equation for this trial.

        The two gradient modes on each cell determine a continuous quadratic
        velocity from its fixed lower trace. A multiplier enforces the upper
        trace. Test momentum against both gradient modes, eliminating the
        body work by integrating the prescribed body force, not the stress.
        """
        n,w,P,A = self.n,self.w,self.phi,self.gradient
        W = sign*(W0+delta/600*(W1-W0))
        initial = sign*200.
        body = -sign*8*delta*self.body
        d = P@mid
        compliant = H(d)
        I = w@compliant
        chi = compliant/I
        b = B*initial/kappa
        mu = beta/kappa
        matrix = np.zeros((2*n+2,2*n+2))
        rhs = np.zeros(2*n+2)
        # q = fraction*(g+b) + coefficient*V, stress/kappa = g+b-q.
        if law=="L":
            fraction = F(d)
            coefficient = -mu*fraction
            matrix[-2,:-2] = -A.T@(w*fraction)
            matrix[-2,-2] = 1-w@coefficient
            rhs[-2] = b*(w@fraction)
        else:
            assert law=="R"
            fraction = np.zeros_like(d)
            coefficient = chi
            matrix[-2,:-2] = -A.T@(w*chi)
            matrix[-2,-2] = w@(chi*chi)+mu+1/I
            rhs[-2] = b*(w@chi)
        matrix[:-2,:-2] = (A.T@diags(w*(1-fraction))@A).toarray()
        matrix[:-2,-2] = -A.T@(w*coefficient)
        matrix[:-2,-1] = -self.wall_row
        matrix[-1,:-2] = self.wall_row
        rhs[:-2] = A.T@(w*(sign*delta*self.integrated_body/kappa-b*(1-fraction)))
        rhs[-1] = W
        # Scale each local moment by the cell width inverse before
        # coupling it to the two domain-integrated constraints.
        if equilibrate:
            matrix[:-2] *= n
            rhs[:-2] *= n
        solution = np.linalg.solve(matrix,rhs)
        gradients = solution[:-2]
        V,top = solution[-2],kappa*solution[-1]
        g = A@gradients
        f = beta*V
        q = fraction*(g+b)+coefficient*V
        t = B*initial+kappa*(g-q)
        a = B*h*q
        force = B*initial+kappa*g-f
        mean = w@(chi*t)
        if law=="L":
            Y = slope(d)*force**2/(2*G)
        else:
            Y = .5*G*(B*h*V/I)**2*12*(1+3*d)/(1-d)**3
        residual = self.mass+self.K@mid-P.T@(w*Y/Kf)
        values = dict(mid=mid,d=d,I=I,chi=chi,V=V,top=top,mean=mean,initial=initial,body=body,
                      q=q,t=t,g=g,gradients=gradients,f=f,a=a,Y=Y,r=residual,W=W,law=law)
        if tangent:
            assert law=="L"
            # Differentiate the solved velocity, reaction and line speed at
            # the fixed parent. The derivative of q at fixed g,V is a source.
            D = diags(w*slope(d)*force/kappa)@P
            source = np.vstack(((A.T@D).toarray(),np.asarray(D.sum(axis=0)),np.zeros(3*n)))
            if equilibrate:
                source[:-2] *= n
            dx = np.linalg.solve(matrix,source)
            dforce = kappa*(A@dx[:-2])-beta*dx[-2]
            curvature = slope(d)*(3/(1+3*d)+3/(1-d)-24*(1+3*d)/(1-d)**3/(1+compliant))
            local = P.T@diags(w*curvature*force**2/(2*G*Kf))@P
            coupling = P.T@diags(w*slope(d)*force/(G*Kf))@dforce
            values["J"] = self.K-local.toarray()-coupling
        return values

    def diagnostics(self,state):
        """Independent P2 velocity-test residuals, tractions and work in SI."""
        n,w,x = self.n,self.w,self.x
        t,q,a,g,body = (state[key] for key in ("t","q","a","g","body"))
        V,f,top = state["V"],state["f"],state["top"]
        mean,chi,I = state["mean"],state["chi"],state["I"]
        grad = state["gradients"].reshape(n,2)
        u0 = np.r_[0.,np.cumsum(grad[:,0]/n)]
        close(u0[-1],state["W"],atol=1.e-12,rtol=0.)
        cell = np.repeat(np.arange(n),self.order)
        u = u0[cell]+(x*grad[cell,0]+x*(x-1)*grad[cell,1])/n
        # Continuous nodal Q2 momentum tests including both wall reactions.
        shape = np.array([(1-x)*(1-2*x),4*x*(1-x),x*(2*x-1)])
        derivative = n*np.array([4*x-3,4-8*x,4*x-1])
        assembled = np.zeros(2*n+1)
        for i in range(3):
            np.add.at(assembled,2*cell+i,w*(derivative[i]*t-shape[i]*body))
        close(assembled[-1],top,atol=1.e-10,rtol=1.e-9)
        close(assembled[0]+top+w@body,0.,atol=1.e-10)
        momentum = max(abs(assembled[1:-1]))
        assert momentum<1.e-10,momentum
        close(V,w@q,rtol=1.e-9,atol=1.e-12)
        support = state["d"]>0
        reaction = t[support]-f-G*a[support]/H(state["d"][support])
        projected = w[support]@(chi[support]*reaction)
        close(projected,0.,atol=1.e-10)
        if state["law"]=="L":
            close(reaction,0.,atol=1.e-10)
        else:
            close(q,chi*V,rtol=1.e-10,atol=1.e-14)
        # u, gradient and rate are signed. The lower wall is stationary.
        wall, volume = dt*assembled[-1]*u0[-1], dt*(w@(body*u))
        close(wall+volume,dt*(w@(t*g)),rtol=1.e-9,atol=1.e-10)
        friction = dt*(w@(f*q))
        close(friction,dt*beta*V*V,rtol=1.e-9,atol=1.e-10)
        old,mid = self.old,state["mid"]
        end = 2*mid-old
        assert np.all(end>=old) and max(end)<1.
        dp = self.phi@end
        tp = 2*t-state["initial"]
        ap = 2*a
        spring = np.zeros_like(t)
        active = dp>0
        assert np.all(ap[~active]==0)
        spring[active] = .5*G*ap[active]**2/H(dp[active])
        change = surface_energy(end,n)-surface_energy(old,n)
        drive = w@(state["Y"]*(dp-self.phi@old))
        obstacle = Kf*(state["r"]@(end-old))
        close(change-drive,obstacle,atol=1.e-10)
        bulk_change = w@(tp**2-state["initial"]**2)/(2*G)
        bulk_loss = dt*(w@(t*t))/eta
        spring_loss = dt*G/eta*(w@((t-f)*a))
        remainder = w@((t-f)*ap-spring-state["Y"]*(dp-self.phi@old))
        defect = wall+volume-bulk_change-w@spring-change-bulk_loss-spring_loss-friction
        corrected = defect-remainder+obstacle
        assert abs(corrected)<1.e-10,(defect,remainder,obstacle)
        if np.array_equal(mid,old):
            assert abs(remainder)+abs(obstacle)<1.e-10
        return dict(V=V,I=I,mean_Pa=mean,top_Pa=top,bottom_Pa=assembled[0],momentum_Pa=momentum,
                    wall=wall,body=volume,bulk_change=bulk_change,cohesive=w@spring,fracture=change,
                    bulk_loss=bulk_loss,cohesive_loss=spring_loss,friction=friction,drive=drive,
                    physical_defect=defect,remainder=remainder,obstacle=obstacle,corrected=corrected,
                    slip=dt*(w@q),absolute_slip=dt*(w@abs(q)),local_residual_Pa=max(abs(reaction)),
                    projected_Pa=projected,rate_projection=V-w@q,range_Pa=np.ptp(t[support]),
                    shape_rms=np.sqrt(w@(q-chi*V)**2),shear_variance=w@(chi*(t-mean)**2))

    def export(self,stream,name,result):
        print(name,self.order,result["initial"],file=stream)
        np.savetxt(stream,np.r_[self.old,result["mid"],result["gradients"]],fmt="%.17g")
