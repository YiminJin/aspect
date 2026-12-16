"""Unfrozen AT1 rows for the *frozen* tensor product reference."""
import numpy as np
from mixed import G, m, peak

ell = .0625
density = 60000.
penalty = 90.


class Obstacle:
    def __init__(self,op):
        self.op = op
        d = op.phase
        assert (d>=op.previous).all() and (op.previous>=0).all() and (d<1).all()
        assert d[0,0]==d[-1,-1]==0
        # Only the outer normal traces are prescribed. The two x faces
        # are natural. Every vertical jump and x derivative of D vanishes,
        # so both vertical consistency terms and its penalty are zero.
        h = op.y.h
        gradient = op.y.gradient
        k = 2*density*ell**2
        surface = density*h/3+k*((d@gradient.T)*op.dr[:4])@gradient
        left,right = np.array([-2,2,0])/h,np.array([0,-2,2])/h
        jump = d[:-1,2]-d[1:,0]
        flux = k*(penalty*jump/h-(d[:-1]@right+d[1:]@left)/2)
        surface[:-1,2] += flux
        surface[1:,0] -= flux
        surface[:-1] -= k/2*jump[:,None]*right
        surface[1:] -= k/2*jump[:,None]*left
        self.surface = surface
        self.slope = m*(1+3*op.phi)/(1-op.phi)**3
        self.mass = density*h*op.x.h/9
        self.tolerance = 1.e-10*op.x.h/3

    def rows(self,stress,force):
        op = self.op
        # H' remains m on intact flanks. Test the full area BEFORE
        # applying any sign/obstacle test. Keep each cut as a separate
        # diagnostic with a different test space and different units.
        drive = self.slope[:,None]*(stress-force)**2/(2*G)
        load = (drive*op.dr[:,None]).reshape(op.ny,4,op.nx,8)
        normal = np.einsum("jqip,qb->jbip",load,op.y.phase)
        line = self.surface[:,:,None,None]-normal
        integrated = np.einsum("jbip,pa,p->jbia",line,op.x.phase,op.ds[:8])
        return line.reshape(3*op.ny,-1),integrated.reshape(3*op.ny,-1)

    def check_transfer(self,stress,force):
        op = self.op
        line,area = self.rows(stress,force)
        d = op.phase.reshape(-1,1)
        lower = op.previous.reshape(-1,1)
        projected = abs(d-np.clip(d-area/self.mass,lower,1.))
        frozen = abs(d-np.clip(d-area/self.mass,d,1.))
        free = np.flatnonzero((d>lower).ravel())
        assert np.min(line[1:-1]) > -1.e-10 and peak(line[free])<1.e-10
        assert np.min(area[1:-1]) > -self.tolerance and peak(area[free])<self.tolerance
        assert peak(frozen[1:-1])<=peak(projected[1:-1])<5.e-10
        return dict(min_section_J_m2=float(line[1:-1].min()),free_section_J_m2=peak(line[free]),
                    min_area_J_m=float(area[1:-1].min()),free_area_J_m=peak(area[free]),
                    previous_defect=peak(projected[1:-1]),current_defect=peak(frozen[1:-1]))

    def diagnose(self,stress,force):
        line,area = self.rows(stress,force)
        free = area[1:-1]
        j,i = np.unravel_index(np.argmin(free),free.shape)
        j += 1
        op = self.op
        releasing = np.argwhere(free < -self.tolerance)
        intact = (op.phase.ravel()[1:-1,None]==0)
        return dict(line_min_J_m2=float(line[1:-1].min()),line_neg=int(np.sum(line[1:-1]<-1.e-10)),
                    min_J_m=float(area[j,i]),scaled=float(area[j,i]/self.mass),negative=len(releasing),
                    intact=int(np.sum(intact & (free < -self.tolerance))),robust=int(np.sum(free < -1.e-6*self.mass)),
                    column=i//3,row=j//3,x_basis=i%3,y_basis=j%3,
                    x_m=(i//3+.5*(i%3))*op.x.h,r_m=(j//3+.5*(j%3))*op.y.h-.25,
                    columns=" ".join(map(str,np.unique(releasing[:,1]//3)))),area

    def energy_derivative(self,stress,force,area):
        """Complex directional derivative of the frozen-stress potential.

        Arbitrary discontinuous tensor tests, including intact material.
        Analytic differentiation only. No trial state is sent to ASPECT.
        """
        op = self.op
        direction = np.random.default_rng(15).uniform(size=area.shape)
        direction[[0,-1]] = 0.
        step = 1.e-20
        d = (op.phase.reshape(-1,1)+1j*step*direction).reshape(op.ny,3,op.nx,3)

        def interpolate(y,x):
            return np.einsum("jbic,qb,pc->jqip",d,y,x).reshape(stress.shape)
        phi = interpolate(op.y.phase,op.x.phase)
        dx = interpolate(op.y.phase,op.x.gradient)
        dy = interpolate(op.y.gradient,op.x.phase)
        H = m*phi*(1+phi)/(1-phi)**2
        bulk = density*(phi+ell**2*(dx**2+dy**2))-H*(stress-force)**2/(2*G)
        energy = op.w@bulk.ravel()
        for cells,normal,parallel in ((d,op.y,op.x),(d.transpose(2,3,0,1),op.x,op.y)):
            edge = cells@parallel.phase.T
            jump = edge[:-1,2]-edge[1:,0]
            flux = edge[:-1,2]-edge[:-1,1]+edge[1:,1]-edge[1:,0]
            faces = (penalty*jump**2-2*jump*flux)/normal.h
            energy += density*ell**2*np.sum(faces*parallel.w.reshape(1,faces.shape[1],-1))
        action = np.sum(area*direction)
        error = abs(energy.imag/step-action)
        scale = np.sum(abs(area)*direction)
        assert error < 1.e-10*scale
        return dict(action_J_m=float(action),complex_error_J_m=float(error),scale_J_m=float(scale))
