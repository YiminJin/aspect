"""Wall tests for Stage 19B.2. Only virtual displacements change."""
import numpy as np
from chart import H,L,G
import operators


class Domain(operators.Domain):
    def mixed(self,order):
        super().mixed(order)
        self.nodal_test = (*self.test,self.boundary)
        # Subtract an admissible Q2 function from the actual affine lift.
        # Only the interior nodal values belong to the free test space.
        xi = np.linspace(-L,L,2*self.nx+1)
        rho = np.linspace(-H,H,2*self.ny+1)
        v = self.chart.at(xi[None,:],rho[:,None]).y.ravel()[self.free]
        self.test = -self.exx@v,1-self.eyy@v
        self.boundary = self.metric.cos2*(1-self.ay@v)+self.metric.sin2*(self.ax@v)


def action(o,state,A,dx,dy,B):
    """Full x reaction per unit imposed engineering shear, J/m."""
    u,v = np.split(state.u[:o.nu],2)
    ex,ey = o.exx@u,o.eyy@v
    pressure = o.pressure@o.pressure_nodes(state.u)
    xx = 2*G*(ex-(ex+ey)/3)-pressure
    xy = G*(o.eyy@u+o.exx@v)+state.shear
    return o.mixed_weights.astype(np.longdouble)@(xx*dx+xy*dy)-G*o.w@(A*B)


def alternate(o):
    """A different homogeneous Q2 field, nonzero divergence and shear."""
    xi = np.linspace(-L,L,2*o.nx+1)[1:-1]
    rho = np.linspace(-H,H,2*o.ny+1)[1:-1,None]
    v = (H*np.cos(1.5*np.pi*xi/L)*np.sin(np.pi*rho/H)).ravel()
    B = o.metric.cos2-o.B@np.r_[v,np.zeros(o.K.shape[0]-len(v))]
    return -o.exx@v,1-o.eyy@v,B
