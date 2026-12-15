"""One-sided virgin damage variations and line errors at common physical x."""
import numpy as np
from scipy.optimize import brentq

import reference as r
from audit import peak


def line_breaks(t):
    nodes = np.linspace(.125,.875,t.e+1)
    v = t.vertices[:,0]
    i = np.where(v[1:]*v[:-1]<0)[0]
    zeros = [] if t.cut else nodes[i]+.75/t.e*v[i]/(v[i]-v[i+1])
    return np.unique(np.r_[np.linspace(0,1,t.n+1),nodes,zeros,t.stations[:,0],r.breaks])


def variation(t, left, right, order):
    """B1(x) B1(y) on a virgin rectangle. Exact y moments with Q4.
    The support meets intact material on every side. There are no jump or
    gradient contributions to the first variation from the frozen band.
    """
    x,dx = r.split(left,right,line_breaks(t),order)
    y,dy = r.gauss(4)
    a = r.half_band
    y = (np.arange(t.n//16)[:,None]+y)/t.n
    eta,xi = y/a,(x-left)/(right-left)
    area = (2*eta*(1-eta)*dy/t.n)[:,None,:]*(2*xi*(1-xi)*dx)[None,:,None]
    np.testing.assert_allclose(area.sum(),(right-left)*a/9,rtol=2.e-12)
    _,_,f,outer = t.sample(x)
    true = r.physical(x)[1]

    def integrate(reaction):
        mean = np.sum(area*reaction)/area.sum()
        var = np.sum(area*(reaction-mean)**2)/area.sum()
        action = r.K*np.sum(area*(1-((r.prestress-reaction)/r.strength)**2))
        onset = mean+np.sqrt(r.strength**2-var)
        return action,onset

    # The FE shear perturbation in virgin rock enters the test too.
    return (*integrate(f[None,:,None]-outer), *integrate(true[None,:,None]))


def damage(t):
    zero = brentq(lambda s:r.physical(s)[1]-10.e6,r.front,r.front+r.rise,xtol=2.e-15)
    fast = brentq(lambda s:r.physical(s)[0]-1.e-6,r.front,r.front+r.rise,xtol=2.e-15)
    for name,location in (("support",r.front),("damage",zero),("reference_speed",fast)):
        for kind,width in (("fixed",.0125),("shrinking",.1/t.n)):
            for side in ("left","right","straddle") if name=="damage" else ("left","right"):
                left = location-width*dict(left=1.,right=0.,straddle=.4995)[side]
                right = left+width
                coarse = variation(t,left,right,6)
                value,onset,target,critical = variation(t,left,right,16)
                quadrature = max(abs(coarse[0]-value),abs(coarse[2]-target))
                error = abs(value-target)
                yield dict(case=t.case.name,accepted=int(t.returned),n=t.n,front=name,x_m=location,
                           span=kind,width_m=width,side=side,raw_J_m=value,reference_J_m=target,
                           error_J_m=error,quadrature_J_m=quadrature,onset_Pa=onset,target_Pa=critical,
                           wrong=int(np.signbit(value)!=np.signbit(target)),
                           resolved=int(abs(target)>error+quadrature),projected=0)


def line_metrics(t, order):
    # Split at every FE and age knot. Independent quadrature is also used
    # for the continuous field error and the work at returned fixed ages.
    x,ds = r.split(.125,.875,line_breaks(t),order)
    v0,f0 = r.physical(x)
    b,v,f,_ = t.sample(x)
    rms = lambda a: np.sqrt(ds@(a*a)/.75)
    ages = r.advance(v0,r.incoming(x),2*r.h)
    parent = np.interp(x,t.stations[:,0],t.age)
    end = r.advance(t.stations[:,5],t.age,2*r.h)
    theta = np.interp(x,t.stations[:,0],end)
    # Bias due to interpolation of incoming ages at *fixed* free load.
    _,exact_age = r.signed(b,r.incoming(x))
    _,reconstructed_age = r.signed(b,parent)
    reaction = r.resistance(v,parent)
    y,dy = r.gauss(4)
    X,Y = r.basis(y)[0],r.basis(y)[0]
    z = np.einsum('abkij,iy,jx->abkxy',t.z,Y,X,optimize=True)
    phi,grad,_ = r.profile((np.arange(t.n)[:,None]+y)/t.n)
    p,dp,_ = r.normal((np.arange(t.n//2)[:,None]+y)/t.n)
    z[:,:,0] -= r.amplitude/r.G*dp[:,None,None,:]*phi[None,:,:,None]
    z[:,:,1] += r.amplitude/r.G*p[:,None,None,:]*grad[None,:,:,None]
    norm = np.sqrt(2*np.sum(z**2@dy@dy)/t.n**2)
    return dict(z_rms_m=norm,rate_rms_m_s=rms(v-v0),traction_rms_Pa=rms(f-f0),
                rate_max_m_s=peak(v-v0),traction_max_Pa=peak(f-f0),
                inactive_Pa=peak(f[x<r.front]),negative_m_s=max(0.,-np.min(v)),
                age_rms_s=rms(theta-ages),age_only_Pa=rms(exact_age-reconstructed_age),
                point_balance_m_s=rms(v+r.C*f-b),point_law_Pa=rms(f-reaction),
                exact_J_m=2*r.h*(ds@(v0*f0)),line_J_m=2*r.h*(ds@(v*f)),
                law_J_m=2*r.h*(ds@(v*reaction)))


def metrics(t, row):
    lo = line_metrics(t,6)
    hi = line_metrics(t,12)
    return dict(case=t.case.name,accepted=int(t.returned),n=t.n,edges=t.e,order=t.q,
                stations=len(t.age),MPa=t.amplitude/1.e6,**hi,
                work_J_m=row["quadrature_J_m"],stations_J_m=row["station_J_m"],
                quadrature_J_m=max(abs(hi[key]-lo[key]) for key in ("line_J_m","law_J_m","exact_J_m")),
                rate_quadrature_m_s=abs(hi["rate_rms_m_s"]-lo["rate_rms_m_s"]),
                traction_quadrature_Pa=abs(hi["traction_rms_Pa"]-lo["traction_rms_Pa"]))
