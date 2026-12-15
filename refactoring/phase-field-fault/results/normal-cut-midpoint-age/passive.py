"""Passive right-cell moments along prescribed dense active solutions."""
from pathlib import Path
import pickle
import sys
import numpy as np
from numpy.polynomial.legendre import leggauss,legvander
from scipy.integrate import solve_ivp
from scipy.sparse import bmat,diags
from coupled import Model,c,inverse,maximum,multiplier,solve,table
from section import ODE,r
from study import clock,elapsed

edge=.6875
end=.23046875


def probes(m,sol,q,tol):
    # No augmentation of the active system. At arbitrary x reconstruct
    # integrated shear I from its quadratic Legendre projection. At the
    # active abscissae I = c f + L lambda - S f in micrometres.
    ode=ODE(m)
    j=9*q
    trace=np.linspace(1.e-9,1/16-1.e-9,80)
    orders=(q,24,48)
    x=np.r_[edge-1/16+trace,edge+trace,*[edge+(1+leggauss(k)[0])/32 for k in orders]]
    cell=np.where(x<edge,8,9)
    xi=32*x-2*cell-5
    basis=legvander(xi,q-1)
    nodes,weights=leggauss(q)
    moments=legvander(nodes,q-1).T*(weights*.5)
    moments*=np.arange(1,2*q,2)[:,None]
    interpolation=np.zeros((len(x),m.size))
    strain=np.zeros_like(interpolation)
    for col in (8,9):
        cut=slice(col*q,(col+1)*q)
        interpolation[cell==col,cut]=basis[cell==col]@moments
        strain[cell==col,cut]=basis[cell==col,:3]@moments[:3]
    np.testing.assert_allclose(interpolation[160:160+q],np.eye(m.size)[j:j+q],atol=1.e-13)
    def driving(t):
        f,theta,_=ode.unpack(sol.sol(t))
        return (c*f+multiplier(t)*m.L-m.S@f), f, (m.P@theta)[j:j+q]

    # Recover g directly from I - slip. Extra copies of the native cuts
    # are prescribed their continuously interpolated active age. They must
    # recover the active force with the very same integrated shear.
    def evaluate(t,y,jac=False):
        slip=y[:len(x)]
        age=np.exp(y[len(x):2*len(x)])
        I,_,T=driving(t)
        g=(strain@I-slip)/c
        w,df,dt=inverse(g,age)
        copy,dc,_=inverse((I[j:j+q]-y[-q:])/c,T)
        if not jac:
            return np.r_[w,1/age-abs(w),copy]
        return bmat([[diags(-df/c),diags(dt*age),None],
                     [diags(np.sign(w)*df/c),diags(-1/age-np.sign(w)*dt*age),None],
                     [None,None,diags(-dc/c)]],format="csc")

    y0=np.r_[np.zeros_like(x),np.log(r.incoming(x)),np.zeros(q)]
    result=solve_ivp(evaluate,(0,end),y0,method="BDF",rtol=tol,atol=.02*tol,
                     jac=lambda t,y:evaluate(t,y,True),max_step=.001)
    assert result.success
    I,f,T=driving(end)
    integrated=strain@I
    g=(integrated-result.y[:len(x),-1])/c
    theta=np.exp(result.y[len(x):2*len(x),-1])
    poly=interpolation@f
    forced=(I[j:j+q]-result.y[-q:,-1])/c
    error=maximum(forced-f[j:j+q])
    rows=[]
    for name,values in (("native",f[j:j+q]),("sampled",forced),
                        *zip(("passive","Q24","Q48"),np.split(g[160:],[q,q+24]))):
        xi,w=leggauss(len(values))
        a,b,d=legvander(xi,2).T@(values*w/2)
        rows.append(dict(q=q,tol=tol,rule=name,p0_MPa=a,p1_MPa=b,p2_MPa=d))
    history=[dict(q=q,tol=tol,x_m=pos,I_um=i,poly_MPa=p,passive_MPa=b,age_s=a,
                  sampled_s=T[k-160] if k>=160 else "")
             for k,(pos,i,p,b,a) in enumerate(zip(x,integrated,poly,g,theta)) if k<160+q]
    details=dict(q=q,tol=tol,steps=len(result.t)-1,forced_MPa=error,
                 own_MPa=maximum(g[160:160+q]-f[j:j+q]),age_s=maximum(theta[160:160+q]-T),
                 strain_fit_um=maximum(integrated-interpolation@I))
    for name,val in (("poly_MPa",poly),("passive_MPa",g),("I_um",integrated)):
        details.update({name+"_left":val[79],name+"_right":val[80],name+"_jump":val[80]-val[79]})
    assert error<2.e-5 and details["strain_fit_um"]<1.e-10
    return details,rows,history


def main(root):
    summary,moments,profiles=[],[],[]
    for q in (4,8):
        m=Model(55,True,16,q)
        file=root/"55-offset.pkl"
        for tol in (2.e-8,1.e-10):
            start=clock()
            if q==4 and tol==1.e-10:
                sol=pickle.loads(file.read_bytes())[0]
            else:
                sol=solve(m,"BDF",tol)[0][0]
            detail,rows,data=probes(m,sol,q,tol)
            print(detail,flush=True)
            summary.append(dict(**detail,**elapsed(start)))
            moments.extend(rows)
            if tol==1.e-10:
                profiles.extend(data)
    for name,rows in (("probes",summary),("moments",moments),("traces",profiles)):
        table(root/"measure"/(name+".csv"),rows)


if __name__=="__main__":
    main(Path(sys.argv[1]))
