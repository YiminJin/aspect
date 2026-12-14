"""Matched loads, true lower rows, line projection and admissible shape variations."""
from pathlib import Path
import sys

import numpy as np

from intact import save, close, G, Kf, H
from section import Section, surface_energy, W0, W1, dt, h, B, beta, kappa


def continuum(delta,order):
    # Independent composite integration on the seed and load panels.
    x,w = np.polynomial.legendre.leggauss(order)
    edges = np.array([-.5,-.25,0.,.125,.25,.5])
    z = (edges[:-1,None]+np.diff(edges)[:,None]*(1+x)/2).ravel()
    area = (np.diff(edges)[:,None]*w/2).ravel()
    stress = 400+delta*np.clip(8*z-1,0.,1.)
    compliance = H(np.maximum(0.,1.-4*abs(z))**2/16)
    I = area@compliance
    mean = area@(compliance*stress)/I
    V = I*mean/(kappa+beta*I)
    f = beta*V
    YL = 6*(400+delta-f)**2/G
    YR = 6*(mean-f)**2/G
    close(V+(area@stress-B*200)/kappa,W0+delta/600*(W1-W0),atol=1.e-13,rtol=0.)
    return I,mean,V,YL,YR


def onset(s,law):
    # The mechanics is affine in ramp amplitude. Each integrated phase load
    # is quadratic. Find each physical row's first positive root separately.
    zero,half,full = [s.evaluate(s.old,z,law=law) for z in (0.,300.,600.)]
    scale = Kf/s.mass
    r0,rh,r1 = [r["r"]*scale for r in (zero,half,full)]
    assert min(r0)>0.
    b = 4*(r0-rh)-(r0-r1)
    a = (r0-r1)-b
    # Tiny roundoff in a for the nearly constant lower plateau is harmless
    # in the direct evaluations used to bracket onset.
    positive = a>0.
    roots = np.full_like(a,np.inf)
    roots[positive] = 2*r0[positive]/(np.sqrt(b[positive]**2+4*a[positive]*r0[positive])+b[positive])
    j = np.argmin(roots)
    amplitude = roots[j]*600.
    low,high = [min(scale*s.evaluate(s.old,amplitude*t,law=law)["r"]) for t in (.999999,1.000001)]
    assert low>0>high
    flat = np.where(np.repeat(s.nodes[:-1]>=.25,3))[0]
    return dict(n=s.n,law=law,first_delta_Pa=amplitude,lower_bracket_Pa=low,upper_bracket_Pa=high,
                z_left=s.nodes[j//3],z_right=s.nodes[j//3+1],basis=j%3,
                first_old=s.old[j],flat_delta_Pa=min(roots[flat])*600.,
                ties=int(sum(abs(roots*600-amplitude)<1.e-6)))


def variation(s,case,delta):
    # Middle Bernstein test in the initially flat cell [.3125,.375].
    assert s.n==16
    j = 3*13+1
    test = s.phi[:,j].toarray().ravel()
    integral = s.w@test
    close(integral,1/48,rtol=1.e-13)
    assert np.all(s.z[test>0]>.25)
    U = B*h*case["V"]
    I,chi = case["I"],case["chi"]
    dI = 12*integral
    dchi = (12*test-chi*dI)/I
    exchange = U*dchi
    r = case["t"]-case["f"]-G*U/I
    work = s.w@(r*exchange)
    close(s.w@exchange,0.,atol=1.e-14)
    close(work,U*dI/I*(case["top"]-case["mean"]),atol=1.e-10)
    result = []
    for eps in (1.e-4,1.e-6,1.e-8,1.e-10):
        # Compute the energy difference without subtracting two equal
        # floating-point totals. In the old support only the normalization changes.
        Hnew = H(case["d"]+eps*test)
        added = s.w@(Hnew-H(case["d"]))
        Inew = s.w@Hnew
        anew = U*Hnew/Inew
        active = Hnew>0.
        stored = .5*G*(s.w[active]@(anew[active]**2/Hnew[active]))
        close(stored,.5*G*U**2/Inew,atol=1.e-13)
        Y = .5*G*U**2*added/(I*Inew*eps*integral)
        target = .5*G*12*(U/I)**2
        if eps==1.e-10:
            close(Y,target,atol=1.e-10,rtol=1.e-9)
        result.append(dict(delta_Pa=delta,eps=eps,Inew_m=Inew,U_m=U,stored=stored,Y_Pa=Y,
                           target_Pa=target,exchange_in_m=s.w@np.maximum(exchange,0.),
                           exchange_out_m=s.w@np.minimum(exchange,0.),reaction_work_J_m2=work,
                           reaction_density_Pa=work/integral))
    return result


def scaling_failure(s):
    # Reproduce the original unscaled dense solve by removing just the
    # equilibration from the exact same linear system in this diagnostic.
    old = s.evaluate(s.old,equilibrate=False)
    new = s.evaluate(s.old)
    rows = []
    for name,result in (("unscaled",old),("equilibrated",new)):
        w,x = s.w,s.x
        r = np.zeros(2*s.n+1)
        for j,(N,dN) in enumerate((((1-x)*(1-2*x),4*x-3),(4*x*(1-x),4-8*x),(x*(2*x-1),4*x-1))):
            np.add.at(r,2*np.repeat(np.arange(s.n),s.order)+j,w*(s.n*dN*result["t"]-N*result["body"]))
        j = np.argmax(abs(r[1:-1]))+1
        rows.append(dict(method=name,n=s.n,row=j,z_m=j/(2*s.n)-.5,residual_Pa=r[j],
                         velocity_m_s=result["V"],passes=int(abs(r[j])<=1.e-10)))
    return rows


if __name__=="__main__":
    root,dest = map(Path,sys.argv[1:])
    results,critical,variations,maps,stationary,orders = [],[],[],[],[],[]
    for n in (8,16,32,64,128,256):
        s = Section(n,8,root if n<=32 else None)
        if n<=32:
            other = Section(n,8,root,2)
            close(s.K,other.K,rtol=0.,atol=1.e-12)
        if n==128:
            save(dest,"equilibration",scaling_failure(s))
        rows = Kf*(1+s.K@s.old/s.mass)
        assert min(rows)>0
        noncusp = (s.old>0)&(s.old<.0625)
        close(rows[noncusp],.75*Kf,rtol=1.e-9,atol=1.e-10)
        close(rows[np.repeat(s.nodes[:-1]>=.25,3)],Kf,atol=1.e-10)
        stationary.append(dict(n=n,min_Pa=min(rows),max_Pa=max(rows),energy_J_m2=surface_energy(s.old,n)))
        for law in ("L","R"):
            critical.append(onset(s,law))
            if n in (8,32,128):
                for order in (4,8,10,16):
                    other = Section(n,order)
                    case = other.evaluate(other.old,law=law)
                    zflat = Kf*case["r"][-2]/other.mass[-2]
                    orders.append(dict(n=n,order=order,law=law,I=case["I"],V=case["V"],Y_Pa=Kf-zflat,
                                       top_Pa=case["top"],residual_Pa=zflat))
        original = {}
        for delta,sign in ((0.,1),(600.,1),(600.,-1)):
            I,mean,V,YL,YR = continuum(delta,64)
            close(continuum(delta,32),[I,mean,V,YL,YR],rtol=1.e-13,atol=1.e-13)
            close(I,.140185029616224,rtol=0.,atol=1.e-14)
            for law in ("L","R"):
                a = s.evaluate(s.old,delta,sign,law)
                ledger = s.diagnostics(a)
                if delta==600 and sign==1:
                    original[law] = a
                if sign==-1:
                    for key in ("t","g","q","a","V","f","top"):
                        close(a[key],-original[law][key],atol=1.e-10,rtol=1.e-9)
                    close(a["r"],original[law]["r"],atol=1.e-12)
                difference = a["q"]-a["chi"]*a["V"]
                if law=="L":
                    close(difference,H(a["d"])*(a["t"]-a["mean"])/kappa,atol=1.e-12)
                close(a["V"],I*a["mean"]/(kappa+beta*I),atol=1.e-12)
                target = sign*(400+delta*np.clip(8*s.z-1,0.,1.))
                actual = a["Y"][s.plateau].mean()
                reference = YL if law=="L" else YR
                error = np.sqrt(s.w@(a["t"]-target)**2)
                first = 3*(3*n//4)+1
                flat = Kf*a["r"][first]/s.mass[first]
                close(flat,Kf-actual,atol=1.e-10)
                assert (flat<0)==(delta>0 and law=="L")
                wrong = 6*(a["mean"]-a["f"])**2/G
                assert wrong<Kf
                if n>=128:
                    assert abs(a["V"]-sign*V)<1.e-10 and abs(actual-reference)<1.e-6 and error<.03
                if law=="L":
                    # The endpoint projection keeps the integrated strain, losing
                    # the positive weighted-variance part of stored shear.
                    Uplus = 2*B*h*a["V"]
                    loss = ledger["cohesive"]-.5*G*Uplus**2/a["I"]
                    close(loss,2*a["I"]*ledger["shear_variance"]/G,atol=1.e-12)
                else:
                    loss = 0.
                if n==16 and law=="R" and sign==1:
                    variations += variation(s,a,delta)
                if n==128 and sign==1:
                    for i,z in enumerate(s.z):
                        if i%4 != 2:
                            continue
                        maps.append(dict(delta_Pa=delta,law=law,z_m=z,t_Pa=a["t"][i],
                                         q_per_s=a["q"][i],Y_Pa=a["Y"][i],am=a["a"][i]))
                results.append(dict(n=n,law=law,delta_Pa=delta,sign=sign,exact_V=sign*V,exact_mean_Pa=sign*mean,
                                    stress_rms_Pa=error,Y_Pa=actual,exact_Y_Pa=reference,wrong_mean_Pa=wrong,
                                    flat_row_Pa=flat,minimum_row_Pa=min(Kf*a["r"]/s.mass),removed_storage=loss,**ledger))
    save(dest,"orders",orders)
    save(dest,"stationary",stationary)
    save(dest,"frozen",results)
    save(dest,"threshold",critical)
    save(dest,"variation",variations)
    save(dest,"profiles",maps)
