"""Matched surface and wall tests. The prescribed stress enters only the checks."""
from pathlib import Path
import sys
import numpy as np

from slab import Slab, energy
from common import widths, density, phase, check, save, G, kappa

families = ("uniform","fixed","concentrated")


def physical(s,a):
    ell,n = s.ell,s.n
    z,w = s.z,s.w
    H,t,f = a["H"],a["t"],a["f"]
    I = w@H
    mean = (w*H)@t/I
    variance = (w*H)@(t-mean)**2/I
    active = H>0
    U = w@a["a"]
    storage = w[active]@(G*a["a"][active]**2/(2*H[active]))
    projected = G*U**2/(2*I)
    check(storage-projected,I*variance/(2*G),1.e-13,0.)
    check(a["V"],I*(mean-f)/kappa,1.e-13,0.)
    check(U,.2*a["V"],1.e-13,0.)
    gradient = a["gradient"].reshape(n,2)
    # Both support edges have zero phase. The one-sided velocity
    # gradients there need not reproduce the limiting exact stress.
    end = int(n*(.5+ell))-1
    start = int(n*(.5-ell))
    limits = 160+kappa*np.array([gradient[start]@[1,-1],gradient[end]@[1,1]])
    amplitude = max(abs(limits-mean))
    gauss = max(abs(t[active]-mean))
    A = dict(uniform=0.,fixed=1600*ell,concentrated=600.)[s.family]
    x = z/ell
    goal = 400+A*(x if s.family=="fixed" else np.clip(x,-1,1))
    # Evaluate from the flat cell to the right of the probe.
    probe = 1.5*ell
    i = int(n*(.5+probe))
    assert s.nodes[i]==probe
    tp = 160+kappa*(gradient[i]@[1,-1])
    local = (tp-f)**2/5.e5
    restricted = (mean-f)**2/5.e5
    target = (400-400/3+(1.5 if s.family=="fixed" else 1)*A)**2/5.e5
    assert (local>1)==(target>1) and restricted<1
    check(local-restricted, (tp-mean)*(tp+mean-2*f)/5.e5)
    # Independent flat-row integral. The middle Bernstein test has mean
    # at cell center and variance dx^2/20. Stress here is affine.
    slope = 2*n*kappa*gradient[i,1]
    expected = 1-((tp-f+slope/(2*n))**2+slope**2/(20*n*n))/5.e5
    flat = 3*i+1
    rows = a["r"]/s.mass
    check(rows[flat],expected)
    weakest = np.argmin(rows)
    mechanics = s.mechanics(a)
    # Independent section cut via the actual wall reaction and body force.
    tractions = [mechanics["top"]+np.sum(w[z>bound]*s.body[z>bound]) for bound in (-ell,ell)]
    equilibrated = max(abs(np.array(tractions)-mean))
    return dict(A_equilibrated=equilibrated,I=I,V=a["V"],f=f,mean=mean,stress_rms=np.sqrt(w@(t-goal)**2),
                A_target=A,A_edge=amplitude,A_gauss=gauss,A_sampling=A*(1-max(x[active])),
                sigma=np.sqrt(variance),sigma_error=np.sqrt(variance)-A/np.sqrt(7),
                U=U,storage=storage,projected=projected,excess=storage-projected,
                excess_error=storage-projected-A*A/(14*G),Y_L=local,Y_R=restricted,
                Y_error=local-target,probe=probe,flat_row=rows[flat],flat_expected=expected,
                min_row=rows[weakest],z_left=s.nodes[weakest//3],basis=weakest%3,**mechanics)



def seed(s):
    z,w,ell = s.z,s.w,s.ell
    x = z/ell
    d = phase(density(x)/ell,ell)
    first = (1+3*d)/(1-d)**3
    second = 6*(1+d)/(1-d)**4
    dx = (x**3-x)*15/96/first
    dxx = np.where(abs(x)<1,((3*x*x-1)*15/96-second*dx**2)/first,0.)
    assert min(1-2*dxx)>=.375
    surface = 1+s.K@s.old/s.mass
    assert min(surface)>0
    actual = s.P@s.old
    assert min(actual)>=0 and max(actual)<1 and max(actual[abs(x)>1])==0
    return dict(ell=ell,n=s.n,order=s.order,band_cells=round(2*ell*s.n),
                min_coeff=min(s.old),max_coeff=max(s.old),phi_max_error=max(abs(actual-d)),
                mean_error=w@(actual-d)/ell,seed_energy=energy(s.old,ell),
                min_surface=min(surface),min_continuum_samples=min(1-2*dxx))


def main(root,folder):
    seeds,rows,sampling = [],[],[]
    for ell in widths:
        for cells,order in [(8,8),(16,8),(32,8),(64,8),(128,8),(256,8),(512,8),(1024,8),(128,12)]:
            n = int(cells/(2*ell))
            s = Slab(n,ell,order)
            seeds.append(seed(s))
            for family in families:
                s.loading(family)
                a = s.evaluate(s.old)
                info = dict(ell=ell,n=n,band_cells=cells,order=order,family=family)
                rows.append(dict(**info,**physical(s,a)))
                if cells==128 and order==8:
                    other = s.evaluate(s.old,exact_seed=True)
                    sampling.append(dict(**info,**physical(s,other)))
                if ell in (.25,.125) and n in (32,64) and order==8:
                    with (root/f"slab-{ell}-{n}.txt").open("w" if family=="uniform" else "a") as out:
                        s.export(out,family,a)
    # Changes of velocity resolution, quadrature and seed interpolation
    # are measured separately. Keep the actual signed errors as well.
    summary = []
    for reference in sampling:
        group = [row for row in rows if row["ell"]==reference["ell"] and row["family"]==reference["family"]]
        mesh = {row["band_cells"]:row for row in group if row["order"]==8}
        fine = mesh[1024]
        for key,target in (("I",1.),("V",.0013333333333333333),("mean",400.),
                           ("A_edge",fine["A_target"]),("A_equilibrated",fine["A_target"]),
                           ("sigma",fine["A_target"]/np.sqrt(7)),
                           ("excess",fine["A_target"]**2/(14*G)),
                           ("Y_L",fine["Y_L"]-fine["Y_error"]),("Y_R",.14222222222222222)):
            summary.append(dict(ell=fine["ell"],family=fine["family"],quantity=key,
                                target=target,value=fine[key],error=fine[key]-target,
                                mesh=fine[key]-mesh[512][key],order128=group[-1][key]-mesh[128][key],
                                seed128=reference[key]-mesh[128][key]))
        check(fine["V"],400/3.e5)
        check(fine["mean"],400.)
        check([fine["excess_error"],fine["Y_error"]],0.)
        check(fine["Y_R"],.14222222222222222)
    save(folder,"slab_resolution",summary)
    save(folder,"seed",seeds)
    save(folder,"onset",rows)
    save(folder,"sampled",sampling)


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
