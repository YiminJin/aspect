"""Contrast full owned C++ rows with an independent trace and volume integral."""
from pathlib import Path
import sys

import numpy as np
from numpy.polynomial.legendre import leggauss

from intact import close, save, F, H, slope, G, Kf
from section import Section, B, kappa, beta, dt, surface_energy, surface_matrix


def integrate(n,order,initial,old,mid,gradient):
    # Integrate with scalar Bernstein polynomials in physical z.
    x,w = leggauss(order)
    shape = np.column_stack(((1-x)**2/4,(1-x*x)/2,(1+x)**2/4))
    area = w/(2*n)
    d = mid.reshape(n,3)@shape.T
    dp = (2*mid-old).reshape(n,3)@shape.T
    shear = gradient[::2,None]+gradient[1::2,None]*x
    T = B*initial+kappa*shear
    mobility = F(d)/kappa
    integral = lambda a: np.sum(a@area)
    v = integral(mobility*T)/(1+beta*integral(mobility))
    a = F(d)*(T-beta*v)/G
    # Eliminate t from momentum locally. Use H' and resolved traction here.
    t = T-G*a
    Y = 12*(1+3*d)/(1-d)**3*(t-beta*v)**2/(2*G)
    row = 1/(3*n)+surface_matrix(n)@mid-((Y*area)@shape).ravel()/Kf
    stored = np.zeros_like(dp)
    active = dp>0
    stored[active] = G*(2*a[active])**2/(2*H(dp[active]))
    gamma = surface_energy(2*mid-old,n)
    return v,row,integral(stored),gamma,gamma-surface_energy(old,n)


def run(root,dest):
    checks = []
    for n in (8,16,32):
        data = iter((root/f"trials-{n}.txt").read_text().split())
        for label in data:
            order,initial = int(next(data)),float(next(data))
            read = lambda m: np.array([float(next(data)) for _ in range(m)])
            old,mid,gradient = read(3*n),read(3*n),read(2*n)
            s = Section(n,order)
            np.testing.assert_array_equal(old,s.old)
            v,r,stored,gamma,change = integrate(n,order,initial,old,mid,gradient)
            fine,y,fine_stored,_,_ = integrate(n,20,initial,old,mid,gradient)
            for ranks in (1,2):
                row = np.zeros_like(old)
                stats = []
                counts = np.zeros(len(old),int)
                local_error = 0.
                for rank in range(ranks):
                    with (root/f"replay-{n}-{ranks}/output/stage7-{rank}.txt").open() as stream:
                        for line in stream:
                            kind,name,*fields = line.split()
                            if name != label:
                                continue
                            if kind=="case":
                                stats.append(list(map(float,fields)))
                            elif kind=="row":
                                j = int(fields[0])
                                residual,mass = map(float,fields[1:])
                                counts[j] += 1
                                row[j] += residual/2
                                # Compare every unreplaced physical row, including
                                # those that will later become lower-bound rows.
                                local_error = max(local_error,abs(residual-3*n*mass*r[j]))
                assert (counts==6*n).all() and len(stats)==ranks
                rates = np.array(stats)
                assert np.isfinite(rates).all() and np.isfinite(row).all()
                close(rates[:,:2],v,atol=1.e-13,rtol=0.)
                assert min(abs(rates[:,2]))>0.
                if label in ("ramp","reverse"):
                    assert min(rates[:,11])>0
                assert max(rates[:,9])==0 and max(rates[:,10])<1.e-14
                q,power,ec,energy,difference = np.sum(rates[:,2:7],axis=0)/2
                close([q,power,ec,energy,difference],[v,beta*v**2,stored,gamma,change],
                      rtol=1.e-9,atol=1.e-10)
                close(row,r,atol=1.e-10,rtol=1.e-9)
                assert local_error<1.e-10
                pg = max(rates[:,7])
                if label not in ("frozen","off_root"):
                    assert pg<1.e-8
                else:
                    assert pg>.01
                obstacle = Kf*(r@(2*mid-2*old))
                work = np.sum(rates[:,8])/2
                close(work,obstacle,atol=1.e-10)
                if label=="off_root":
                    assert abs(work) > 1.e-4 and abs(.5*obstacle-work) > 1.e-4
                checks.append(dict(n=n,ranks=ranks,case=label,V=v,min_rank_abs_rate=min(abs(rates[:,2])),
                                   first_vertex=rates[0,0],last_vertex=rates[0,1],omitted=sum(rates[:,9]),
                                   foot_error=max(rates[:,10]),min_new_samples=min(rates[:,11]),
                                   max_row_error=local_error,max_reduced_error=max(abs(r-row)),kkt=pg,
                                   obstacle=work,friction_power_error=power-beta*v**2,storage_error=ec-stored,
                                   surface_error=energy-gamma,order20_rate_error=v-fine,
                                   order20_storage_error=stored-fine_stored,order20_row_error=max(abs(row-y))))
    assert len(checks)==30
    save(dest,"replay",checks)


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
