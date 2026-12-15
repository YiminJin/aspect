"""Independent high precision Newton solve in all four physical rates.
Use actual rounded b,K and exact line mass. Derive Q and its derivative
from independent high precision Q8 nodes on the four panels of each edge.
"""
from pathlib import Path
import sys

import mpmath as mp
import numpy as np

from scalar_check import real, scale, slope, friction, damping, save

root=Path(sys.argv[1])
M=mp.matrix([[2,1,0,0],[1,4,1,0],[0,1,4,1],[0,0,1,2]])/6
inverse=M**-1
x,w=mp.gauss_quadrature(8,"legendre")
sites=[((j+(1+r)/2)/4,q/8) for j in range(4) for r,q in zip(x,w)]


def integrate(v):
    Q,H=mp.matrix(4,1),mp.matrix(4,4)
    for i in range(3):
        for b,weight in sites:
            a=1-b
            speed=a*v[i]+b*v[i+1]
            value=weight*friction(speed)
            d=weight*(slope/mp.sqrt(scale**2+speed**2)+damping)
            Q[i]+=a*value
            Q[i+1]+=b*value
            H[i,i]+=a*a*d
            H[i,i+1]+=a*b*d
            H[i+1,i]+=a*b*d
            H[i+1,i+1]+=b*b*d
    return Q,H


def maximum(v):
    return max(map(abs,v))


def solve(b,K,target,db):
    v=target.copy()
    for j in range(20):
        Q,H=integrate(v)
        f=inverse*Q
        residual=M*v+K*f-b
        D=inverse*H
        J=M+K*D
        if maximum(residual)<real("1.e-60"):
            return v,f,D*mp.lu_solve(J,db),mp.mnorm(J,mp.inf)*mp.mnorm(J**-1,mp.inf)
        v-=mp.lu_solve(J,residual)
    raise ArithmeticError("Independent physical solve failed")


def compare(x,y):
    return float(max(abs(a-b)/(real("1e-10")+real("1e-9")*abs(b)) for a,b in zip(x,y)))


def process(table,ranks):
    rows=[]
    for problem in range(7):
        cases=table[table[:,0]==problem]
        first=cases[0]
        b,db,target=[mp.matrix(a) for a in np.split(first[5:17],3)]
        K=mp.matrix(first[29:].reshape(4,4))
        expected=mp.matrix(4,4)
        for j in range(3):
            d=0. if problem==0 or (j==0 and problem>=2) else (.125 if problem>=2 and j==2 else .25)
            H=2*(80.e9/3)*6.e4/(85.e6**2)*d*(1+d)/(1-d)**2
            mu=H/(1+H)/(80.e9/3)
            for i in range(j,j+2):
                for k in range(j,j+2):
                    expected[i,k]+=mu/(3 if i==k else 6)
        assert maximum(K-expected)<1.e-14*maximum(expected)+mp.eps
        exact_v,exact_f,derivative,condition=solve(b,K,target,db)
        assert set(cases[:,1]) == ({0,1,2} if problem>=2 else {0})
        for method in sorted(set(cases[:,1])):
            name=("original","scaled","eliminated")[int(method)]
            states=cases[cases[:,1]==method]
            assert len(states)==5
            state=states[0]
            v,f,tangent=[mp.matrix(a) for a in np.split(state[17:29],3)]
            Q,H=integrate(v)
            D=inverse*H
            jacobian=M+K*D
            direction=mp.lu_solve(jacobian,db)
            at_trial=D*direction
            if state[3] and problem>=2:
                # At one fixed iterate round the exact tangent matrices once.
                # Test direct solution and exact row elimination separately from
                # the C++ solver's explicit inverse and nonlinear stopping rule.
                J,P,rhs=[np.array(y.tolist(),float) for y in (jacobian,D,db)]
                full=np.linalg.solve(J,rhs)
                reduced=np.column_stack([J[1:,1]-.5*J[1:,0],J[1:,2:]])
                short=np.linalg.solve(reduced,rhs[1:])
                lifted=np.vstack([-.5*short[0],short])
                difference=compare(mp.matrix(P@lifted),at_trial)
                assert difference<1
                diagnostics.append(dict(ranks=ranks,case=problem,method=name,
                    cond_inf=float(mp.mnorm(jacobian,mp.inf)*mp.mnorm(jacobian**-1,mp.inf)),
                    slow_rate=float(direction[1]),full_defect=float(2*full[0,0]+full[1,0]),
                    returned_Pa=float(tangent[0]),exact_Pa=float(at_trial[0]),
                    double_solve_Pa=float((P@full)[0,0]),reduced_Pa=float((P@lifted)[0,0]),
                    reduced_ratio=difference))
            residual=M*v+K*f-b
            law=M*f-Q
            tol=real("1.e-12")*maximum(b)
            local_v=(v[0]+v[1])/2
            local_f=(f[0]+f[1])/2
            correct=(exact_f[0]+exact_f[1])/2
            drive=lambda force: ((95.e6-force)/85.e6)**2
            # Integrated lower-bound sign across the immobile element.
            def row(force):
                return 60_000*mp.fsum(q*4*x*(1-x)*(1-drive((1-x)*force[0]+x*force[1])) for x,q in sites)
            raw,physical=row(f),row(exact_f)
            # Inspect the same Q(V) samples before and after line projection.
            # This is a work and row diagnostic only. Do not feed any of
            # these values back to the solve or re-evaluate a returned sum.
            sample_raw=60_000*mp.fsum(
                q*4*x*(1-x)*(1-drive(friction((1-x)*v[0]+x*v[1]))) for x,q in sites)
            section_power=mp.fsum(
                q*((1-x)*v[0]+x*v[1])*((1-x)*f[0]+x*f[1]) for x,q in sites)
            power_defect=mp.fdot(v,law)
            success=bool(state[3])
            fd=np.nan
            if np.all(states[:,3]):
                coarse=(states[1,21:25]-states[2,21:25])/(2.e-5)
                fine=(states[3,21:25]-states[4,21:25])/1.e-5
                fd=float(max(abs((4*fine-coarse)/3-state[25:29]))/max(1.,max(abs(state[25:29]))))
            accepted = success and compare(f,exact_f)<1 and compare(v,exact_v)<1 and compare(tangent,derivative)<1 and fd<1.e-7
            if method or problem<2:
                assert accepted
                assert compare(f,exact_f)<1 and compare(v,exact_v)<1
                assert compare(tangent,derivative)<1, (problem,compare(tangent,derivative))
                assert maximum(residual)<=tol+mp.eps and compare(M*f,Q)<1
                assert fd<1.e-7
                assert raw*physical>=0
                assert abs(power_defect)<1.e-10
                if problem==4:
                    assert drive(local_f)>1>drive(friction(local_v))
                    assert raw<0 and sample_raw<0
            rows.append(dict(ranks=ranks,case=problem,method=name,converged=int(success),
                             qualified=int(accepted),evaluations=int(state[4]),balance=float(maximum(residual)),
                             tolerance=float(tol),law=float(maximum(law)),
                             condition_inf=float(condition),rate_error=float(maximum(v-exact_v)),
                             force_error=float(maximum(f-exact_f)),force_ratio=compare(f,exact_f),
                             local_f=float(local_f),reference_f=float(correct),local_v=float(local_v),
                             local_R=float(friction(local_v)),reference_v=float((exact_v[0]+exact_v[1])/2),
                             slow=float(v[1]),fast=float(v[3]),raw=float(raw),reference_raw=float(physical),
                             point_margin=float(1-drive(local_f)),law_margin=float(1-drive(friction(local_v))),
                             station_raw=float(sample_raw),rest_raw=float(40000*(1-drive(real(0)))),
                             section_power=float(section_power),work_gap=float(power_defect),
                             fd_relative=fd,
                             tangent_ratio=compare(tangent,derivative) if success else np.nan,
                             tangent_at_trial=compare(tangent,at_trial) if success else np.nan,
                             slow_force_slope=float(tangent[0]) if success else np.nan,
                             trial_slope=float(at_trial[0]),reference_slope=float(derivative[0])))
    return rows


diagnostics=[]
rows=[]
for ranks in (1,2):
    table=np.loadtxt(root/f"reaction/cancel-8-{ranks}/matrix.txt")
    rows+=process(table,ranks)
save(root/"measure/matrix.csv",rows)
save(root/"measure/tangent.csv",diagnostics)
for row in rows[:17]:
    print(*(row[k] for k in ("case","method","converged","balance","law","force_error","local_f","raw","fd_relative")))
