"""Resolve near-zero signed rates at a Gauss station between fast vertices."""
import mpmath as mp
import numpy as np

import reference as r


@mp.workdps(75)
def extended_surface(guess,linear,rhs,N,ds,age,half_step,iteration,record):
    length = len(rhs)
    stiffness = mp.matrix(linear.tolist())
    target = mp.matrix(rhs.tolist())
    speed = mp.matrix(guess.tolist())
    direct = mp.mpf(".0137")
    rows = []
    for shape,weight,theta in zip(N,ds,age):
        k = mp.exp(mp.mpf('.75')/direct)/mp.mpf('2e-6')
        i = int(np.argmax(shape>0))
        rows.append((i,mp.mpf(float(shape[i])),mp.mpf(float(shape[i+1])),mp.mpf(float(weight)),k,mp.mpf(float(theta))))

    def evaluate(x,tangent=False):
        residual = stiffness*x-target
        jacobian = stiffness.copy()
        for i,a,b,weight,base,parent in rows:
            v = a*x[i]+b*x[i+1]
            z = abs(v)*half_step/mp.mpf("1e-6")
            average = -mp.expm1(-z)/z if z else mp.mpf(1)
            theta = parent*mp.exp(-z)+half_step*average
            k = base*theta**(mp.mpf(".01")/direct)
            change = -parent*z*mp.exp(-z)+half_step*(mp.exp(-z)-average)
            t = weight*(959000*mp.asinh(v*k)+mp.mpf("4203173.4")*v)
            residual[i] += a*t
            residual[i+1] += b*t
            if tangent:
                d = weight*((959000+700000*change/theta)*k/mp.sqrt(1+(v*k)**2)+mp.mpf("4203173.4"))
                jacobian[i,i] += a*a*d
                jacobian[i+1,i] += a*b*d
                jacobian[i,i+1] += a*b*d
                jacobian[i+1,i+1] += b*b*d
        return residual,jacobian

    for j in range(240):
        residual,A = evaluate(speed,True)
        if mp.norm(residual,mp.inf)<mp.mpf("1e-15"):
            rounded = np.array(speed.tolist(),dtype=float).ravel()
            exact = np.array([float(a*speed[i]+b*speed[i+1]) for i,a,b,*_ in rows])
            computed = N@rounded
            traction = r.resistance(exact,age,half_step)
            stored = r.resistance(computed,age,half_step)
            worst = int(np.argmax(np.abs(traction-stored)))
            i,a,b,*_ = rows[worst]
            record.append(dict(stage="midpoint" if half_step else "endpoint",station=worst,edge=i,
                               left=mp.nstr(speed[i],50),right=mp.nstr(speed[i+1],50),
                               weight0=mp.nstr(a,40),weight1=mp.nstr(b,40),parent_s=age[worst],
                               extended_m_s=exact[worst],rounded_m_s=computed[worst],
                               extended_Pa=traction[worst],rounded_Pa=stored[worst],
                               moment_Pa_m=np.max(abs(N.T@(ds*(stored-traction))))))
            return rounded,float(mp.norm(residual,mp.inf)),iteration+j
        correction = mp.lu_solve(A,-residual)
        for half in range(180):
            trial = speed+correction*mp.mpf(".5")**half
            if mp.norm(evaluate(trial)[0]) < mp.norm(residual):
                speed = trial
                break
        else:
            raise ArithmeticError("Extended signed search stalled")
    raise ArithmeticError("Extended signed iteration limit")
