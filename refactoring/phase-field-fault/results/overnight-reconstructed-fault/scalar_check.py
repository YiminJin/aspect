"""Fixed-age scalar balance with 80-decimal original, rounded and measured inputs."""
import csv
from pathlib import Path
import sys

import mpmath as mp
import numpy as np

mp.mp.dps = 80
real = mp.mpf
direct = real("0.0137")
scale = real("2e-6")*mp.exp(-real(".75")/direct)
slope = real(70_000_000)*direct
damping = real("4203173.4")
G = real(80_000_000_000)/3
m = 2*G*60_000/85_000_000**2


def friction(v):
    return slope*mp.asinh(v/scale)+damping*v


def solve(b,C):
    # Invert in y=asinh(V/scale). Positive y starts above the root.
    if not b:
        return real(0),real(0)
    a = scale*(1+damping*C)
    c = C*slope
    y = min(abs(b)/(a+c),mp.asinh(abs(b)/a))
    for i in range(90):
        residual = a*mp.sinh(y)+c*y-abs(b)
        if abs(residual)<real("1e-65")*abs(b):
            v = mp.sign(b)*scale*mp.sinh(y)
            return v,friction(v)
        y -= residual/(a*mp.cosh(y)+c)
    raise ArithmeticError((b,C))


def check(data,points,serial):
    i,d,sign,offset,B,b,C,absolute,v,f,derivative,residual,returned,travel,drive = map(real,data)
    H = m*d*(1+d)/(1-d)**2
    mu = H/((1+H)*G*B)
    unrounded_C = real(".4")*mu
    unrounded_b = unrounded_C*B*sign*offset
    analytic_v,analytic_f = solve(unrounded_b,unrounded_C)
    matched_v,matched_f = solve(b,C)
    exact = slope/mp.sqrt(scale**2+matched_v**2)+damping
    assert abs(exact/(1+C*exact)-derivative)<1.e-10+1.e-9*abs(derivative)
    assert abs(f-matched_f)<1.e-10+1.e-9*abs(matched_f)
    assert abs(v-matched_v)<=real("2.e-13")*abs(matched_v)
    assert abs((B*95.e6-f)**2/85.e6**2-drive)<1.e-13
    assert C*abs(f)<=abs(b)+abs(v+C*f-b)+mp.eps
    assert abs(C-unrounded_C)<=1.e-14*unrounded_C
    if not d:
        assert C==v==b==f==absolute==travel==0
    quad=parent=sample=bound=real(0)
    # Split the mean into rounded rule, rounded parent/strain, arithmetic
    # in the local law, local accumulation and change in reduction order.
    for row in points:
        _,_,z,w,incoming,a,increment,q,mobility,force = map(real,row)
        predictor = B*(incoming+G*increment)
        expected = mu*(predictor-G*B*a/H) if H else real(0)
        quad += w*mu*B*sign*(30_000_000*(z*z-real(1)/3)+offset)
        parent += w*expected
        sample += w*q
        bound += w*mu*(abs(predictor)+B*abs(incoming))
        assert abs(q-expected)<=2.e-14*mu*95.e6
        assert abs(mobility-mu)<=1.e-14*mu
    assert absolute<=bound*(1+1.e-14)
    assert abs(returned-v)<=2.e-14*bound
    if C:
        assert C*abs(f-analytic_f)<=abs(b-unrounded_b)+abs(C-unrounded_C)*abs(analytic_f)+abs(v+C*f-b)+mp.eps
    return {key:float(value) for key,value in dict(id=i,d=d,sign=sign,offset=offset,B=B,b=b,C=C,
        absolute=absolute,bound=bound,v=v,f=f,original_v=analytic_v,original_f=analytic_f,
        original_b=unrounded_b,quadrature=quad-unrounded_b,inputs=parent-quad,point=sample-parent,
        sum_error=serial-sample,mpi_order=b-serial,root_error=f-matched_f,
        original_error=f-analytic_f,load_error=b-unrounded_b,residual=v+C*f-b,
        return_gap=returned-v,absolute_return=travel,raw=60000*(1-drive),
        original_raw=60_000*(1-((B*95.e6-analytic_f)/85.e6)**2)).items()}


def save(path,rows):
    with path.open("w") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__=="__main__":
    root = Path(sys.argv[1])
    all_rows = []
    for ranks in (1,2):
        path = root/f"reaction/cancel-8-{ranks}"
        for v,f in np.loadtxt(path/"prescribed.txt"):
            np.testing.assert_allclose(float(friction(real(v))),f,rtol=1.e-13,atol=0.)
        data = np.loadtxt(path/"scalar.txt")
        if ranks==1:
            serial = data[:,5].copy()
        points = np.loadtxt(path/"points.txt").reshape(96,8,-1)
        for i,(test,q) in enumerate(zip(data,points)):
            row = check(test,q,real(serial[i]))
            if test[3] and test[6]:
                # Same C, same sign, same relaxation as the zero-mean control.
                first = data[i-2*(1 if test[3]<1. else 2)]
                assert test[6]==first[6] and first[3]==0.
                db = abs(test[5]-first[5])
                df = abs(test[9]-first[9])
                assert test[6]*df<=db+abs(first[11])+abs(test[11])+1.e-15*db
            all_rows.append(dict(ranks=ranks,**row))
    save(root/"measure/scalar.csv",all_rows)
    for key in ("load_error","root_error","original_error","return_gap","mpi_order","residual"):
        print(key,max(abs(r[key]) for r in all_rows))
    for row in all_rows[:96:12]:
        print(*(row[k] for k in ("d","C","b","v","f","original_raw")))
