"""An isolated Q1 interval. Exact return moments versus Gauss stations."""
from pathlib import Path
import sys

import mpmath as mp
import numpy as np

ten = Path(__file__).resolve().parent.parent / "entry-and-state"
sys.path.insert(0, str(ten))
from front import check, save, project, test, rule, speed, Kf

strength = 85.e6
stress = 95.e6
local = (stress/strength)**2


def primitives(v):
    """Primitives of R and vR at one second in SI."""
    star = mp.mpf("2e-6")*mp.exp(-mp.mpf(".75")/mp.mpf(".0137"))
    a = mp.asinh(v/star)
    r = mp.sqrt(v*v+star*star)
    return (959000*(v*a-r)+mp.mpf("4203173.4")*v*v/2,
            959000*((2*v*v+star*star)*a-v*r)/4+mp.mpf("4203173.4")*v**3/3)


def exact(v0, v1):
    # On [0,1] the mean and first moment determine both nodal reactions.
    with mp.workdps(70):
        a,b = mp.mpf(float(v0)),mp.mpf(float(v1))
        I,J = primitives(a)
        U,W = primitives(b)
        mean = (U-I)/(b-a)
        power = (W-J)/(b-a)
        first = (power-a*mean)/(b-a)
        return np.array([4*mean-6*first,6*first-2*mean],float),float(power)


def decision(z, f):
    """Beta(2,2) weights on [5z/8,7z/8]. Return drive and loading threshold."""
    mean = f[0]+.75*z*(f[1]-f[0])
    var = ((f[1]-f[0])*z/4)**2/20
    return ((stress-mean)**2+var)/strength**2,mean+np.sqrt(strength**2-var)


def single(z):
    mesh = np.array([0.,1.])
    v = speed*(1-z)**2*np.array([-z,1+z])
    # Integrate Q on its actual support using each affine test.
    t,w = rule(3)
    x = z+(1-z)*t
    rhs = np.array([1-x,x])@(speed*(1-z)**2*w*t)
    M = np.array([[2.,1.],[1.,2.]])/6
    numerical = np.linalg.solve(M,rhs)
    check(numerical,v)
    assert max(abs(numerical-v)) < 5.e-15*max(abs(v))
    f,power = exact(*v)
    check(v@M@f,power)
    check(rhs@f,power)
    drive,onset = decision(z,f)
    check(test(mesh,f,f,5*z/8,7*z/8)[0],drive)
    # Opposite-signed virtual rates, independent of the supplied field.
    variation = speed*np.array([.37,-.81])
    fine,_,resolved = project(mesh,v,160)
    check(fine,f)
    check(sum(resolved),power)
    check(variation@M@f,variation@M@fine)
    coarse,_,old = project(mesh,v)
    four,_ = decision(z,coarse)
    # Known split, two independent mass blocks in local coordinates.
    right = np.array([0.,(1-z)*speed])
    split_v = np.linalg.solve(M,np.array([1-t,t])@(w*t*right[1]))
    check(split_v,right,1.e-21,1.e-12)
    split_force,physical = exact(*right)
    check((1-z)*split_v@M@split_force,(1-z)*physical)
    left,_,_ = project(np.array([0.,z]),np.zeros(2))
    split,threshold = decision(z,left)
    check(split,local)
    check(threshold,strength)
    if z==.75:
        check([drive,four,power,(1-z)*physical],
              [.62819079,.61441240,2.25530157,1.58409514],1.e-8,0.)
    return dict(z=z,left_error=numerical[0]-v[0],v0=v[0],v1=v[1],f0=f[0],f1=f[1],drive=drive,four=four,
                onset=onset,raw=Kf*z/12*(1-drive),wrong=int(drive<=1.),
                paired=power,four_power=sum(old),physical=(1-z)*physical,
                split=split,split_raw=Kf*z/12*(1-split),condition=max(z,1-z)*3/min(z,1-z),
                force_error=max(abs(fine-f)),work_error=abs(power-sum(resolved)))


def positions():
    return [1.e-10,1.e-6,.001,.01]+[i/100 for i in range(5,96)]+[.99,.999,1-1.e-6,1-1.e-10]


if __name__=="__main__":
    rows = [single(z) for z in positions()]
    save(Path(sys.argv[1]),"unsplit",rows)
    print(next(r for r in rows if r["z"]==.75))
    print("Wrong signs",sum(r["wrong"] for r in rows),"of",len(rows))
