"""Isolate cancellation in the penalty matrix at the first disputed row."""
from fractions import Fraction
from pathlib import Path
import sys

import numpy as np

from driver_checks import Continuation, G, frames, magnitude, modulus, surface_rows, wide, write
from damage_reference import density, ell, penalty


def exact_stiffness(o,b,k):
    """Integrate the increment on the cell and its neighbors by exact fractions."""
    mass = np.array([[6,3,1],[3,4,3],[1,3,6]])*Fraction(1,30)
    gradient = np.array([[4,-2,-2],[-2,4,-2],[-2,-2,4]])*Fraction(1,3)
    y,x,i,j = np.unravel_index(k,(o.ny,o.nx,3,3))
    cells = b.reshape(o.ny,o.nx,3,3)
    def normal_contribution(cells,y,x,i,j):
        m,d,p = [np.vectorize(Fraction,otypes=[object])(cell) for cell in cells[y-1:y+2,x]]
        result = gradient[i]@d@mass[j]
        # For each face take the variation of the jump penalty and of
        # both consistency terms with respect to this particular test.
        for left,right,sign in [(m,d,-1),(d,p,1)]:
            jump = left[-1]-right[0]
            slope = left[-1]-left[-2]+right[1]-right[0]
            if i==1:
                result += sign*(jump@mass[j])
            if i==1+sign:
                result += sign*(((int(penalty)-1)*jump-slope)@mass[j])
        return result
    ratio = Fraction(o.x.h/o.y.h)
    total = ratio*normal_contribution(cells,y,x,i,j)
    total += normal_contribution(cells.transpose(1,0,3,2),x,y,j,i)/ratio
    value = Fraction(2*density*ell**2)*total
    return wide(value.numerator)/wide(value.denominator)


def check(root):
    s = Continuation(root/"input",8,"strength")
    p,rows,_,t,_ = next(frames(s,root/"main/8-strength/coupled-239616.bin"))
    k = 1332
    d = s.d0+s.N@p.b
    tau = (t.reshape(-1,s.ns)-p.x[-s.ns:]*G).ravel()
    drive = magnitude*(1+3*d)/(1-d)**3*tau**2/(2*modulus)
    rhs = (s.N.T@(s.op.w*drive))[k]
    exact = exact_stiffness(s.op,p.b,k)
    direct = surface_rows(s,p.b)[k]-rhs
    closed = s.surface0[k]+exact-rhs
    # The quadrature version uses the actual binary64 nodes and weights.
    # Keep that representation error separate from matrix cancellation.
    assert max(abs(closed),abs(direct))<s.tol
    row = dict(nx=8,law="strength",q=3.640625,k=k,tolerance=s.tol,cpp=rows[k],
               assembled=s.surface0[k]+(s.L@p.b)[k]-rhs,direct=direct,rational=closed,
               quadrature_gap=direct-closed,incoming=s.surface0[k],stiffness=exact,driving=rhs)
    write(root/"data/roundoff.csv",[row])


if __name__=="__main__":
    check(Path(sys.argv[1]))
