"""Isolate the velocity discretization by eliminating momentum in the continuum.

Keep the same DGQ2 parent, surface matrix and obstacle as the weak solve.
This check is specific to the straight unit section with zero incoming strain.
"""
import csv
from pathlib import Path
import sys

import numpy as np
from scipy.sparse import diags

from intact import save, H, G, Kf, close
from section import Section, W0, W1, B, kappa, beta
from release import solve, classify


class ExactMomentum(Section):
    def evaluate(self,mid,delta,sign,tangent):
        assert tangent and sign==1
        W = W1 if delta else W0
        profile = kappa*W+B*200.+delta*(np.clip(8*self.z-1,0.,1.)-5/16)
        P,w = self.phi,self.w
        d = P@mid
        I = w@H(d)
        denominator = kappa+(kappa+beta)*I
        V = (w@(H(d)*profile))/denominator
        tau = profile-(kappa+beta)*V
        close(w@(H(d)*tau),kappa*V,atol=1.e-10)
        close(w@((profile-kappa*V-B*200.)/kappa)+V,W,atol=1.e-14)
        first = 12*(1+3*d)/(1-d)**3
        second = 72*(1+d)/(1-d)**4
        Y = first*tau**2/(2*G)
        r = self.mass+self.K@mid-P.T@(w*Y/Kf)
        coupling = P.T@(w*first*tau)
        J = self.K-(P.T@diags(w*second*tau**2/(2*G*Kf))@P).toarray()
        J += (kappa+beta)*np.outer(coupling,coupling)/(denominator*G*Kf)
        return dict(mid=mid,V=V,r=r,J=J)


def main(folder):
    with (folder/"released.csv").open() as stream:
        weak = list(csv.DictReader(stream))
    checks = []
    for n in (8,16,32,64,128,256):
        s = ExactMomentum(n,8)
        for delta in (0.,600.):
            a,steps = solve(s,s.old,delta)
            assert a is not None
            info = classify(s,a)
            row, = [r for r in weak if r["n"]==str(n) and r["order"]=="8"
                    and float(r["delta_Pa"])==delta and r["sign"]=="1"]
            checks.append(dict(n=n,delta_Pa=delta,kkt=info["kkt"],iterations=len(steps)-1,
                               wall=info["wall_phase"],V=a["V"],
                               Q2_wall_difference=float(row["wall_phase"])-info["wall_phase"],
                               Q2_V_difference=float(row["V"])-a["V"]))
    save(folder,"condensed",checks)


if __name__=="__main__":
    main(Path(sys.argv[1]))
