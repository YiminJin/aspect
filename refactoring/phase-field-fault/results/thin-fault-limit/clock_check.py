"""Separate new load-induced instability from a change in the initial row."""
from pathlib import Path
import sys
from math import exp
import numpy as np
from scipy.optimize import brentq
from slab import Slab, wall, G, beta
from common import save, check


def spring_traction(u):
    # Uniform continuum before any damage. S=t+GU and R=GU/I with I=1.
    steady = G*wall
    rate = 1+2*G/beta
    return G/beta*(steady*(1-exp(-rate*u))/rate
                   +(200-steady)*(exp(-u)-exp(-rate*u))/(rate-1))


def main(folder):
    onset = brentq(lambda u:spring_traction(u)**2/5.e5-.375,0.,.5)
    records = []
    for n in (32,64,128,256):
        s = Slab(n,.25)
        s.loading("uniform")
        surface = 1+s.K@s.old/s.mass
        for steps in (1,2,4,8,16,32,64):
            s.initial()
            s.dt = .5/steps
            h = s.dt/2
            S,R = 200.,0.
            for i in range(steps):
                Sm = (S+h*G*wall)/(1+h)
                Rm = (R+h*G/beta*Sm)/(1+h*(1+2*G/beta))
                S,R = 2*Sm-S,2*Rm-R
                a = s.evaluate(s.old)
                rows = a["r"]/s.mass
                j = np.argmin(rows)
                if min(rows)<0 or i+1==steps:
                    records.append(dict(n=n,steps=steps,onset_s=onset,sample_s=(i+.5)*s.dt,
                        first_negative=int(min(rows)<0),edge_drive=Rm**2/5.e5,
                        row=j,z_left=s.nodes[j//3],surface=surface[j],
                        drive=surface[j]-rows[j],residual=rows[j]))
                    if min(rows)<0:
                        assert -.25<=s.nodes[j//3]<.25
                    break
                s.parent(s.old,2*a["t"]-s.tn,2*a["a"]-s.an)
    save(folder,"uniform_clock",records)


if __name__=="__main__":
    main(Path(sys.argv[1]))
