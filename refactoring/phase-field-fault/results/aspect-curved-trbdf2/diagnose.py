"""Reproduce the first unmodified search failure and expose pivot crossings."""
import numpy as np
from stages import ActivationPlane, Equations, Coupled, root, table, tips, peak, restore, partition


class Log(Coupled):
    solve = Equations.solve
    def evaluate(self,parent,u,d,shear,h,base):
        out = super().evaluate(parent,u,d,shear,h,base)
        rm,rd,f,speed,data = out
        o = self.domain
        free = self.allowed & ((d>parent.d)|(rd<-.5*o.tol))
        i = int(np.argmax(abs(rd/o.tol)*free))
        self.d = d.copy()
        self.worst = i
        self.steps.append(dict(iteration=self.iterations,row=i,ratio=abs(rd[i]/o.tol[i]),
                               residual=rd[i],increment=d[i]-parent.d[i],force=f[1218],
                               **{f"r{j}":rd[j]/o.mass[j] for j in tips},
                               **{f"d{j}":d[j]-parent.d[j] for j in tips}))
        return out

    def correction(self,rm,rd,data,free):
        u,delta = super().correction(rm,rd,data,free)
        self.steps[-1].update(correction=self.corrections,free=int(free[self.worst]))
        for i in tips:
            if free[i]:
                self.steps[-1][f"change{i}"] = delta[free[:i].sum()]
        return u,delta


if __name__=="__main__":
    domain = ActivationPlane()
    solver = Log(domain)
    solver.steps = []
    folder = root/"failed/e8"
    old = restore(folder/"step007.npz",domain)[0][1]
    end = partition("e8",restore(folder/"start.npz",domain)[0][1].time)[-1]
    try:
        solver.trial(old,end,[])
    finally:
        table(root/"pivot.csv",solver.steps)
