"""Observe the unmodified Newton and phase decisions on a failed time request."""
import sys
from time import perf_counter

import numpy as np

from hold_fe import ActivationPlane, root, checkpoint, read, peak, write, same, gamma, check_pair, recover
from common import Coupled


class Trace(Coupled):
    def evaluate(self,*args):
        result = super().evaluate(*args)
        self.mixed = peak(result[0])
        return result

    def pivot(self,free,lower,d,rd,length):
        index = np.argmax(np.where(free,abs(rd)/self.domain.tol,-1))
        pattern = free.copy()
        row = dict(correction=self.corrections,iteration=self.iterations,mixed=self.mixed,
                   worst=index,ratio=abs(rd[index])/self.domain.tol[index],reaction=rd[index],
                   limit=self.domain.tol[index],lower=lower[index],d=d[index],movement=d[index]-lower[index],
                   count=sum(free),changed=" ".join(map(str,np.flatnonzero(self.last!=free))))
        self.last = pattern
        super().pivot(free,lower,d,rd,length)
        row["removed"] = " ".join(map(str,np.flatnonzero(pattern&~free)))
        self.report.append(row)


def diagnose(o,path,more):
    start = perf_counter()
    incoming,pending,_,_ = checkpoint(o,path)
    parent = incoming[1]
    target = next(x for x in np.loadtxt(path/"targets.txt",ndmin=1).tolist() if x>parent.time)
    print("parent",parent.time,"request",target,flush=True)
    if not more:
        solver = Trace(o)
        solver.last = parent.d>incoming[0].d
        solver.report = []
        solver.incoming_stage = incoming[0]
        try:
            solver.trial(parent,target,pending)
        except ArithmeticError as failure:
            assert failure.args[0][0]=="Newton"
            print("reproduced",failure,flush=True)
        else:
            raise AssertionError("Failed to reproduce the Newton limit")
        same(checkpoint(o,path)[0],incoming)
        for row in solver.report[-5:]:
            print(row["iteration"],row["worst"],row["ratio"],row["changed"],row["removed"],flush=True)
        write(path/"iterations.csv",solver.report)
    shorter = path/"shorter.csv"
    records = read(shorter) if more else []
    previous = recover(o,parent)
    for fraction in more or (gamma,.5,.25):
        end = float(parent.time+fraction*(target-parent.time))
        candidate = Coupled(o)
        candidate.incoming_stage = incoming[0]
        try:
            pair = candidate.trial(parent,end,pending)
        except ArithmeticError as failure:
            assert failure.args[0][0]=="Newton"
            print("limit again",end,failure,flush=True)
            records.append(dict(end=end,factors=candidate.corrections,failed=1))
        else:
            for r,state,C,D,f in check_pair(o,parent,pair,previous):
                records.append(dict(end=end,factors=candidate.corrections,failed=0,stage=r["stage"],
                                    time=state.time,kkt=r["ratio"],virgin=r["minimum"],mixed=r["momentum"]))
        same(checkpoint(o,path)[0],incoming)
        write(path/"shorter.csv",records)
    print("seconds",perf_counter()-start,flush=True)


if __name__=="__main__":
    diagnose(ActivationPlane(n=int(sys.argv[2])),root/sys.argv[1],list(map(float,sys.argv[3:])))
