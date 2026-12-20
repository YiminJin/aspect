"""Independent pivot test on the corrected map. Compare the original probe script separately."""
import csv
from time import perf_counter

from activation_plane import ActivationPlane
from windows import root, tips, keys
import numpy as np
from evolution import restore, Equations
from response import audit, table


class Reversed(Equations):
    exchanged = False

    def pivot(self,free,lower,d,rd,length):
        priority = rd.copy()
        if not self.exchanged and free[tips].all():
            priority[tips] = rd[[4007,3689,3768,4086]]
            self.exchanged = True
        super().pivot(free,lower,d,priority,length)


def replay():
    # The supplied program was run against the previous independent FE code.
    records = []
    for name in ("sweep","alternate","grids","common","offset"):
        def rows(path):
            with (path/("probe-"+name+".csv")).open() as stream:
                return list(csv.DictReader(stream))
        saved,repeat = rows(root/"review/runs"),rows(root/"legacy")
        fields = ("time","upper","lower","ru","rl","peak_V","peak_f","peak_slip","slip1217","force1218","force1315")
        if name in ("common","offset"):
            fields += ("f_1304","V_1304")
        errors = dict.fromkeys(fields,0.)
        for before,after in zip(saved,repeat,strict=True):
            for field in ("j","label","stage","births","added"):
                assert float(before[field])==float(after[field])
            assert float(after["ratio"])<1 and float(after["equation"])<1.e-11 and float(after["minimum"])>=0
            for field in fields:
                if before[field]:
                    errors[field] = max(errors[field],abs(float(before[field])-float(after[field])))
        records.append(dict(run=name,count=len(saved),**errors))
    table(root/"companion.csv",records)
    print(records,flush=True)


def sweep():
    grid = ActivationPlane()
    pair,permitted = restore(root/"fe/fresh/step102.npz",grid)
    assert np.array_equal(permitted,keys)
    parent = pair[1]
    directory = root/"audit"
    directory.mkdir(exist_ok=True)
    rows = []
    for ns in (7.8125,10.,10.25,10.5,10.75,11.,12.37542):
        for method in (Equations,Reversed):
            solver = method(grid)
            start = perf_counter()
            result = solver.trial(parent,parent.time+ns*1.e-9,permitted)
            elapsed = perf_counter()-start
            if method is Reversed:
                assert solver.exchanged
            name = ("flip" if method is Reversed else "base")+str(round(ns*1.e5))
            audit(grid,name,"fe",[(1,result,[],None)],parent,permitted,directory)
            fresh = np.flatnonzero((result[0].theta>0)&(parent.theta==0))
            moving = np.flatnonzero(result[0].d>parent.d)
            expected = keys if ns<=10.5 else np.r_[1068:1154,1218:1304]
            assert np.array_equal(fresh,expected)
            rows.append(dict(run=name,ns=ns,reversed=int(method is Reversed),new=len(fresh),wall=elapsed,
                             corrections=solver.corrections,evaluations=solver.iterations,
                             **{f"moves{i}":int(i in moving) for i in tips}))
        table(root/"priority.csv",rows)


if __name__=="__main__":
    replay()
    sweep()
