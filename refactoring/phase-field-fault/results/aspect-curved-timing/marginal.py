"""Repeat the closest and mismatched sampled pairs with one tenth the row tolerance."""
from collections import defaultdict
from timing_paths import root
from probes import Probes, tighter
from trajectories import read, file, write, tips
from comparisons import tests
from stages import restore


def rerun(observer):
    states = defaultdict(set)
    clocks = defaultdict(set)
    for r in read(root/"reactions.csv"):
        if r["near"] or r["different"] or (r["ratio"]>=.5 and r["case"] in ("candidate","reference")):
            states[r["run"]].add(r["time"])
            if r["probe"]:
                clocks[r["other"]].add(int(r["other_step"]))
            else:
                states[r["other"]].add(r["time"])
    for name,times in sorted(states.items()):
        yield from tighter(observer,name,sorted(times))
    for name,probes in sorted(clocks.items()):
        _,b = tests(name)
        for j in sorted(probes):
            i = 2*j-1
            r = b.rows[i]
            parent = int(r["step"])
            initial = restore(file(name,parent),observer.o)
            observer.test(name,parent,initial,r["time"],"clock",.1)
            u = observer.stages[-1]
            for row in tips:
                yield dict(run=name,step=parent,stage=1,time=b.t[i],row=row,clock_probe=j,
                           probe=len(observer.cost),move=r[f"move{row}"],other_move=u[f"move{row}"],
                           original=r[f"r{row}"],tight=u[f"r{row}"],original_ratio=r["ratio"],
                           ratio=u["ratio"],roundoff=abs(u[f"r{row}"]-u[f"solver{row}"]),
                           force=max(abs(observer.x[-1][5]-b.x[i,5])),
                           rate=max(abs(observer.x[-1][6]-b.x[i,6])))


if __name__=="__main__":
    p = Probes("marginal")
    write("marginal",rerun(p))
    p.finish()
