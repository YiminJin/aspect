"""Investigate negative unloading rows using the actual reflected lower bound."""
from pathlib import Path
import sys
from history import Slab, ramp, advance, obstacle, save

folder,out = map(Path,sys.argv[1:3])
results = []
for name,space,steps in (("base-128","Q2",(.025,.0125)),
                         ("base-4096","uniform",(.1,.05,.025,.0125,.00625)),
                         ("base-4096","Q2",(.1,.05,.025,.0125,.00625)),
                         ("fine-2048","uniform",(.1,.0125))):
    slab = Slab(folder,name,space)
    for du in steps:
        stages = []
        end,rows = ramp(slab,du,record=lambda j,old,mid,new,row: stages.append((old,mid)))
        old,last = stages[-1]
        for mode in ("wall","slip"):
            start = end["wall"] if mode=="wall" else end["U"]
            target = start*.75
            trial = slab.evaluate(end["D"],target,mode)
            test = obstacle(slab.s,trial,end["D"])
            i = test["row"] if test["wrong"] else 3*slab.s.cells//4
            k = slab.s.ids[i]
            record = dict(name=name,space=space,du=du,mode=mode,offending=i,x=slab.s.control_x[k],
                          incoming=old["D"][k],mid=last["D"][k],endpoint=end["D"][k],
                          mid_R=last["R"][i],surface=trial["surface"][i],
                          drive=trial["surface"][i]-trial["R"][i],retained_R=trial["R"][i],
                          retained_kkt=test["kkt"])
            parent = end
            for j in range(5):
                target = start*(.75 if j==0 else .5)
                try:
                    mid,test = slab.solve(parent["D"],target,mode,parent["D"].copy(),"post")
                except ArithmeticError as exc:
                    print(record,exc,flush=True)
                    break
                new,row = advance(slab,parent,mid,test,1 if j==0 else .25,"post")
                results.append(dict(**record,step=j,growth=max(new["D"]-parent["D"]),
                                    change=row["change"],local=row["local"],**test))
                parent = new
            save(out,"edge",results)
    if slab.failures:
        save(out,name+"-"+space+"-edge-trace",slab.failures)
