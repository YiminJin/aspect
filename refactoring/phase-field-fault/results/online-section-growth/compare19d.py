"""Match both stages to the native archives at fixed material ID and time."""
from pathlib import Path
from types import SimpleNamespace
import json
import sys
import numpy as np
from replay19d import references, data, digest, inputs, FullSearch, recover
from material19d import restore
from auditor19d import expanded
from chart import loading, table, save, State, wide
from verify19c import bounds, lines


class Comparison:
    """One reference window. Retain the first location attaining each maximum."""

    def __init__(self,root,tag):
        self.tag = tag
        self.path = root/tag
        self.folder = references["rise" if tag=="neutral" else tag]
        self.offset = len(list((root/"rise").glob("step*.npz"))) if tag=="neutral" else 0
        self.paths = [self.path/"start.npz",*sorted(self.path.glob("step*.npz"))]
        self.spec = inputs("3_f_0_split" if tag=="flat" else "3_p_0",2 if tag=="plus" else 0)
        self.full = FullSearch(self.spec)
        self.o = self.full.o
        self.maxima = {}
        self.rows = table(self.path/"audit.csv")
        self.archive = table(self.folder/"audit.csv")
        self.events = table(self.path/"events.csv")
        self.source = table(self.folder/"events.csv")
        assert len(self.rows)==2*(len(self.paths)-1)
        config = json.loads((self.path/"manifest.json").read_text())
        assert config["spec"]==json.loads(self.spec.identity)
        if config["link"]:
            assert config["link"]==digest(root/config["source"])
        assert digest(self.paths[0])==config["start"]

    def maximum(self,k,error,index=0):
        if k not in self.maxima or self.maxima[k]["error"]<error:
            self.maxima[k] = dict(tag=self.tag,quantity=k,step=self.step,stage=self.stage,
                                  us=self.time*1.e6,index=index,error=error)

    def identical(self,key,a,b):
        if not np.array_equal(a,b):
            i = np.flatnonzero(np.asarray(a)!=np.asarray(b))[0]
            raise AssertionError((self.tag,self.step,self.stage,key,i,np.ravel(a)[i],np.ravel(b)[i]))
        self.maximum(key,0)

    def state(self,state,ids,ref,audit=True):
        self.time = state.time
        s = expanded(self.o,state,ids)
        self.identical("labels",ids,np.flatnonzero(ref.theta>0))
        for k in vars(ref):
            self.identical(k,getattr(s,k),getattr(ref,k))
        if not audit:
            return
        a,b = [recover(self.full.solver,v) for v in (s,ref)]
        for key in a:
            self.identical(key,a[key],b[key])
        # Repeat the independent line/area tests from 19C, including
        # directional work, condensed energy and the true transverse rule.
        view = SimpleNamespace(o=self.o,solver=self.full.solver,tag=self.tag,
                               times=[s.time*1.e6],end=lambda _:s)
        line = lines(view,0)
        for k in ("inventory","spring","energy","work"):
            self.maximum("line_"+k,line[k])

    def match(self,path,source,audit=True):
        physical = restore(path,self.spec,self.o)
        mid,end = loading.read(source)
        for self.stage,s,ref in (("mid",physical.mid,mid),("end",physical.end,end)):
            self.state(s,physical.labels,ref,audit)
        with np.load(source) as ref:
            for k,l in (("pending","next_release"),("targets","queue"),
                        ("bound_mid","bound_mid"),("bound_end","bound_end")):
                self.identical(k,getattr(physical,k),ref[l])
        return physical

    def bracket(self,old,physical,group):
        i = self.step
        actual = {int(r["column"]) for r in group}
        assert actual==set(np.flatnonzero(physical.pending))
        if not group:
            return
        assert len({r["hi"] for r in group})==1
        high = wide(group[0]["hi"])
        assert 0<high-physical.end.time<2.e-6*(old.targets[0]-old.end.time)
        assert 0<=min(wide(r["low"]) for r in group)<2.e-9
        assert min(wide(r["high"]) for r in group)<0
        high_ref = loading.read(self.folder/f"high{i+self.offset}.npz")
        with np.load(self.path/f"high{i}.npz") as candidate:
            self.identical("labels",candidate["labels"],physical.labels)
            for prefix,ref in zip(("mid","end"),high_ref):
                self.stage = "high_"+prefix
                fields = {k:candidate[prefix+"_"+k] for k in State.__annotations__}
                s = State(**{k:v.item() if not v.ndim else v for k,v in fields.items()})
                self.state(s,candidate["labels"],ref)
        for r in group:
            src, = [a for a in self.source if int(a["step"])==i+self.offset and a["row"]==r["row"]]
            for key in ("lo","hi","column","probes","proposed"):
                assert wide(r[key])==wide(src[key]),(key,r,src)
            # Archived bracket logs report dimensional rows (J/m).
            for key in ("low","high"):
                delta = abs(wide(src[key])/self.o.mass[int(r["row"])]-wide(r[key]))
                self.maximum("bracket_"+key,delta,int(r["row"]))
                assert delta<1.e-12,(key,r,src)

    def gates(self,s,row,src):
        self.time = s.time
        assert int(row["step"])==self.step and int(src["step"])==self.step+self.offset
        # A shortest round-trip decimal is exact only in its source dtype.
        clock = type(s.time)
        assert clock(row["time"])==s.time==clock(src["time"])
        assert int(row["components"])==1
        assert abs(float(row["P"])-self.spec.amplitude(s.time))<1.e-6
        for k,b in bounds.items():
            assert 0<=wide(row[k])<b
            self.maximum("gate_"+k,wide(row[k]))
        for k in ("bulk","spring","fracture","wall","work_S","work_P","radiation","friction","defect"):
            prior = src.get(k,src["wall"] if k=="work_S" else "0")
            delta = abs(wide(row[k])-wide(prior))
            self.maximum("legacy_"+k,delta)
            assert delta<1.e-9,(k,delta)
        for k in ("error_S","error_P"):
            self.maximum("gate_"+k,wide(row[k]))
        assert wide(row["ratio_age"])<=.43
        assert min(wide(row[k]) for k in ("dt","min_C","wall_margin"))>0

    def run(self):
        previous = None
        for i,path in enumerate(self.paths):
            self.step = i
            j = i+self.offset
            origin = self.folder/(f"step{j:04d}.npz" if j else "start.npz")
            physical = self.match(path,origin)
            if i:
                assert np.array_equal(physical.bound_mid,physical.mid.d==previous.end.d)
                assert np.all(physical.mid.d>=previous.end.d) and np.all(physical.end.d>=physical.mid.d)
                new = ~np.isin(physical.labels,previous.labels)
                assert np.array_equal(new,previous.pending[self.o.x.cell[physical.labels]])
                assert np.all(physical.end.birth[new]==previous.end.time)
                assert np.array_equal(physical.end.birth[~new],previous.end.birth)
                self.bracket(previous,physical,[r for r in self.events if int(r["step"])==i])
                for n,(self.stage,state) in enumerate((("mid",physical.mid),("end",physical.end))):
                    self.gates(state,self.rows[2*i-2+n],self.archive[2*j-2+n])
            previous = physical
        assert len(self.events)==sum(self.offset<int(r["step"])<len(self.paths)+self.offset for r in self.source)
        assert physical.targets and not physical.pending.any()
        if self.tag=="neutral":
            # The archived failure can stop on a different cycle iterate.
            # The parent of the split and its target queue must agree exactly.
            self.step = 44
            old = self.match(self.path/"parent44.npz",self.folder/"step0313.npz",False)
            split = restore(self.path/"split44.npz",self.spec,self.o)
            # propagate.py wrote (old,old,old) for the split only. The
            # candidate keeps the real midpoint and both accepted masks.
            a,b = loading.read(self.folder/"split1.npz")
            assert loading.same(a,b)
            self.state(split.end,split.labels,b,False)
            assert loading.same(split.mid,old.mid)
            for k in ("labels","pending","bound_mid","bound_end"):
                self.identical(k,getattr(old,k),getattr(split,k))
            with np.load(self.folder/"split1.npz") as ref:
                assert ref["bound_mid"].all() and ref["bound_end"].all()
                self.identical("pending",split.pending,ref["next_release"])
                self.identical("targets",split.targets,ref["queue"])
        return list(self.maxima.values())


if __name__=="__main__":
    for tag in sys.argv[2:]:
        series = Comparison(Path(sys.argv[1]),tag)
        result = series.run()
        save(data/f"match-{tag}.csv",result)
        print(tag,len(series.paths)-1,len(series.events),len(result),flush=True)
