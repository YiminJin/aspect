"""Read ASPECT output offline. No ASPECT job reads this module or its results."""
from pathlib import Path
from types import SimpleNamespace
import argparse
import ctypes
import json
import os
import sys
import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent/"aspect-first-growth"))
from check20a import (FullSearch, inputs, audit, recover, read, save, wide, peak, G,
                      bounds, minimum_slope, limits, virgin, lines)
from chart import columns, loading, table
from parents import source, validate

cases = dict(A="3_f_0_split", B="3h_f_0_split", C="4_f_0_split")
archive = Path("build-19c-de4621cb7")
storage = ("bulk","spring","fracture")
external = ("wall","friction","radiation")
T = 8.e-6


def reference(name):
    path = archive/"parent"/(name+".json")
    info = validate(archive,name)
    if path.exists():
        assert json.loads(path.read_text()) == json.loads(json.dumps(info,default=float))
    row, = (r for r in table(here.parent/"forced-steering/data/parents.csv") if r["name"]==name)
    for k in ("native","steps","seed","initial","brackets","sha256","prior","failed"):
        assert str(info[k])==row[k],(k,info[k],row[k])
    folder = source(archive,name)
    print("Neutral chain",folder,info["native"],info["steps"],flush=True)
    return folder


def geometry(folder,o):
    """Compare by immutable strike/normal indices, including split break points."""
    data = np.vstack([np.loadtxt(p,ndmin=2,dtype=wide) for p in folder.glob("geometry*.txt")])
    idx,cut,row,x,xi,eta,ds,dr = data[data[:,0].argsort()].T
    n = 4*o.ny
    assert np.array_equal(idx,np.arange(n*o.ns))
    assert (cut==idx//n).all() and (row==(idx%n)//4).all()
    counts = np.bincount(o.x.cell)
    assert ((o.ns==304 and np.array_equal(np.flatnonzero(counts==16),[13,22])
             and set(counts)=={8,16}) or (o.ns==384 and (counts==8).all()))
    x0 = o.x.edges[o.x.cell[cut.astype(int)]]
    assert peak(x0+xi*o.x.h-x)<1.e-14
    assert peak(np.tile(o.y.x,o.ns)-(o.y.edges[row.astype(int)]+eta*o.y.h))<1.e-14
    assert peak(x-np.repeat(o.x.x,n))<1.e-14
    assert peak(ds/np.repeat(o.ds,n)-1)<1.e-12 and peak(dr/np.tile(o.y.w,o.ns)-1)<1.e-12
    # Summing 49152 products with an uncorrected double BLAS dot
    # loses more than the area tolerance on grid 4.
    area = np.sum(ds*dr,dtype=wide)
    print("Ordinary float dot discrepancy",ds.astype(float)@dr.astype(float)-.375)
    assert abs(area-.375)<1.e-14
    force = np.cos(7*o.x.x)+np.sin(19*o.x.x)
    displacement = np.cos(np.arange(o.nu))
    shear = o.B[:,:o.nu]@displacement
    volume = np.repeat(force,n)*ds*dr
    first = volume@shear.reshape(n,o.ns).T.ravel()
    second = displacement@(o.B[:,:o.nu].T@(o.w*force[o.station]))
    relative = abs(first-second)/np.linalg.norm(volume)/np.linalg.norm(shear)
    assert relative<1.e-11
    print("Strike addresses, owned samples, area, transpose",o.ns,len(idx),area,relative)


def section(o,solver,old,stage,fields,mid):
    state,ids = stage.state,stage.labels
    assert np.array_equal(ids,np.flatnonzero(columns(state.d,o)[o.x.cell]))
    expected = fields["A"].reshape(-1,o.ns)[:,ids].ravel()
    transfer = peak(stage.A-expected)/max(1.e-12,peak(fields["Z"]))
    capacity = o.integral(fields["F"])[ids]/G
    assert min(stage.C)>0 and min(capacity)>0
    error = peak(stage.C/capacity-1)
    drive = o.integral(fields["F"]*fields["Z"])[ids]
    force = stage.C*state.f[ids]
    scale = abs(drive)+abs(force)+abs(state.slip[ids])
    defect = abs(drive-force-state.slip[ids])
    relative = defect/np.where(scale>0,scale,1)
    assert peak(defect)<1.e-15
    assert max(peak(relative),error,transfer)<1.e-11,(state.time,peak(relative),error,transfer)
    discrepancy = (fields["phase"]-stage.rows)/o.mass
    assert peak(discrepancy)<1.e-12
    slope = minimum_slope(solver,old,state,ids,state.time-old.time if mid else 0)
    line = lines(SimpleNamespace(o=o,solver=solver,tag="flat",times=[state.time*1.e6],
                                 end=lambda _:state),0)
    Q = state.shear*.375-G*o.ds@state.slip
    virtual = peak(Q-fields["Q"][0])*1.e6/G
    assert virtual<1.e-9
    return dict(capacity=error,C_station=ids[np.argmin(stage.C)],equation=peak(relative),
                eq_station=ids[np.argmax(relative)],transfer=transfer,slope=slope,
                row_error=peak(discrepancy),row=np.argmax(abs(discrepancy)),
                line_work=line["work"],virtual=virtual,resultant=Q)


def common(t,u):
    # The Python origin and two stage clocks may round in different precision.
    return abs(t-u)<=4*np.spacing(float(max(t,u)))


def ledger(folder):
    rows = np.loadtxt(folder/"work.txt",dtype=wide,ndmin=2)
    assert (np.diff(rows[:,0])==1).all()
    return {int(r[0]):r[1:] for r in rows}


class Review:
    def __init__(self,run,folder,out,base):
        self.folder,self.out,self.base = folder,out,base or folder
        name = cases[run]
        self.spec = inputs(name)
        self.ref = reference(name)
        self.expected = table(self.ref/"audit.csv")[1::2]
        self.events = table(self.ref/"events.csv")
        self.targets = list(self.spec.targets())
        self.full = FullSearch(self.spec)
        self.o,self.solver = self.full.o,self.full.solver
        self.solver.library = ctypes.CDLL(os.environ["UMFPACK"])
        assert self.solver.lift is None
        self.errors,self.results,self.flags = {},{},[]
        self.energy = ledger(self.base)
        if base:
            self.energy.update(ledger(folder))

    def record(self,key,**row):
        self.results.setdefault(key,[]).append(row)

    def measure(self,group,k,x):
        i = int(np.argmax(abs(x)))
        diff = np.ravel(abs(x))[i]
        item = dict(group=group,quantity=k,maximum=diff,limit=limits[k],
                    step=self.j,stage=self.stage,time=self.time,index=i)
        if (group,k) not in self.errors or diff>self.errors[group,k]["maximum"]:
            self.errors[group,k] = item
        if diff>limits[k]:
            self.record("differences",**item)
            if group!="unmatched":
                self.flags.append(item)

    def compare(self,group,s,r,fields):
        assert np.array_equal(np.isfinite(s.birth),np.isfinite(r.birth))
        reference_fields = recover(self.solver,r)
        for k in ("time","d","theta","V","slip","travel","local","f"):
            self.measure(group,k,getattr(s,k)-getattr(r,k))
        self.measure(group,"birth",np.where(s.theta>0,s.birth,0)-np.where(r.theta>0,r.birth,0))
        self.measure(group,"displacement",s.u[:self.o.nu]-r.u[:self.o.nu])
        for k in ("A","T","tau","pressure",*storage):
            self.measure(group,k,fields[k]-reference_fields[k])
        return reference_fields

    def oracle(self,j):
        path = self.ref/(f"step{j:04d}.npz" if j else "start.npz")
        mid,end = loading.read(path)
        with np.load(path) as data:
            return SimpleNamespace(mid=mid,end=end,pending=np.flatnonzero(data["next_release"]),
                                   queue=data["queue"],mid_mask=data["bound_mid"],end_mask=data["bound_end"])

    def check_stage(self,actual,expected,previous,earlier,repeat):
        s = actual.state
        self.time = s.time
        fields = recover(self.solver,s)
        ref = getattr(expected,self.stage)
        group = "common" if common(s.time,ref.time) else "unmatched"
        other = self.compare(group,s,ref,fields)
        if repeat is not None:
            self.compare("replay",s,repeat,fields)
        checks = section(self.o,self.solver,self.old,actual,fields,self.stage=="mid")
        if self.j:
            assert np.array_equal(actual.lower,s.d==previous.d)
            changed = actual.lower!=getattr(expected,self.stage+"_mask")
            for i in np.flatnonzero(changed):
                increment = s.d[i]-previous.d[i]
                prior = ref.d[i]-(earlier.end if self.stage=="mid" else expected.mid).d[i]
                self.record("masks",step=self.j,stage=self.stage,row=i,increment=increment,prior=prior,
                            reaction=fields["phase"][i]/self.o.mass[i],other=other["phase"][i]/self.o.mass[i])
                if max(abs(increment),abs(prior))>1.e-12 and group=="common":
                    self.flags.append(("mask",self.j,self.stage,i))
        return checks

    def entry(self,pair):
        j,o = self.j,self.o
        high = read(self.folder/f"high{j:04d}.bin",o)
        discarded = read(self.folder/f"rejected{j:04d}.bin",o)
        target = self.targets[pair.target]
        low_time,high_time = pair.end.state.time,high.end.state.time
        assert discarded.end.state.time==target and discarded.retry==low_time-self.old.time
        assert discarded.target==pair.target and not len(discarded.pending)
        ratio = (high_time-low_time)/(target-self.old.time)
        assert 0<ratio<2.e-6
        expected = [r for r in self.events if int(r["step"])==j]
        assert np.array_equal(pair.ties,[int(r["row"]) for r in expected])
        assert np.array_equal(pair.pending,np.unique(pair.ties//9%o.nx))
        lower = wide(expected[0]["lo"])
        upper = wide(expected[0]["hi"])
        assert max(abs(lower-low_time),abs(upper-high_time))<limits["time"]
        assert 0<(upper-lower)/(target-self.old.time)<2.e-6
        for origin in ("native","recovered"):
            sets = []
            for trial in (pair,high,discarded):
                side = trial.end
                rows = side.rows if origin=="native" else recover(self.solver,side.state)["phase"]
                sets.append(virgin(o,side,rows))
            a,b,c = [r[0] for r in sets]
            assert 0<=a<2.e-9 and max(b,c)<0,(j,origin,a,b,c)
            assert np.array_equal(np.intersect1d(sets[0][1],sets[1][1]),pair.ties)
            self.record("events",step=j,origin=origin,low=low_time,high=high_time,target=target,
                        low_min=a,high_min=b,rejected_min=c,relative=ratio,lo_diff=low_time-lower,
                        hi_diff=high_time-upper,rows=" ".join(map(str,pair.ties)),
                        columns=" ".join(map(str,pair.pending)))
        for label,trial in (("high",high),("rejected",discarded)):
            for side,stage in (("mid",trial.mid),("end",trial.end)):
                s = stage.state
                fields = recover(self.solver,s)
                assert np.array_equal(stage.labels,pair.end.labels)
                assert max(fields["momentum"],fields["divergence"])<1.e-13 and fields["gauge_Pa"]<1.e-5
                assert peak(o.integral(fields["A"])-s.slip)<1.e-15
                assert abs(s.shear-self.spec.shear(s.time))<1.e-6
                assert not self.old.time<T<trial.end.state.time
                assert np.min(fields["phase"][~o.allowed])>0
                if side=="mid" and label=="high":
                    assert virgin(o,stage,fields["phase"])[0]>=-min(o.tol/o.mass)
                checks = section(o,self.solver,self.old,stage,fields,side=="mid")
                self.record("probes",step=j,kind=label,stage=side,time=s.time,
                            virgin=virgin(o,stage,fields["phase"])[0],momentum=fields["momentum"],
                            divergence=fields["divergence"],**checks)

    def pair(self,previous,pair,earlier,expected):
        j,o = self.j,self.o
        mid,end = pair.mid.state,pair.end.state
        self.old = old = previous.end.state if j else end
        assert pair.retry==0 and np.array_equal(pair.pending,expected.pending)
        assert np.array_equal(self.targets[pair.target:],expected.queue)
        assert not old.time<T<end.time
        assert pair.target==np.searchsorted(self.targets,float(end.time),side="right")
        if not j:
            geometry(self.folder,o)
            assert np.array_equal(pair.end.labels,np.flatnonzero(o.initial[o.x.cell]))
            assert not end.u.any() and not end.slip.any() and not end.local.any() and not pair.end.A.any()
            assert peak(end.d-o.base)<1.e-12 and peak(o.core-end.d.clip(max=o.core))<1.e-14
            gap = end.d-o.core
            contact = abs(gap)<1.e-15
            assert np.array_equal(contact,pair.end.lower) and min(gap[~contact])>0
            assert o.violation(end.d,np.where(contact,end.d,o.core),o.direct(end.d))<1
            assert min(o.direct(end.d)[~o.allowed])>0
            assert np.all(end.theta[pair.end.labels]==1) and not end.birth[pair.end.labels].any()
        else:
            assert (old.time<=mid.time<=end.time and end.time<=self.targets[previous.target])
            assert pair.target==previous.target+int(end.time==self.targets[previous.target])
            added = np.setdiff1d(pair.end.labels,previous.end.labels)
            assert np.array_equal(added,np.flatnonzero(np.isin(o.x.cell,previous.pending)))
            assert (end.birth[added]==old.time).all() and (mid.birth[added]==old.time).all()
        replay = (None,None)
        if j and any(not common(s.time,t.time) for s,t in ((old,earlier.end),(mid,expected.mid),(end,expected.end))):
            release = np.isin(np.arange(o.nx),previous.pending)
            a,b,*_ = self.solver.trial(old,end.time,self.spec.shear(end.time),release)
            replay = a,b
        checks = []
        for key,prior,repeat in zip(("mid","end"),(old,mid),replay):
            self.stage = key
            checks.append(self.check_stage(getattr(pair,key),expected,prior,earlier,repeat))
        if not j:
            return
        start = recover(self.solver,old)
        rows,work,_ = audit(self.spec,self.solver,old,start,mid,end)
        for key,row,check in zip(("mid","end"),rows,checks):
            row.update(work)
            row.update(check)
            for k,limit in bounds.items():
                assert row[k]<limit,(j,key,k,row[k])
            self.record("gates",step=j,stage=key,**row)
        current = self.energy[j]
        prior = self.energy[j-1] if j>1 else np.zeros(6)
        if old.time>=T:
            assert end.shear==old.shear==mid.shear and work["wall"]==0 and current[0]==prior[0]
        for i,k in enumerate(external):
            assert abs(current[i]-prior[i]-work[k])<1.e-9
        for i,k in enumerate(storage):
            assert abs(current[i+3]-rows[1][k])<1.e-9
        if replay[0] is not None:
            _,other,_ = audit(self.spec,self.solver,old,start,*replay)
            for k in self.aggregate:
                self.measure("replay",k,work[k]-other[k])
        for k in self.aggregate:
            delta = work[k]-wide(self.expected[j-1][k])
            group = "unmatched" if replay[0] is not None else "common"
            self.measure(group,k,delta)
            self.aggregate[k] += delta
            if common(end.time,expected.end.time):
                if self.shared:
                    self.measure("interval",k,self.aggregate[k])
                self.aggregate[k] = 0
        if common(end.time,expected.end.time):
            self.shared = True
        if len(pair.pending):
            self.entry(pair)
        self.record("trajectory",step=j,time=end.time,target=pair.target,stations=len(pair.end.labels),
                    grant=len(pair.pending),**dict(zip(external+storage,current)),defect=work["defect"],
                    reference=end.time-expected.end.time,peak_mid=peak(mid.V),peak_end=peak(end.V))

    def run(self,first,last,check_comparison=True):
        self.aggregate = dict.fromkeys((*external,"defect"),0)
        previous,earlier = None,None
        self.shared = True
        if first:
            previous = read(self.base/f"step{first-1:04d}.bin",self.o)
            earlier = self.oracle(first-1)
            self.shared = common(previous.end.state.time,earlier.end.time)
        for j in range(first,last+1):
            self.j = j
            pair = read(self.folder/f"step{j:04d}.bin",self.o)
            expected = self.oracle(j)
            self.pair(previous,pair,earlier,expected)
            previous,earlier = pair,expected
            if not j%20 or len(pair.pending) or j==last:
                print("Checked",j,pair.end.state.time,pair.pending,"flags",len(self.flags),self.flags[:1],flush=True)
        if last==len(self.expected):
            assert pair.target==len(self.targets) and pair.end.state.time==44.e-6
        # A difference with the other trajectory must be reported and
        # fail the comparison, after checking the remaining physical pairs.
        if check_comparison:
            assert not self.flags, self.flags[:3]

    def write(self):
        self.out.mkdir(exist_ok=True,parents=True)
        for name,rows in self.results.items():
            save(self.out/(name+".csv"),rows)
        save(self.out/"errors.csv",list(self.errors.values()))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable Python assertions.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",choices=cases)
    for key in ("folder","destination"):
        parser.add_argument(key,type=Path)
    parser.add_argument("--first",type=int,default=0)
    parser.add_argument("--last",type=int)
    parser.add_argument("--base",type=Path)
    args = parser.parse_args()
    review = Review(args.run,args.folder,args.destination,args.base)
    try:
        review.run(args.first,len(review.expected) if args.last is None else args.last)
    finally:
        review.write()
