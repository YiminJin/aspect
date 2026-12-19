"""Independent physical reconstruction of finite-seed ASPECT native output."""
import argparse
import csv
from pathlib import Path
from types import SimpleNamespace
import sys
import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent/"online-section-growth"))
from sections19d import inputs, G
from auditor19d import FullSearch, expanded
from chart import State, wide, peak, Dc, a, b, eta
from balance19c import recover, audit
from material19d import restore
from verify19c import bounds, lines


def read(path, o):
    """Read physical Q2 wall and Q1 pin rows before restricting to the reference basis."""
    with path.open("rb") as stream:
        def values(n):
            data = np.fromfile(stream, dtype=wide, count=n)
            assert len(data) == n and np.isfinite(data).all()
            return data

        def number():
            return values(1)[0]

        def indices():
            return values(int(number())).astype(int)

        target, retry = int(number()), number()
        pending, ties = indices(), indices()

        def equilibrium():
            t, shear, size = number(), number(), int(number())
            mixed = values(2*o.full_nodes+(o.nx+1)*(o.ny+1))
            displacement = mixed[:2*o.full_nodes].reshape(2, -1)
            wall = np.ones(o.full_nodes, bool)
            wall[o.free] = False
            assert not displacement[:, wall].any() and mixed[2*o.full_nodes] == 0
            u = np.r_[displacement[:, o.free].ravel(), mixed[2*o.full_nodes+1:]]
            d, reaction, lower = (values(len(o.mass)) for _ in range(3))
            ids, birth, age, rate, force, slip, travel, C = values(8*size).reshape(-1, 8).T
            labels = ids.astype(int)
            assert (np.diff(labels)>0).all() and (ids==labels).all()
            A, variation = (values(size*4*o.ny).reshape(size,-1).T.ravel() for _ in range(2))
            state = State(t,shear,u,d,force,rate,age,slip,travel,variation,birth)
            return SimpleNamespace(state=expanded(o,state,labels), labels=labels, rows=reaction,
                                   lower=lower.astype(bool), C=C, A=A)

        mid, end = equilibrium(), equilibrium()
        assert not stream.read() and np.array_equal(mid.labels,end.labels)
    return SimpleNamespace(mid=mid,end=end,pending=pending,ties=ties,target=target,retry=retry)

limits = dict(time=1.e-12, birth=1.e-12, d=1.e-7, A=1.e-7, theta=1.e-7, V=1.e-6,
              displacement=1.e-11, slip=1.e-11, travel=1.e-11, local=1.e-7, pressure=1.,
              T=1., tau=1., f=1., bulk=1.e-9, spring=1.e-9, fracture=1.e-9, wall=1.e-9,
              friction=1.e-9, radiation=1.e-9, defect=1.e-9, virgin=1.e-12, transfer=1.e-11)


def save(path, records):
    if not records:
        return
    with path.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def virgin(o, stage, rows):
    live = np.zeros(o.ns,bool)
    live[stage.labels] = True
    allowed = ~np.isin(np.arange(len(o.mass))//9%o.nx, o.x.cell[live]) & o.allowed
    normalized = np.where(allowed, rows/o.mass, np.inf)
    minimum = normalized.min()
    return minimum, np.flatnonzero(normalized<=minimum+1.e-12), allowed


def minimum_slope(solver, old, state, labels, duration):
    """Differentiate the exact aging integral, holding the incoming clock fixed."""
    v = state.V[labels]
    theta = state.theta[labels]
    age = np.where(old.theta[labels]>0, old.theta[labels], solver.birth_age)
    nodes, weights = np.polynomial.legendre.leggauss(10)
    times = (nodes+1)*duration/2
    rate = abs(v)/Dc
    moment = duration*age*np.exp(-duration*rate)
    moment += duration/2*((weights*times)@np.exp(-np.outer(times,rate)))
    factor = np.exp(.75/a)*theta**(b/a)/2.e-6
    slope = eta+solver.N*a*factor/np.hypot(1,v*factor)*(1-b/a*rate*moment/theta)
    assert np.min(slope)>0
    return np.min(slope)


class Review:
    def __init__(self, folder, reference, destination):
        self.folder, self.ref, self.out = folder, reference, destination
        self.spec = inputs("3_f_0_split")
        self.full = FullSearch(self.spec)
        self.o, self.solver = self.full.o, self.full.solver
        self.errors, self.gates, self.events, self.masks, self.timeline = {}, [], [], [], []
        self.issues = []
        self.section_tests = {}
        with (reference/"audit.csv").open() as stream:
            self.ledger = list(csv.DictReader(stream))
        self.work = {}
        for line in (folder/"work.txt").read_text().splitlines():
            num, *entries = line.split()
            assert int(num) not in self.work
            self.work[int(num)] = np.array(entries,dtype=wide)
        self.targets = np.array(list(self.spec.targets()))[:106]
        assert np.isclose(self.targets[-1],8.e-6,atol=1.e-20,rtol=0)

    def measure(self, name, difference):
        error = np.abs(difference)
        i = np.argmax(error)
        maximum = error.flat[i]
        assert np.isfinite(maximum)
        if name not in self.errors or self.errors[name]["maximum"]<maximum:
            self.errors[name] = dict(quantity=name,maximum=maximum,limit=limits[name],
                                     step=self.step,stage=self.stage,index=i)
        if maximum>limits[name]:
            self.issues.append((self.step,self.stage,name,i,float(maximum)))

    def reference(self, j):
        return restore(self.ref/(f"step{j:04d}.npz" if j else "start.npz"),self.spec,self.o)

    def stage_check(self, actual, expected, last, earlier):
        o = self.o
        state = actual.state
        assert np.array_equal(actual.labels,expected.labels)
        oracle = expanded(o,getattr(expected,self.stage),expected.labels)
        fields, reference = (recover(self.solver,s) for s in (state,oracle))
        for k in ("time","d","theta","V","slip","travel","local","f"):
            self.measure(k,getattr(state,k)-getattr(oracle,k))
        birth_error = np.zeros(o.ns,dtype=wide)
        birth_error[actual.labels] = state.birth[actual.labels]-oracle.birth[actual.labels]
        self.measure("birth",birth_error)
        self.measure("displacement",state.u[:o.nu]-oracle.u[:o.nu])
        for k in ("A","T","tau","pressure","bulk","spring","fracture"):
            self.measure(k,fields[k]-reference[k])
        native = fields["A"].reshape(-1,o.ns)[:,actual.labels].ravel()
        self.measure("transfer",(native-actual.A)/max(1.e-12,peak(fields["Z"])))
        C = o.integral(fields["F"])/G
        assert np.all(actual.C>0) and peak(actual.C/C[actual.labels]-1)<1.e-11
        # Resolve the uncondensed scalar equation even when an absolute
        # tolerance would accept dropping the entire capacity.
        drive = o.integral(fields["F"]*fields["Z"])[actual.labels]
        force = actual.C*state.f[actual.labels]
        slip = state.slip[actual.labels]
        scale = abs(drive)+abs(force)+abs(slip)
        defect = abs(drive-force-slip)
        assert peak(defect)<1.e-15
        if self.step:
            relative = peak(defect[scale>0]/scale[scale>0])
            assert relative<1.e-11
            duration = state.time-self.old.time if self.stage=="mid" else 0
            self.section_tests[self.stage] = dict(
                equation=relative, capacity=peak(actual.C/C[actual.labels]-1),
                slope=minimum_slope(self.solver,self.old,state,actual.labels,duration))
        minimum, tied, allowed = virgin(o,actual,fields["phase"])
        self.measure("virgin",np.where(allowed,(fields["phase"]-actual.rows)/o.mass,0))
        assert peak((actual.rows-fields["phase"])/o.mass)<1.e-12
        view = SimpleNamespace(o=o,solver=self.solver,tag="flat",
                               times=[state.time*1.e6],end=lambda _:state)
        lines(view,0)
        if self.step:
            assert np.array_equal(actual.lower,state.d==last.d)
            changed = actual.lower!=getattr(expected,"bound_"+self.stage)
            other = expanded(o,earlier.end,earlier.labels) if self.stage=="mid" else expanded(o,expected.mid,expected.labels)
            for i in np.flatnonzero(changed):
                note = dict(step=self.step,stage=self.stage,row=i,
                            increment=state.d[i]-last.d[i],prior_increment=oracle.d[i]-other.d[i],
                            reaction=fields["phase"][i]/o.mass[i],prior_reaction=reference["phase"][i]/o.mass[i])
                self.masks.append(note)
                if max(abs(note["increment"]),abs(note["prior_increment"]))>1.e-12:
                    self.issues.append(note)
        return fields

    def check_event(self, pair):
        o = self.o
        high = read(self.folder/f"high{self.step:04d}.bin",o)
        a,ties,_ = virgin(o,pair.end,pair.end.rows)
        b,upper,_ = virgin(o,high.end,high.end.rows)
        low_time, high_time = pair.end.state.time, high.end.state.time
        target = self.targets[pair.target]
        ratio = (high_time-low_time)/(target-self.old.time)
        assert 0<=a<2.e-9 and b<0 and 0<ratio<2.e-6
        recovered = []
        for side in (pair.end,high.end):
            rows = recover(self.solver,side.state)["phase"]
            recovered.append(virgin(o,side,rows))
        assert 0<=recovered[0][0]<2.e-9 and recovered[1][0]<0
        assert np.array_equal(np.intersect1d(recovered[0][1],recovered[1][1]),pair.ties)
        assert np.array_equal(np.intersect1d(ties,upper),pair.ties)
        assert np.array_equal(np.unique(pair.ties//9%o.nx),pair.pending)
        for side in (high.mid,high.end):
            fields = recover(self.solver,side.state)
            assert peak((fields["phase"]-side.rows)/o.mass)<1.e-12
            assert max(fields["momentum"],fields["divergence"])<1.e-13
            assert np.array_equal(side.labels,pair.end.labels)
        assert minimum_ok(o,pair.mid) and minimum_ok(o,high.mid)
        for row in pair.ties:
            self.events.append(dict(step=self.step,row=row,column=row//9%o.nx,
                                    low=low_time,high=high_time,nominal=target,width=ratio,
                                    low_row=pair.end.rows[row]/o.mass[row],high_row=high.end.rows[row]/o.mass[row]))

    def run(self, first, last, base):
        o = self.o
        earlier = self.reference(first-1) if first else None
        if first:
            self.old = read(base/f"step{first-1:04d}.bin",o).end.state
        for j in range(first,last+1):
            self.step = j
            pair = read(self.folder/f"step{j:04d}.bin",o)
            expected = self.reference(j)
            assert np.array_equal(pair.pending,np.flatnonzero(expected.pending))
            assert pair.target==j-sum(j>=event for event in (88,105)) and pair.retry==0
            assert np.allclose(self.targets[pair.target:],expected.targets[:106-pair.target],atol=1.e-20,rtol=0)
            mid,end = pair.mid.state,pair.end.state
            if not j:
                assert np.array_equal(pair.end.labels,np.flatnonzero(o.initial[o.x.cell]))
                assert len(pair.end.labels)==64 and not end.u.any() and not end.slip.any()
                assert not end.local.any() and not pair.end.A.any()
                assert peak(end.d-o.base)<1.e-12 and peak(o.core-end.d.clip(max=o.core))<1.e-14
                # The ideal linspace grid and the triangulation round the
                # radius differently. Identify contacts independently by
                # the gap, then test free and constrained reactions.
                gap = end.d-o.core
                contact = abs(gap)<1.e-15
                assert np.array_equal(contact,pair.end.lower) and min(gap[~contact])>0
                assert o.violation(end.d,np.where(contact,end.d,o.core),o.direct(end.d))<1
                print("Seed contact error, smallest free increment",peak(gap[contact]),min(gap[~contact]))
                rows = o.direct(end.d)
                assert np.min(rows[~o.allowed])>0
                print("Seed field, count free, free maximum, bound minimum, exterior minimum",
                      peak(end.d-o.base),sum(~contact),peak(rows[~contact]),
                      min(rows[contact&o.allowed]),min(rows[~o.allowed]))
                assert np.all(end.theta[pair.end.labels]==1) and not end.birth[pair.end.labels].any()
                self.old = end
            for stage,previous in (("mid",self.old),("end",mid)):
                self.stage = stage
                self.stage_check(getattr(pair,stage),expected,previous,earlier)
            if j:
                rows, work, _ = audit(self.spec,self.solver,self.old,recover(self.solver,self.old),mid,end)
                for n,record in enumerate(rows):
                    record.update(work)
                    record.update(self.section_tests[("mid","end")[n]])
                    for key,bound in bounds.items():
                        assert record[key]<bound,(j,n,key,record[key])
                    self.gates.append(dict(step=j,stage=("mid","end")[n],**record))
                energy = self.work[j]
                previous = self.work[j-1] if j-1 in self.work else np.zeros(6)
                if j==first and j>1:
                    previous = np.loadtxt(base/"work.txt",dtype=wide,ndmin=2)
                    previous = previous[previous[:,0]==j-1,1:][0]
                for i,k in enumerate(("wall","friction","radiation")):
                    assert abs(energy[i]-previous[i]-work[k])<1.e-9,(j,k,energy[i],previous[i],work[k])
                for i,k in enumerate(("bulk","spring","fracture")):
                    assert abs(energy[i+3]-rows[1][k])<1.e-9,(j,k,energy[i+3],rows[1][k])
                ledger = self.ledger[2*j-1]
                for k in ("wall","friction","radiation","defect"):
                    self.measure(k,work[k]-wide(ledger[k]))
            if len(pair.pending):
                self.check_event(pair)
            self.timeline.append(dict(step=j,time=end.time,labels=len(pair.end.labels),pending=len(pair.pending),
                                      **{f"slip_{k}":end.slip[k] for k in (103,111,119,184,192,200)}))
            if not j%10:
                print("checked",j,"first discrepancies",self.issues[:1],flush=True)
            self.old, earlier = end, expected
        print("Maximum errors", {k:float(r["maximum"]) for k,r in self.errors.items()})
        print("Work", {k:sum(r[k] for r in self.gates[1::2]) for k in ("wall","friction","radiation","defect")})
        print("Failures",len(self.issues),self.issues[:4])
        assert not self.issues

    def write(self):
        self.out.mkdir(exist_ok=True,parents=True)
        for name, rows in (("errors",list(self.errors.values())),("masks",self.masks),("gates",self.gates),
                           ("trajectory",self.timeline),("events",self.events)):
            save(self.out/f"{name}.csv",rows)


def minimum_ok(o,stage):
    return virgin(o,stage,stage.rows)[0]>=-min(o.tol/o.mass)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable Python assertions.")
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("folder","reference","destination"):
        parser.add_argument(key,type=Path)
    parser.add_argument("--first",type=int,default=0)
    parser.add_argument("--last",type=int,default=108)
    parser.add_argument("--base",type=Path)
    args = parser.parse_args()
    review = Review(args.folder,args.reference,args.destination)
    try:
        review.run(args.first,args.last,args.base or args.folder)
    finally:
        review.write()
