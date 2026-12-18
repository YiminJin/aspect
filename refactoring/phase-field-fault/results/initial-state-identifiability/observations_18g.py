"""Independent accepted-history audit, point and strip operators and clock passages."""
from collections import defaultdict
import sys
import time

import numpy as np

from hypotheses import case, root, native, loading, history, previous, offsets, keys
from checkpoints import directory, inspect, probe
from resistance import checked_clock, friction, Dc, eta
from strip import Strip, station_average, preparation
from front_observers import point_weights, topology
from birth_observers import energy, accounts
from observe import axes
from native import table, save, wide, peak, ell

sites = {150:"W", 175:"T", 225:"F"}


def crossings(o, spec, rows, selected, old, mid, end, source, next_source, B):
    """Solve B=Q within the native step with constant midpoint speed."""
    for j in selected:
        if end.theta[j] == 0 or j in rows or B[j] > next_source[j]:
            continue
        initial = 1. if end.birth[j] == 0 else spec.birth_age
        previous_B = initial*np.exp(-old.travel[j]/Dc)
        gap = previous_B-source[j]
        rate = abs(mid.V[j])/Dc
        elapsed = np.log1p(rate*gap)/rate if rate else gap
        assert gap > 0 and 0 <= elapsed <= end.time-old.time
        x = rate*elapsed
        value = previous_B*np.exp(-x)
        check = source[j]*np.exp(-x)+elapsed*(-np.expm1(-x)/x if x else 1.)
        assert abs(value-check) < 1.e-14
        rows[j] = dict(time=old.time+elapsed, parent=old.time, end=end.time,
                       L=old.travel[j]+abs(mid.V[j])*elapsed, Vm=mid.V[j], B=value)


def fields(state, B, Q, seed, reference):
    """Evaluate nonlinear observations before averaging, including the direct replay."""
    live = state.theta > 0
    fraction = np.divide(B,state.theta,out=np.zeros_like(B),where=live)
    result = dict(theta=state.theta, B=B, Q=Q, fraction=fraction, V=state.V,
                  R=state.f-eta*state.V, travel=state.travel, slip=state.slip)
    if reference:
        for k,z in offsets().items():
            for name, survival, shift in (("I",k,0.),("P",1.,z),("unitP",1.,np.log10(k))):
                theta = np.where(seed,B,survival*B)+Q
                delta = np.zeros_like(B)
                r = friction(state.V[live],theta[live],shift*(~seed[live]))
                delta[live] = r-result["R"][live]
                assert peak(delta[seed]) < 1.e-4
                delta[seed] = 0.
                result[name+("low" if k < 1 else "high")] = delta
    return result


class Observations:
    def __init__(self, op):
        self.o = op
        self.seed = np.repeat(op.initial,8)
        self.strip = Strip(op)
        self.weights = {name:point_weights(op,x/100) for x,name in sites.items()}
        window, self.points, self.rule = station_average(op.s,1.45*ell,1.55*ell)
        self.weights.update(A=window,M=self.strip.weights)
        self.fixed = point_weights(op,.01)
        self.selected = sorted({int(j) for name in sites.values() for j in np.flatnonzero(self.weights[name])})
        self.rows = defaultdict(list)
        self.found = set()

    def spatial(self, phase, travel, slip):
        strip = self.strip.measures(phase,travel)
        lengths = axes(self.o,phase)
        row = dict(G=strip["gain"],**{k:lengths[k] for k in ("s002","r002","s020","r020")})
        for key,w in self.weights.items():
            row[key], row["U"+key] = w@travel, w@slip
        assert abs(row["A"]-self.rule@np.interp(self.points,self.o.s,travel.astype(float))) < 1.e-16
        assert abs(row["M"]-strip["travel"]) < 1.e-16
        return row

    def knot(self, state):
        self.rows["knots"].append(dict(core=state.slip[0], **self.spatial(state.d,state.travel,state.slip)))

    def observe(self, spec, tag, alpha, old, end, lo, hi, before, after):
        assert tag not in self.found and old.time >= spec.T and 0 < alpha <= 1
        self.found.add(tag)

        def blend(x,y):
            return (1-alpha)*x+alpha*y
        t = blend(old.time,end.time)
        d = blend(old.d,end.d)
        live = (end.theta > 0) & ((old.theta > 0) | (alpha == 1))
        values = {k:blend(lo[k],hi[k]) for k in lo}
        row = self.spatial(d,values["travel"],values["slip"])
        ledgers = {k:blend(before[k],after[k]) for k in accounts}
        assert abs(ledgers["wall"]-sum(ledgers[k] for k in accounts[1:])) < 1.e-7
        components = {**topology(self.o,d,8), **topology(self.o,d,16)}
        self.rows["markers"].append(dict(tag=tag, time=t, hold=t-spec.T, core=values["slip"][0],
            left=old.time, right=end.time, alpha=alpha, **row, **ledgers, **components))
        for site,name in sites.items():
            w = self.weights[name]
            idx = np.flatnonzero(w)
            assert len(idx) == 2 and live[idx].all()
            self.rows["sites"].append(dict(tag=tag,site=site,**{k:w@v for k,v in values.items()}))
            if tag in ("u60","u65","u70"):
                for j in idx:
                    self.rows["labels"].append(dict(tag=tag,site=site,j=j,x=self.o.s[j]/ell,
                        seed=int(self.seed[j]),birth=end.birth[j],weight=w[j],
                        **{k:v[j] for k,v in values.items()}))
        assert live[self.weights["A"] > 0].all()

    def step(self, spec, old, end, lo, hi, before, after):
        if old.slip[0] <= 70.e-6 and end.slip[0] >= 60.e-6:
            if not self.rows["knots"]:
                self.knot(old)
            self.knot(end)
        for key,u,v in (("u",old.slip[0],end.slip[0]),("x",self.fixed@old.slip,self.fixed@end.slip)):
            assert v > u
            for target in (60,65,70):
                if u < target*1.e-6 <= v:
                    alpha = (target*1.e-6-u)/(v-u)
                    self.observe(spec,key+str(target),alpha,old,end,lo,hi,before,after)


def audit(grid, spec):
    files = inspect(grid,spec)
    start = time.process_time()
    o = spec.plane()
    obs = Observations(o)
    solver = loading.Bordered(o,spec.pressure_MPa)
    old = loading.State.initial(o)
    before = loading.reconstruct(o,old)
    prepared = preparation(spec,o)
    reference = spec.mode == "I" and spec.birth_age == 1
    assert o.violation(old.d,o.core,before["phase"]) < o.tol
    pending = np.zeros(o.nx,bool)
    totals = dict.fromkeys(accounts,wide(0))
    L = Q = np.zeros(o.ns,wide)
    lo = fields(old,old.theta,Q,obs.seed,reference)
    passes, records = {}, []
    for file in files:
        mid,end = loading.read(file)
        dt = end.time-old.time
        assert dt > 0 and abs(mid.time-old.time-dt/2) < 1.e-17
        assert not old.time < spec.T < end.time
        assert np.array_equal(pending,~loading.columns(old.d,o) & loading.columns(mid.d,o))
        with np.load(file) as stored:
            assert np.array_equal(stored["bound_mid"],mid.d == old.d)
            assert np.array_equal(stored["bound_end"],end.d == mid.d)
            pending = stored["next_release"]
        checks,work,final = loading.audit(o,solver,old,before,mid,end)
        rates = loading.check_increment(spec,solver.N,old,mid,end)
        assert (end.d >= mid.d).all() and (mid.d >= old.d).all()
        for state,h,check in zip((mid,end),(dt/2,dt),checks):
            assert abs(state.shear-spec.shear(state.time)) < 1.e-6
            assert not check["islands"] and not check["wall_phase"]
            travel,B,source,errors = checked_clock(spec,obs.seed,L,Q,mid.V,state,h)
            records.append(dict(**check, **rates, **errors, dt=dt, identity=work["identity"]))
        hi = fields(end,B,source,obs.seed,reference)
        after = energy(totals,work,final,prepared["Gamma"])
        obs.step(spec,old,end,lo,hi,totals,after)
        crossings(o,spec,passes,obs.selected,old,mid,end,Q,source,B)
        old,before,L,Q,lo,totals = end,final,travel,source,hi,after
    assert not pending.any() and abs(old.time-40.e-6) < 1.e-16
    assert len(obs.found) == 6
    for j in obs.selected:
        record = passes.get(j,dict(time="",parent="",end="",L="",Vm="",B=""))
        obs.rows["passages"].append(dict(j=j,x=o.s[j]/ell,birth=old.birth[j],
            seed=int(obs.seed[j]),reached=int(j in passes),**record))
    summary = {k:(min if k in ("remote_margin","wall_margin","mass_min") else max)(
               row[k] for row in records) for k in records[0]}
    obs.rows["audit"].append(dict(**summary,dt_min=min(r["dt"] for r in records),
        window_seed=obs.weights["A"]@obs.seed,edge=o.edge,last=old.time,cpu=time.process_time()-start))
    if history(spec)[1] != spec:
        check_archive(spec,obs.rows["markers"])
    for name,rows in obs.rows.items():
        save(directory(spec)/(name+".csv"),rows)
    print(spec.name,"audited",len(files),summary["resistance"],flush=True)


def check_archive(spec, markers):
    earlier = table(previous/"data/markers.csv")
    for r in markers:
        if not r["tag"].startswith("u"):
            continue
        ref, = [v for v in earlier if v["case"] == spec.name.split("_I_")[0] and v["tag"] == r["tag"]]
        for key,col in (("W","L150"),("T","L175"),("F","point"),("G","gain"),("M","mean"),
                        ("s002","s002"),("s020","s020"),("r002","r002"),("r020","r020")):
            assert abs(r[key]-wide(ref[col])) < (1.e-12 if key[0] in "sr" else 1.e-16)


if __name__ == "__main__":
    assert offsets().keys() == {.1,10.}
    grid = sys.argv[2]
    for selector in sys.argv[3:]:
        mode,value = selector.split("=")
        spec = case(grid,"P",offsets()[float(value)]) if mode == "matched" else case(grid,mode,value)
        audit(grid,spec)
        probe(spec)
