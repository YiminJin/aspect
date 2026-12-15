"""Compare uniform and slip-limited midpoint proposals with immutable parents."""
from pathlib import Path
import resource
import sys
import gzip
import csv
from dataclasses import replace
import numpy as np

from section import Model, maximum, multiplier, c
from integrate import prefix, table, process_time, monotonic


def energy(m, load, f):
    return (.5*m.stiffness*load**2 - load*((m.L*m.ds)@f)
            + .5*np.sum(f*(m.DS@f),axis=0))


class Ledger:
    """Signed and absolute slip separately, including native depth redistribution."""

    def __init__(self, model):
        self.m = model
        self.records = []
        self.local_residual = 0.
        self.work, self.external, self.station_work = 0., 0., 0.
        self.U, self.travel, self.slip, self.absolute = 0., 0., 0., 0.

    def accept(self, old, trial, dt):
        m = self.m
        a, b = multiplier(old.t), multiplier(trial.end.t)
        midpoint_load = multiplier(old.t+dt/2)
        np.testing.assert_allclose((a+b)/2, midpoint_load, rtol=0, atol=5.e-15)
        increment = np.r_[b-a,trial.end.f-old.f]
        # An independent displacement response for every native q at depth.
        local = m.local@increment
        self.local_residual=max(self.local_residual,maximum(local@m.w-dt*trial.v))
        self.U = self.U + dt*trial.v
        self.travel = self.travel + abs(local)@m.w
        self.slip = self.slip + dt*trial.station_v
        self.absolute = self.absolute + dt*abs(trial.station_v)
        self.work += dt*(m.ds@(trial.fmid*trial.v))
        self.station_work += dt*(m.dl@(trial.station_mid*trial.station_v))
        self.external += midpoint_load*(m.stiffness*(b-a)-(m.ds*m.L)@increment[1:])
        self.records.append(dict(t=trial.end.t,f=trial.end.f,theta=trial.end.theta,
                                 U=self.U,travel=self.travel,slip=self.slip,absolute=self.absolute,
                                 work=self.work,external=self.external))

    def arrays(self):
        return {k:np.asarray([state[k] for state in self.records]).T for k in self.records[0]}


def experiment(m, name, count, out, proposals, limit=None, both=False):
    ledger = Ledger(m)
    parent = m.initial()
    dt = ceiling = .5/count
    rejected = attempts = solves = 0
    worst_cut = worst_station = cut_residual = station_residual = 0.
    stage_cut = stage_label = 0.
    cpu, wall = process_time(), monotonic()
    while parent.t<.5 and attempts<8192:
        corner = .25 if parent.t<.25 else .5
        dt = min(dt,corner-parent.t)
        assert dt>1.e-12
        before = [x.copy() for x in (parent.f, parent.theta, parent.station)]
        trial = m.trial(parent, dt)
        for a, b in zip(before,(parent.f,parent.theta,parent.station)):
            assert np.array_equal(a,b)
        if limit is None:
            assert trial.end.t==(attempts+1)*dt
        attempts += 1
        solves += trial.solves
        cut_amount = maximum(trial.v)*dt
        label_amount = maximum(trial.station_v)*dt
        if limit is not None:
            observed = max(cut_amount,label_amount) if both else cut_amount
            valid = observed <= limit
            suggestion = min(ceiling, dt*min(1.35,max(.1,.85*limit/observed)))
            proposals.append(dict(case=name,t=parent.t,dt=dt,accepted=int(valid),cut_Dc=cut_amount,
                                  station_Dc=label_amount,directions=trial.solves))
            if not valid:
                dt = suggestion
                rejected += 1
                continue
        if maximum(trial.station_v)>stage_label:
            peak_idx = np.argmax(abs(trial.station_v))
            peak_location = m.labels[peak_idx]
            peak_time = parent.t+dt/2
            mask = .5*dt/c*(m.J[peak_idx]@trial.v-trial.station_v[peak_idx])
            projected = m.J[peak_idx]@trial.fmid
            effective = trial.station_mid[peak_idx]
            parent_term = parent.station[peak_idx]-m.J[peak_idx]@parent.f if m.own else 0.
            assert abs(effective-projected-mask-parent_term)<1.e-9
        stage_cut = max(stage_cut,maximum(trial.v))
        stage_label = max(stage_label,maximum(trial.station_v))
        worst_cut = max(worst_cut,cut_amount)
        worst_station = max(worst_station,label_amount)
        cut_residual = max(cut_residual,trial.cut_residual)
        station_residual = max(station_residual,trial.label_residual)
        ledger.accept(parent,trial,dt)
        parent = trial.end
        if limit is not None:
            dt = suggestion

    cost = process_time()-cpu
    elapsed = monotonic()-wall
    states = ledger.arrays()
    t, f = states["t"], states["f"]
    equilibrium = maximum(states["U"]-(m.L[:,None]*multiplier(t)-m.S@f))
    energy_error = maximum(states["external"]-energy(m,multiplier(t),f)-states["work"])
    assert np.all(np.isfinite(f)) and equilibrium<1.e-7 and energy_error<1.e-4
    np.savez(out/f"{name}.npz", **states)
    return dict(case=name,load_MPa=m.amplitude,rule=m.rule,accepted=len(t),rejected=rejected,last_s=t[-1],
                solves=solves,cpu_s=cost,elapsed_s=elapsed,rss_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                max_cut_Dc=worst_cut,max_station_Dc=worst_station,peak_cut_mm_s=stage_cut/1000,
                peak_station_mm_s=stage_label/1000,peak_stage_s=peak_time,x_m=peak_location,
                Jfm_MPa=projected,history_MPa=parent_term,mask_MPa=mask,station_mid_MPa=effective,
                cut_residual_um=cut_residual,station_residual_um=station_residual,
                equilibrium_um=equilibrium,local_integral_um=ledger.local_residual,
                work_J_m=ledger.work,station_work_J_m=ledger.station_work,energy_error_J_m=energy_error)


def omission(out):
    """Erase the candidate inventory correction at every accepted parent."""
    projected, own = (Model(55, x) for x in (False, True))
    p, q, altered = projected.initial(), own.initial(), own.initial()
    rows = []
    for i in range(32):
        dt = .5/32
        p = projected.trial(p, dt).end
        q = own.trial(q, dt).end
        wrong = replace(altered, station=own.J@altered.f)
        altered = own.trial(wrong, dt).end
        assert np.array_equal(altered.theta,p.theta) and np.array_equal(altered.f,p.f)
        rows.append(dict(step=i+1, t=p.t, omitted_age_vs_projected_s=maximum(altered.theta-p.theta),
                         omitted_age_vs_own_s=maximum(altered.theta-q.theta),
                         omitted_force_vs_own_MPa=maximum(altered.f-q.f)))
    assert max(row["omitted_age_vs_own_s"] for row in rows)>0.1
    table(out/"omission.csv",rows)


if __name__=="__main__":
    out = Path(sys.argv[1])
    omission(out)
    proposals, records = [], []
    for amplitude in (55,110):
        for own in (False,True):
            m = Model(amplitude,own)
            for count in (16,32,64,128,256,512,1024):
                name = prefix(m)+f"-{count}"
                info = experiment(m,name,count,out,proposals)
                records.append(info)
                print(name,info["peak_station_mm_s"],info["work_J_m"],flush=True)
                table(out/"steps.csv",records)
            for limit,both in [(1.,False),(.25,False),(.25,True)]:
                if amplitude==110 and (both or limit<1):
                    continue
                name=prefix(m)+f"-{'both' if both else 'cut'}{limit:g}"
                info=experiment(m,name,32,out,proposals,limit,both)
                records.append(info)
                print(name,info["accepted"],info["rejected"],info["last_s"],flush=True)
                table(out/"steps.csv",records)
    with gzip.GzipFile(str(out/"proposals.csv.gz"), "wb",mtime=0) as stream:
        import io
        with io.TextIOWrapper(stream) as text:
            writer=csv.DictWriter(text, fieldnames=proposals[0],lineterminator="\n")
            writer.writeheader()
            writer.writerows(proposals)
