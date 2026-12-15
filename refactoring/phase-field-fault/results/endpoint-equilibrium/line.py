"""Fixed phase comparisons. Separate imposed history, accepted increments and station quadrature."""
import csv
from math import exp, sinh
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy.integrate import solve_ivp

from endpoint import Slab, here, loading, ramp, save, check
from evolution import G, L, State, Section, step, aging, strength

counts = (4, 16, 64, 256, 1024)
signed_entry = State(.0015125013121106894, 1.9253445841168995, .00301989515566147/2)


def reference(section, start, target, rtol):
    """Invert signed resistance independently. Integrate speed magnitudes and powers directly."""
    J = section.J
    w = target-start.wall
    def rhs(t, y):
        U, age = y[:2]
        traction = 2.e6*(start.wall+t*w-U)
        f = traction-1.e6*U/J
        v = f/250000.
        rate = 0.
        if section.law == "signed":
            v = .0002*sinh(f/3)*exp(-4)/(.1*age)**(2/3)
            rate = 1-1000*age*abs(v)
        return v, rate, abs(v), f*v, traction*w

    sol = solve_ivp(rhs, (0.,1.), [start.U,start.age,0.,0.,0.], method="Radau",
                    rtol=rtol, atol=rtol*np.array([1.e-5,.01,1.e-7,1.e-7,1.e-7]))
    assert sol.success
    U, age, travel, fric, work = sol.y[:,-1]
    end = State(float(U),float(age),target)
    difference = work-fric-sum(section.storage(end))+sum(section.storage(start))
    analytic = 0.
    if section.law == "linear":
        tau = 250000/(G*(1/L+1/J))
        slope = J/(J+L)
        exact = slope*(target-w*tau)+(start.U-slope*(start.wall-w*tau))*exp(-1/tau)
        analytic = abs(U-exact)
        assert analytic < 1.e-12
    return end, dict(U=U, age=age, travel=travel, fric=fric, work=work, defect=difference,
                     exponential_error=analytic, evaluations=sol.nfev)


def section_data(slab, loaded, law):
    s = slab.s
    fields = slab.evaluate(loaded["D"], .003)
    H, p = fields["H"], fields["p"]
    J = float(fields["J"])
    spring = float(s.weights@(H*p*p)/J)
    check(spring+s.weights@((p-1)**2)/J, 1.)
    model = Section(law, J, spring, float(s.weights@abs(H*p)/J))
    drive = s.N.T@(s.weights*fields["Y"])
    def check_frozen(peak):
        # Y scales as U² for fixed profile, including the nonzero-resistance branch.
        R = fields["surface"]-drive*(peak/.003)**2
        i = np.argmin(R[1:-1])+1
        violation = np.maximum(-R[1:-1]/(s.Kf*s.mass[1:-1]), 0.)
        kkt = max(np.minimum(violation, 1-loaded["D"][s.ids[1:-1]]))
        return dict(peak=peak, row=i, minimum=R[i], kkt=kkt, fails=int(R[i] < -1.e-10 or kkt >= 5.e-10))
    return model, check_frozen


def integrate(section, method, start, target, n, budget=None, decisions=None):
    accepted = []
    state = start
    solves = evaluations = rejected = attempts = 0
    t, h = 0., 1/n
    w = target-start.wall
    begin = perf_counter()

    def trial(parent, right, dt):
        nonlocal solves, evaluations
        solves += 1 if method == "M" else 2
        r = step(section, method, parent, right, dt)
        evaluations += r.calls
        return r

    while t < 1.:
        h = min(h, 1.-t)
        right = start.wall+(t+h)*w
        attempts += 1
        if budget is None:
            result = trial(state, right, h)
            accepted.append((result,h))
            state = result.end.state
            t = len(accepted)/n
            continue
        # Compare separate immutable trials, including a work check on the accepted pair.
        # Local budgets are expressed per second, with scales for this test interval.
        old = state
        try:
            coarse = trial(state, right, h)
            left = trial(state, start.wall+(t+.5*h)*w, h/2)
            fine = trial(left.end.state, right, h/2)
            length = .0015 if w else (.00019 if section.law == "linear" else 8.e-6)
            energy = (.46 if w else .036) if section.law == "linear" else (.027 if w else 7.e-5)
            # Reserve part of the unload budget for its effect on the sharp hold entry.
            du = min(length, 8.e-6) if section.law == "signed" else length
            errors = [abs(fine.end.state.U-coarse.end.state.U)/du,
                      abs(fine.end.state.age-coarse.end.state.age)/.02,
                      abs(left.positive+fine.positive-coarse.positive)/length,
                      abs(left.negative+fine.negative-coarse.negative)/length,
                      abs(left.friction+fine.friction-coarse.friction)/energy,
                      abs(left.work+fine.work-coarse.work)/energy,
                      (abs(left.defect)+abs(fine.defect))/energy]
            ratio = max(errors)/(budget*h)
        except (ArithmeticError, ValueError):
            ratio = float("inf")
        assert old == state
        if decisions is not None:
            decisions.append((t,h,ratio,int(ratio<=1)))
        if ratio <= 1:
            accepted.extend(((left,h/2),(fine,h/2)))
            state = fine.end.state
            t += h
        else:
            rejected += 1
        h *= max(.2, min(2., .9/max(ratio,1.e-12)**.5))
        if h < 1.e-12 and t < 1:
            raise ArithmeticError((t,h,ratio))
    seconds = perf_counter()-begin
    pos = neg = variation = work = friction = 0.
    prev = start
    peak = abs(prev.U)
    for r, dt in accepted:
        pos += r.positive
        neg += r.negative
        variation += abs(r.end.state.U-prev.U)
        peak = max(peak, abs(r.end.state.U), *(abs(z.state.U) for z in r.stages))
        work += r.work
        friction += r.friction
        prev = r.end.state
    bulk, spring = np.subtract(section.storage(state), section.storage(start))
    return state, dict(U=state.U, age=state.age, net=state.U-start.U, travel=pos+neg,
        positive=pos, negative=neg, variation=variation, local=section.local_factor*(pos+neg),
        local_increments=section.local_factor*variation, first=accepted[0][0].end.state.U-start.U,
        first_rate=accepted[0][0].end.speed, first_mean=(accepted[0][0].end.state.U-start.U)/accepted[0][1],
        last_rate=accepted[-1][0].end.speed, work=work, fric=friction, bulk=bulk, spring=spring,
        defect=work-friction-bulk-spring, rk=max(r.residual for r,h in accepted),
        balance=max(r.compatibility for r,h in accepted), accepted=len(accepted),
        rejected=rejected, attempts=attempts, stages=solves, calls=evaluations,
        min_h=min(h for r,h in accepted), max_h=max(h for r,h in accepted), seconds=seconds), peak


def errors(actual, ref):
    return {k+"_error":abs(actual[k]-ref[k])/max(abs(ref[k]),floor)
            for k,floor in (("travel",1.e-12),("fric",1.e-12),("age",1.e-10))}


def experiment(slab, loaded, title, out, data):
    for law in ("linear","signed"):
        model, frozen = section_data(slab, loaded, law)
        age = aging(10.,.0006,1.) if law == "signed" else 10.
        wall = .003+L*(.003/model.J+strength(law,.0006,age)/G)
        if title=="original":
            with (here.parent/"midpoint-history/resistance.csv").open() as src:
                row = next(r for r in csv.DictReader(src) if r["law"]==law)
            check(model.J, float(row["J"]))
            wall = float(row["wall"])
        initial = State(.003, age, wall)
        target = wall/2
        common = dict(profile=title, law=law, J=model.J, wall=wall)
        refs = {}
        for tol in (1.e-9, 1.e-11):
            state = initial
            for part in ("unload","hold"):
                if part == "hold":
                    entry = state
                state, ref = reference(model, state, target, tol)
                refs[part] = ref
                data["oracle"].append(dict(**common, tol=tol, part=part, **ref))
        if title=="original" and law=="signed":
            check(entry, signed_entry)
            entry = signed_entry

        def run(method, part, parent, n, path, budget=None):
            decisions = [] if budget else None
            end, result, peak = integrate(model, method, parent, target, n, budget, decisions)
            key = dict(**common, method=method, part=part, path=path, n=n, budget=budget or 0.)
            record = dict(**key, **result, **frozen(peak), **errors(result, refs[part]))
            data["adaptive" if budget else "fixed"].append(record)
            if decisions and law=="signed" and title=="compatible":
                for t,h,ratio,ok in decisions:
                    data["decisions"].append(dict(method=method, part=part, path=path, budget=budget,
                                                  start=t, h=h, ratio=ratio, accepted=ok))
            return end
        for method in ("M","TR"):
            for n in counts:
                run(method,"hold",entry,n,"common")
                coarse = run(method,"unload",initial,n,"paired")
                run(method,"hold",coarse,n,"paired")
                # Isolate the effect of unloading at a common hold resolution.
                run(method,"hold",coarse,1024,"unload-"+str(n))
            for budget in (1.e-3,1.e-4):
                run(method,"hold",entry,4,"common",budget)
                accepted = run(method,"unload",initial,4,"paired",budget)
                run(method,"hold",accepted,4,"paired",budget)
            for key,items in data.items():
                if items:
                    save(out,key,items)
            print(title,law,method,len(data["decisions"]),flush=True)


if __name__ == "__main__":
    base, out = map(Path, sys.argv[1:3])
    slab = Slab(base,"fine-2048","Q2")
    data = {k:[] for k in ("fixed","adaptive","decisions","oracle")}
    experiment(slab, ramp(slab,.1)[0], "original", out, data)
    experiment(slab, list(loading(slab,6))[-1][1], "compatible", out, data)
