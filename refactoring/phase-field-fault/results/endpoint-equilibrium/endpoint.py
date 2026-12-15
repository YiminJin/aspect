"""Endpoint equilibrium of the Q2 slab, with an independent global displacement solve."""
from pathlib import Path
import sys
import time

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from scipy.integrate import simpson

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent/"midpoint-history"))
from history import initial, equilibrium, ramp, branch
from slip_control import Slab, check, save, obstacle, mm, G, L


def accept(slab, parent, state, test):
    end = equilibrium(slab, state)
    s = slab.s
    assert np.all(end["D"] >= parent["D"]) and np.max(end["D"]) < 1
    check([end["weak"], end["error"]], 0.)
    delta = end["a"] - parent["a"]
    work = .5*(parent["T"] + end["T"])*(end["wall"] - parent["wall"])
    change = end["storage"] - parent["storage"]
    test = dict(test, obstacle=state["R"] @ (end["D"] - parent["D"])[s.ids])
    return end, dict(U=end["U"], wall=end["wall"], J=state["J"], T=end["T"],
                     change=s.weights@delta, local=s.weights@abs(delta),
                     weak=end["weak"], compat=end["error"], work=work, defect=work-change,
                     bulk=end["bulk"], spring=end["spring"], surface=end["surface"], **test)


def advance(slab, parent, target, mode="slip", grow=False):
    lower = parent["D"]
    failed = -1
    if not grow:
        state = slab.evaluate(lower, target, mode)
        test = obstacle(slab.s, state, lower, np.ones_like(lower))
        if test["wrong"] < 1.e-10 and test["kkt"] < 5.e-10:
            return accept(slab, parent, state, dict(iteration=0, failed=failed, **test))
        failed = test["row"]
        print("retention", slab.name, mode, target, test, flush=True)
    guess = slab.guess(float(target/mm)) if grow else lower.copy()
    # Stage 9C's initial option selects the physical upper bound of one.
    state, test = slab.solve(lower, target, mode, guess, "initial")
    return accept(slab, parent, state, dict(failed=failed, **test))


def loading(slab, n):
    parent, _ = initial(slab, 2.4)
    for i in range(1, n+1):
        end, row = advance(slab, parent, (2.4 + .6*i/n)*mm, grow=True)
        yield parent, end, row
        parent = end


def displacement(slab, parent, end, mode):
    """Assemble shared Q2 nodes including flanks. Under U control the top node is free."""
    s = slab.s
    n, q = 2*s.cells, s.order
    x = (1+slab.xi)/2
    derivative = np.column_stack((4*x-3, 4-8*x, 4*x-1))/s.dz
    columns = 2*np.repeat(np.arange(n), q)[:, None] + np.arange(3)
    D = sparse.csr_matrix((np.tile(derivative, (n, 1)).ravel(),
                           (np.repeat(np.arange(n*q), 3), columns.ravel())),
                          shape=(n*q, 2*n+1))[:, 1:]
    def full(v, flank):
        return np.pad(v, q*s.cells//2, constant_values=flank)
    d = full(s.P@end["D"], 0.)
    fraction = 24*d*(1+d)/((1-d)**2 + 24*d*(1+d))
    old = full(parent["a"], 0.) + full(parent["t"], parent["T"])/G
    weight = np.tile(slab.w*s.dz, n)
    K = D.T@sparse.diags(np.asarray(G*weight*(1-fraction), float))@D
    v = np.zeros(D.shape[1], np.longdouble)
    if mode == "slip":
        # Internal equations plus one integral constraint on a, in place of wall reaction.
        K = sparse.vstack((K[:-1], sparse.csr_matrix((weight*fraction)@D)))
    else:
        v[-1] = end["wall"]-parent["wall"]
        K = K[:-1, :-1]
    solver = splu(K.astype(float).tocsc())
    for it in range(4):
        strain = old + D@v
        a = fraction*strain
        stress = G*(strain-a)
        force = D.T@(weight*stress)
        residual = force[:-1] if mode == "wall" else np.r_[force[:-1], weight@a-end["U"]]
        if it < 3:
            v[:len(residual)] -= solver.solve(np.asarray(residual, float))
    ta = abs(stress-full(end["t"], end["T"]))
    aa = abs(a-full(end["a"], 0.))
    external = .5*(parent["T"]+force[-1])*v[-1]
    target = .5*(parent["T"]+end["T"])*(end["wall"]-parent["wall"])
    check([max(ta), max(aa), max(abs(force[:-1])), external-target], 0.)
    return dict(stress=max(ta), site=ta.argmax(), shear=max(aa), shear_site=aa.argmax(),
                weak=max(abs(force[:-1])), work_error=external-target, wall=v[-1],
                signed=weight@(a-full(parent["a"], 0.)), reaction=force[-1])


def derivatives(slab, parent, end, mode):
    s = slab.s
    target = end["wall" if mode == "wall" else "U"]
    D = end["D"]
    st = slab.evaluate(D, target, mode, True)
    free = D > parent["D"]
    def rows(d):
        return s.fold.T@slab.evaluate(d, target, mode)["R"]
    for wave in (1, 31, 0):
        v = D*(1-D)*(1+.3*np.cos(wave*s.control_x))
        if wave:
            v *= free
        else:
            # Open an intact coefficient at the support edge from the feasible side.
            v[:] = 0
            v[np.flatnonzero(D > 0)[0]-1] = .03
        sided = not wave or not free.any()
        if not free.any() and wave:
            v = D*(1-D)*(1+.3*np.cos(wave*s.control_x))
        b = st["coupling"]
        fixed = st["fixed"]@v
        action = fixed + b*(b@v)
        for eps in (1.e-4, 1.e-5, 1.e-6):
            h = eps
            if not sided:
                h = min(eps, .45*np.min((D-parent["D"])[free]/v[free]))
            if sided:
                fd = (-3*rows(D)+4*rows(D+h*v)-rows(D+2*h*v))/(2*h)
            else:
                fd = (rows(D+h*v)-rows(D-h*v))/(2*h)
            err = abs(fd-action)
            # Repeat with increments so that large SIPG terms on D never cancel.
            def difference(step):
                val = slab.evaluate(D+step*v, target, mode)
                return s.fold.T@(s.Kf*(s.stiffness@(step*v[s.ids])) -
                                 s.N.T@(s.weights*(val["Y"]-st["Y"])))
            accurate = ((4*difference(h)-difference(2*h))/(2*h) if sided else
                        (difference(h)-difference(-h))/(2*h))
            stable = abs(accurate-action)
            yield dict(wave=wave, sided=sided, eps=h, row=err.argmax(), error=max(err),
                       stable=max(stable), stable_row=stable.argmax(),
                       scale=max(abs(action)), frozen=max(abs(fd-fixed)))


def study(slab, n, results):
    s = slab.s
    start = time.perf_counter()
    key = dict(cells=s.cells, n=n)
    def verify(label, parent, end, mode):
        case = dict(**key, stage=label, mode=mode)
        results["assembled"].append(dict(**case, **displacement(slab, parent, end, mode)))
        for r in derivatives(slab, parent, end, mode):
            results["tangent"].append(dict(**case, **r))
    path = []
    for i, (parent, end, row) in enumerate(loading(slab, n), 1):
        if i == 1:
            entry = parent
        if i in (1, n) and n == 6:
            verify("first" if i == 1 else "last", parent, end, "slip")
        path.append(row)
        results["growth"].append(dict(**key, step=i, **row))
    sec = time.perf_counter()-start
    T = np.array([entry["T"]]+[r["T"] for r in path])
    wall_work = sum(r["work"] for r in path)
    integral = simpson(T, dx=.0006/n) + L*(T[-1]**2-T[0]**2)/(2*G)
    storage = end["storage"]-entry["storage"]
    results["elastic"].append(dict(**key, T=T[-1], J=row["J"], wall=end["wall"],
        work=wall_work, trapezoid=wall_work-storage, simpson=integral-storage,
        obstacle=sum(abs(r["obstacle"]) for r in path), spread=end["variation"],
        iterations=sum(r["iteration"] for r in path), seconds=sec,
        **{field:max(r[field] for r in path) for field in ("kkt","free","wrong","compat","weak")}))
    loaded = end
    if s.cells == 2048:
        old, steps = ramp(slab, .6/n)
        for damping in ("midpoint", "damped"):
            _, r = branch(slab, old, "wall", 1, 4, damping)
            results["reflected"].append(dict(**key, first_compat=steps[0]["compat"],
                final_compat=old["error"], ramp_defect=sum(z["discrepancy"] for z in steps), **r))
    for mode, control in (("slip", "U"), ("wall", "wall")):
        half = loaded[control]/2
        for unloads in (1, 2, 0):
            parent = loaded
            if unloads == 0:
                parent = equilibrium(slab, slab.evaluate(loaded["D"], half, mode))
            for i in range(unloads):
                parent, r = advance(slab, parent, half*(2-(i+1)/unloads), mode)
                results["return_path"].append(dict(**key, mode=mode, unloads=unloads, i=i, **r))
            # Identical equilibrium equations for each h. Accumulate nested prefixes.
            holds = []
            for i in range(1, 17):
                end, r = advance(slab, parent, half, mode)
                if i == 1 and unloads == 1 and n == 6:
                    verify("hold", parent, end, mode)
                holds.append(r)
                if i in (4, 8, 16):
                    travel = sum(abs(z["change"]) for z in holds)
                    local = sum(z["local"] for z in holds)
                    assert max(travel, local) < 1.e-12
                    results["quiet"].append(dict(**key, mode=mode, unloads=unloads, holds=i,
                        travel=travel, local=local, work=sum(z["work"] for z in holds),
                        minimum=min(z["lowest"] for z in holds), kkt=max(z["kkt"] for z in holds),
                        failed=max(z["failed"] for z in holds), compatibility=max(z["compat"] for z in holds)))
                parent = end


if __name__ == "__main__":
    base, out = map(Path, sys.argv[1:3])
    data = {name:[] for name in ("elastic","assembled","tangent","growth","return_path","quiet","reflected")}
    for mesh in ("base-128","fine-2048","base-1024","base-4096"):
        slab = Slab(base, mesh, "Q2")
        for n in ((6, 12, 24, 48, 96) if slab.s.cells in (1024, 2048) else (6,)):
            study(slab, n, data)
            for key, items in data.items():
                if items:
                    save(out, key, items)
            print(data["elastic"][-1], flush=True)
