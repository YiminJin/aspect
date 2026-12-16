"""Replay saved sections on a stationary cut. Preserve incompatible projections as controls."""
from pathlib import Path
import sys
import numpy as np

from phase import (G, Profile, compliance, ell, frozen, m, maximum, measures,
                   precision, save, target)
from checks import bound, warm_start
from loading import run_name
from cut import Cut, fraction, hold


def read_state(root, space, n, order=8):
    source = root/"sections"/run_name(space, n, order=order)/"parent.npz"
    if n == 64 and order == 8:
        source = root/"data"/(space+".npz")
    with np.load(source) as values:
        return {key:frozen(values[key]) for key in values}


def source_check(s, data, cut):
    """Compare the transferred state against its actual previous obstacle before freezing."""
    D, parent = data["D"], data["lower"]
    t, A, U = data["t"], data["A"], data["U"]
    assert np.array_equal(s.weights, data["weights"]) and np.array_equal(s.x*ell, data["r"])
    assert np.array_equal(s.nodes*ell, data["edges"])
    assert np.all(D>=parent) and np.all(data["absolute"]>=abs(A)-1.e-18)
    assert data["travel"]>=abs(U)-1.e-16
    rows, T = cut.stress_rows(t)
    original = s.original_rows(D,t)
    free = (D>parent)[s.ids]
    fixed = ~free
    fixed[[0,-1]] = False
    reference = measures(s, s.evaluate(D, U))
    density = cut.inventory(t,A)
    Z = A+t/G
    wall = cut.w@Z
    u = cut.displacement(Z)
    offset = Z-cut.D@u
    assert abs(u[-1]-wall)<1.e-16 and maximum(cut.project(offset))<1.e-15
    if s.strain.space == "Q2":
        assert maximum(u-cut.unit*T/G)<1.e-15
    residual = dict(momentum=maximum(rows), reaction_Pa=abs(T-data["T"]),
        free=maximum(original[free]), wrong=max(0.,-min(original[fixed])),
        phase_error=maximum(original-data["phase_rows"]), density=maximum(density),
        inventory_m=abs(cut.w@density), slip_m=abs(cut.w@A-U),
        wall_m=abs(wall-U-s.length*T/G), c_error=abs(1.e12*cut.c-reference["c_um_MPa"]),
        energy=abs(cut.storage(t,A)-reference["bulk"]-reference["spring"]),
        affine_error=maximum(offset), wall_mm=1000*wall, travel_um=1.e6*data["travel"],
        outer_um=1.e6*cut.w@(A*(abs(s.x)>1)))
    for key, limit in dict(momentum=2.e-12, reaction_Pa=1.e-5, free=1.e-10, wrong=1.e-10,
                           phase_error=1.e-10, density=1.e-15, inventory_m=1.e-16, slip_m=1.e-16,
                           wall_m=1.e-16, c_error=1.e-12, energy=1.e-9).items():
        assert residual[key]<limit, (key, residual)
    if s.strain.space == "Q2":
        assert residual["affine_error"] < 1.e-15
    return residual


def projection(s, cut, data):
    """Same U, first impose absolute Q2 compatibility, then test every phase row."""
    D, t, A, U = (data[k] for k in ("D", "t", "A", "U"))
    T, stress, shear = cut.absolute(U)
    R = s.original_rows(D,stress)
    weak, reaction = cut.stress_rows(stress)
    assert maximum(weak)<1.e-13 and abs(reaction-T)<1.e-5
    assert abs(cut.w@shear-U)<1.e-16 and maximum(cut.inventory(stress,shear))<1.e-15
    moment = s.evaluate(D,U)
    assert maximum(stress-moment["stress"])<1.e-5 and maximum(shear-moment["A"])<1.e-14
    # Merely projecting the derivative with an ordinary mass matrix gives
    # different stress moments. An output cell mean is also not a native state.
    projected = G*(1-cut.F)*cut.project(A+t/G)
    average = np.repeat(stress.reshape(s.cells,-1)@s.strain.w, s.order)
    mean_phase = np.repeat(D[s.ids].reshape(s.cells,3).mean(axis=1),s.order)
    mean_H = compliance(mean_phase,m)
    mean_inventory = (mean_H/(1+mean_H))*(stress/G+shear)-shear
    active = np.flatnonzero(R[1:-1] < -1.e-10)+1
    j = int(np.argmin(R[1:-1]))+1
    return dict(wall_Pa=T-data["T"], stress_Pa=maximum(stress-t), shear=maximum(shear-A),
                momentum=maximum(weak), slip_m=cut.w@shear-U, row=j, x=s.control_x[s.ids[j]],
                R=R[j], first=int(active[0]) if len(active) else -1, negative=len(active),
                inventory_m=cut.w@cut.inventory(stress,shear),
                energy=cut.storage(stress,shear)-cut.storage(t,A),
                projected_force_Pa=maximum(cut.stress_rows(projected)[0])*G,
                mean_stress_density=maximum(cut.inventory(average,shear)),
                mean_stress_R=min(s.original_rows(D,average)[1:-1]),
                mean_phase_density=maximum(mean_inventory), mean_phase_m=cut.w@mean_inventory)


class Replay(Profile):
    """Keep a failed private iterate solely as a possible next starting guess."""
    def evaluate(self, D, U, tangent=False):
        if tangent:
            self.last_trial = D
        return super().evaluate(D,U,tangent)


def resolve(s, lower, U):
    """A second attempt can finish a slowly expanding free set on a fine mesh."""
    try:
        state, report = s.advance(lower,U,lower)
        return state, report, None
    except ArithmeticError as failure:
        state, report = s.advance(lower,U,s.last_trial)
        return state, report, failure.args[0]


def small_cycle(cut, data):
    """Relative Q2 increments at f=0, compared to an independent section calculation."""
    s, D = cut.s, data["D"]
    t, A = data["t"], data["A"]
    U, wall, work = data["U"], cut.w@(A+t/G), precision(0.)
    energy = cut.storage(t,A)
    for factor in (.99, .995, 1.):
        end = data["U"]*precision(str(factor))
        old = cut.stress_rows(t)[1]
        t, A, delta = cut.elastic(t,A,end-U)
        U, wall = end, wall+delta
        rows, T = cut.stress_rows(t)
        work += (old+T)*delta/2
        expected = s.evaluate(D, U)
        R = s.original_rows(D,t)
        assert min(R[1:-1]) >= -1.e-10
        assert maximum(rows)<1.e-13 and abs(cut.w@A-U)<1.e-16
        assert maximum(cut.inventory(t,A))<1.e-15
        error = work-(cut.storage(t,A)-energy)
        assert abs(error)<1.e-9
        difference = maximum(t-expected["stress"])
        if s.strain.space=="Q2" or factor==1:
            assert difference<1.e-5
        yield dict(factor=factor, T_MPa=T/1.e6, U_um=U*1.e6, wall_mm=wall*1000, work=work,
                   energy_error=error, row=maximum(rows), phase_min=min(R[1:-1]),
                   delta_T_Pa=T-expected["t"], stress_error_Pa=difference,
                   shear_error=maximum(A-expected["A"]), slip_error=cut.w@A-U)


def reactivation(cut, D, t):
    """Locate the sign change on the actual frozen reload, including an optional reference offset."""
    s = cut.s
    def rows(factor):
        # Unload/reload from the same state. The phase and initial strain remain fixed.
        delta = target*(factor-1)
        stress = t+G*(1-cut.F)*(cut.D@cut.unit)*(delta/cut.J)
        return s.original_rows(D,stress)[1:-1]
    values = rows(precision(1))
    result = dict(parent_min=values.min(), parent_row=values.argmin()+1)
    for key, limit in (("zero",0.),("check",1.e-10)):
        low, high = precision(.98), precision(1.02)
        assert rows(low).min()>0 and rows(high).min()<0
        for _ in range(40):
            mid = (low+high)/2
            if rows(mid).min() < -limit:
                high = mid
            else:
                low = mid
        result[key+"_low_um"] = 1.e6*target*low
        result[key+"_high_um"] = 1.e6*target*high
        result[key+"_row"] = rows(high).argmin()+1
    return result


def brackets(cut, state, approach):
    """Sample fixed physical increments and solve freely at the first failing load."""
    s = Replay(round(1/cut.s.dx), "Q2", cut.s.order)
    D = state["D"]
    for fraction_step in ("0.01", "0.001", "0.0001", "0.00001", "0.000001"):
        step = target*precision(fraction_step)
        for i in range(-3,2):
            U = target+i*step
            T, t, _ = cut.absolute(U)
            R = s.original_rows(D,t)
            if min(R[1:-1]) < -1.e-10:
                break
            prior = U
        assert i>-3 and min(R[1:-1]) < -1.e-10
        retained, _, _ = resolve(s,D,prior)
        assert maximum(retained["D"]-D) == 0.
        moved, check, failure = resolve(s,D,U)
        assert maximum(moved["D"]-D)>0.
        yield dict(approach=approach, step_um=1.e6*step, low_um=1.e6*prior, high_um=1.e6*U,
                   frozen_R=min(R[1:-1]), row=np.argmin(R[1:-1])+1, frozen_T_MPa=T/1.e6,
                   free_T_MPa=moved["t"]/1.e6, growth=maximum(moved["D"]-D),
                   free=check["free"], wrong=check["wrong"], retried=int(failure is not None))


def retained(s, data):
    """Transfer the partial unload and zero-slip states including traversed shear."""
    parent = data
    for label, U in (("partial",target/2), ("zero",0.)):
        state, _ = s.advance(parent["D"], U, parent["D"])
        assert np.array_equal(parent["D"],state["D"])
        parent = dict(parent, lower=parent["D"], D=state["D"], t=state["stress"], A=state["A"],
                      U=U, T=state["t"], phase_rows=state["R"],
                      absolute=parent["absolute"]+abs(state["A"]-parent["A"]),
                      travel=parent["travel"]+abs(U-parent["U"]))
        yield label,parent


def reproduce(root):
    """A single saved state, one absolute Q2 solve and the first violated row."""
    s = Profile(64,"Q2")
    data = read_state(root,"uniform",64)
    D = data["D"]
    cut = Cut(s,compliance(s.P@D,m))
    result = projection(s,cut,data)
    before = s.original_rows(D,data["t"])
    after = s.original_rows(D,cut.absolute(data["U"])[1])
    assert result["negative"] > 0 and min(before[1:-1]) >= -1.e-10
    print("U (µm)", data["U"]*1.e6, "change in T (Pa)",result["wall_Pa"])
    print("row, cell, Bernstein index, x, phase coefficient, R before and after (J/m²)")
    for j in (result["first"], result["row"]):
        print(j, j//3, j%3, s.control_x[s.ids[j]], D[s.ids[j]], before[j], after[j])


def comparison(root, s, rest):
    """Read both traces on the right half and follow the same center test across reload."""
    out = root/"data"
    profiles = {"relaxed":rest["D"]}
    for space in ("uniform", "Q2"):
        profiles[space] = read_state(root,space,64)["D"]
    faces = []
    for i in range(s.cells//2,s.cells//2+137):
        row = dict(r_mm=s.nodes[i]*ell*1000)
        for key,D in profiles.items():
            row[key+"_minus"], row[key+"_plus"] = D[s.ids[3*i-1:3*i+1]]
        faces.append(row)
    save(out,"profiles",faces)
    rows = []
    for case,name in (("projected","uniform"),("matched","Q2")):
        D = profiles[name]
        cut = Cut(s,compliance(s.P@D,m))
        for shift in np.linspace(-.125,.075,41):
            _, t, _ = cut.absolute(target+shift*1.e-9)
            R = s.original_rows(D,t)
            rows.append(dict(case=case, offset_nm=shift, center=R[3*s.cells//2],
                             minimum=min(R[1:-1])))
    save(out,"center",rows)


def run(root):
    out = root/"data"
    incoming, projected, corrections, retries, histories = [], [], [], [], []
    pairs, returns, onset, scans = [], [], [], []
    for n in (8,16,32,64,128,192,256):
        for space in ("uniform","Q2"):
            key = dict(space=space,n=n)
            data = read_state(root,space,n)
            s = Profile(n,space)
            D = data["D"]
            cut = Cut(s,compliance(s.P@D,m))
            incoming.append(dict(**key,**source_check(s,data,cut)))
            returns.extend(dict(**key,**row) for row in small_cycle(cut,data))
            onset.append(dict(**key,order=8,**reactivation(cut,D,data["t"])))
            if n in (16,64,256):
                for steps in (4,32):
                    histories.append(dict(**key,**hold(cut,data["t"],data["A"],steps,D)))
            if n==64:
                pairs.append(dict(**key,**cut.work_pair(target)))
                for label, state in retained(s,data):
                    incoming.append(dict(space=space+"-"+label,n=n,**source_check(s,state,cut)))
                    histories.append(dict(space=space+"-"+label,n=n,**hold(cut,state["t"],state["A"],32,D)))
            # Fix the original U and D. Examine the compatibility cost separately.
            receiver = Replay(n,"Q2")
            error = projection(receiver,cut,data)
            projected.append(dict(**key,**error))
            if space=="Q2":
                assert error["negative"]==0
                if n==64:
                    scans.extend(brackets(cut,data,"matched"))
                continue
            assert error["negative"]>0
            onset.append(dict(space="projected",n=n,order=8,**reactivation(cut,D,cut.absolute(target)[1])))
            revised, report, failure = resolve(receiver,D,target)
            corrected = Cut(receiver,revised["H"])
            if failure:
                retries.append(dict(n=n,**failure))
            diff = maximum(revised["D"]-D)
            assert diff>0
            corrections.append(dict(n=n, change=diff, delta_T_Pa=revised["t"]-data["T"],
                                    iterations=report["iterations"],retries=int(failure is not None),
                                    free=report["free"],wrong=report["wrong"]))
            onset.append(dict(space="corrected",n=n,order=8,
                              **reactivation(corrected,revised["D"],revised["stress"])))
            if n==64:
                scans.extend(brackets(cut,data,"projected"))
                scans.extend(brackets(corrected,revised,"corrected"))
                histories.append(dict(space="corrected",n=n,
                                      **hold(corrected,revised["stress"],revised["A"],32,revised["D"])))

    # Change the normal rule on the saved Q8 phase, then regenerate the entire branch.
    for q in (4,12):
        for original in (True, False):
            D = read_state(root,"Q2",64,8 if original else q)["D"]
            s = Profile(64,"Q2",q)
            cut = Cut(s,compliance(s.P@D,m))
            onset.append(dict(space="resampled" if original else "Q2",n=64,order=q,
                              **reactivation(cut,D,cut.absolute(target)[1])))

    # Zero-load obstacle and prescribed 15C fractions. No imported prestress.
    s = Profile(64,"Q2")
    rest, _ = s.advance(bound(s),0.,warm_start(s,0.))
    comparison(root,s,rest)
    cut = Cut(s,rest["H"])
    histories.append(dict(space="unloaded",n=64,**hold(cut,rest["stress"],rest["A"],32,rest["D"])))
    for name in ("flat","taper"):
        F = fraction(name,s.x).astype(precision)
        cut = Cut(s,F/(1-F))
        assert abs(cut.c*1.e12-.925640234495526)<1.e-12
        pairs.append(dict(space=name,n=64,**cut.work_pair(target)))
        _, t, A = cut.absolute(target)
        histories.append(dict(space=name,n=64,**hold(cut,t,A,32)))
    assert abs(pairs[0]["wrong_MPa"])>2 and abs(pairs[-1]["wrong_MPa"])<1.e-10
    for name, data in dict(incoming=incoming, projection=projected, corrected=corrections,
                           retries=retries, holds=histories, compliance=pairs, elastic=returns,
                           onset=onset, brackets=scans).items():
        save(out,name,data)


if __name__ == "__main__":
    if sys.argv[1] == "example":
        reproduce(Path(sys.argv[2]) if len(sys.argv)>2 else Path(__file__).parent)
    else:
        run(Path(sys.argv[1]))
