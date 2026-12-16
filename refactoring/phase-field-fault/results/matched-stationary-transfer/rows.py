"""Audit both obstacles and the actual in-memory and archived arithmetic."""
from pathlib import Path
import sys

import gmpy2 as mp
import numpy as np
from fixtures import G, Kf, Profile, ell, precision, target
from phase import maximum, save


def reference_rows(path):
    """Decode the C++ input at 113 bits and integrate the weak form at 192.

    The gradient product is a quadratic. Integrate it from endpoint
    derivatives with Simpson's rule. Apply both fluxes to separate traces.
    """
    with path.open() as stream, mp.context(precision=192):
        count, order = map(int, stream.readline().split())

        def values():
            return [mp.mpfr(token, 113) for token in stream.readline().split()]

        _, width, G, m, length, density, penalty, *_ = values()
        rule = [values() for _ in range(order)]
        gradient = 2*density*length**2
        left = [-2/width, 2/width, 0]
        right = [0, -2/width, 2/width]
        phase, rows = [], []
        for i in range(count):
            phase.append(values()[3:])
            d = phase[i]
            gl, gr = 2*(d[1]-d[0])/width, 2*(d[2]-d[1])/width
            bulk = [width*(density/3+gradient*(gl*l+(gl+gr)*(l+r)+gr*r)/6)
                    for l, r in zip(left, right)]
            for xi, dr in rule:
                stress, _, _ = values()
                N = [(1-xi)**2/4, (1-xi**2)/2, (1+xi)**2/4]
                phi = sum(a*b for a, b in zip(d, N))
                drive = m*(1+3*phi)*stress**2/(2*G*(1-phi)**3)
                for j in range(3):
                    bulk[j] -= N[j]*dr*drive
            rows.extend(bulk)

        for i in range(1, count):
            a, b = phase[i-1], phase[i]
            jump = a[2]-b[0]
            average = ((a[2]-a[1])+(b[1]-b[0]))/width
            for j, slope in enumerate(right+left):
                value = int(j == 2)-int(j == 3)
                rows[3*i-3+j] += gradient*((penalty*jump/width-average)*value-slope*jump/2)
        return rows


def original_onset(rows, zero):
    drive = zero[1:-1]-rows[1:-1]
    assert np.all(drive > 0)
    return tuple((1-np.sqrt(np.min((zero[1:-1]+tol)/drive)))*target*1.e9 for tol in (0, 1.e-10))


def audit(folder, runs, out):
    table, matched = [], {}
    for path in sorted(folder.glob("*.npz")):
        name = path.stem
        data = np.load(path)
        n, order = int(data["n"]), int(data["order"])
        s = Profile(n, "Q2", order)
        D, lower = data["D"][s.ids], data["lower"][s.ids]
        free = D > lower
        free[[0, -1]] = False
        mass = Kf*s.dz/3
        assert abs(mass-1250/n) < 1.e-12
        raw = np.loadtxt(runs/"serial"/(name+".rows"), dtype=precision)
        parallel = np.loadtxt(runs/"parallel"/(name+".rows"), dtype=precision)
        assert np.array_equal(raw, parallel)
        series = {int(k): raw[raw[:,0] == k,1] for k in np.unique(raw[:,0])}
        zero, rows = series[100], series[101]
        research = s.original_rows(data["D"], data["t"])
        unloaded = s.original_rows(data["D"], np.zeros_like(data["t"]))
        old_raw, old_threshold = original_onset(research, unloaded)
        wide = reference_rows(path.with_suffix(".in"))
        with mp.context(precision=192):
            printed = (runs/"serial"/(name+".rows")).read_text().splitlines()
            errors = [abs(mp.mpfr(line.split()[1])-r) for line, r in zip(printed[len(rows):], wide)]
        assert len(errors) == len(rows)
        error = float(max(errors))
        assert error < 1.e-25 and maximum(rows-research) < 1.e-10, (name, error)
        projected = maximum((D-np.clip(D-rows/mass,lower,1))[1:-1])
        current = maximum((D-np.clip(D-rows/mass,D,1))[1:-1])
        negative = np.flatnonzero(rows[1:-1] < -1.e-10)+1
        failed = np.union1d(negative, np.flatnonzero(free & (abs(rows) >= 1.e-10)))
        raw_nm, threshold_nm = original_onset(rows,zero)
        table.append(dict(case=name, prior_first=failed[0] if failed.size else -1,
                          prior_value=rows[failed[0]] if failed.size else 0,
                          current_value=rows[negative[0]] if negative.size else 0,
                          current_first=negative[0] if negative.size else -1, negative=len(negative),
                          worst=1+np.argmin(rows[1:-1]), min_J_m2=rows[1:-1].min(),
                          scaled_min=rows[1:-1].min()/mass, free_J_m2=maximum(rows[free]),
                          prior_projected=projected, current_projected=current,
                          left_wall=rows[0], right_wall=rows[-1], center_left=rows[len(rows)//2-1],
                          center_right=rows[len(rows)//2], advance_nm=threshold_nm, sign_nm=raw_nm,
                          wall_advance_nm=threshold_nm*(target+s.length*data["T"]/G)/target,
                          min_15D=research[1:-1].min(), negative_15D=sum(research[1:-1] < -1.e-10),
                          advance_15D_nm=old_threshold, sign_15D_nm=old_raw,
                          max_delta_15D=maximum(rows-research), mp_error=error))
        if name.startswith("matched"):
            assert not failed.size and max(projected,current) < 5.e-10
            assert np.array_equal(rows,series[0])
            before = [line.split()[1] for line in printed if line.startswith("101 ")]
            restored = [line.split()[1] for line in printed if line.startswith("0 ")]
            assert len(before)==len(rows) and before==restored
            assert min(series[4][1:-1]) >= -1.e-10
            matched[name] = series
        if name == "converted64":
            assert failed[0] == 404 and negative[0] == 406
            np.testing.assert_allclose([min(rows),threshold_nm],[-9.4758362e-5,.06296165],rtol=1.e-5)
            # Include each free control on the nonnegative side. Control
            # positions label rows and do not imply nodal interpolation.
            positions = np.arange(len(rows))//3+(np.arange(len(rows))%3)/2
            positions = 1000*(positions*s.dz-s.length/2)
            save(out, "free_rows", [dict(row=i,r_mm=positions[i],R_J_m2=float(rows[i]))
                                   for i in np.flatnonzero(free & (positions>=0))])
        if name == "rounded":
            assert len(negative)>0
            rounded = rows
            crossed, = np.flatnonzero((rows < -1.e-10) != (research < -1.e-10))
            delta_surface = zero[crossed]-unloaded[crossed]
            delta_drive = delta_surface-rows[crossed]+research[crossed]
            assert abs(delta_drive)<1.e-14 and abs(delta_surface)>1.e-12
            save(out, "threshold", [dict(row=crossed, original=research[crossed], stored=rows[crossed],
                                         surface_change=delta_surface, drive_change=delta_drive,
                                         surface_max=maximum(zero-unloaded),
                                         difference_form_max=maximum(zero-s.surface_rows(data["D"])))])
        if name == "matched64":
            unrounded = D.copy()
    save(out, "equilibrium", table)

    # Perturb only the two traces in the pure penalty contribution.
    difference = unrounded.astype(float).astype(precision)-unrounded
    jumps = difference[2:-1:3]-difference[3::3]
    multiplier = 2*Kf*ell**2*90/(ell/64)
    penalty = np.zeros_like(difference)
    penalty[2:-1:3] = multiplier*jumps
    penalty[3::3] = -multiplier*jumps
    delta = rounded-matched["matched64"][101]
    index = np.argmin(rounded)
    assert maximum(delta-penalty)<.04*maximum(delta)
    save(out,"precision",[dict(max_delta_D=maximum(difference), jump=maximum(jumps),
          factor_J_m2=multiplier, penalty_J_m2=maximum(penalty), change_J_m2=maximum(delta),
          remainder_J_m2=maximum(delta-penalty), worst=index, observed=delta[index], predicted=penalty[index])])

    reloads = []
    for name, series in matched.items():
        n = 64 if name.endswith("64") else 8
        for step, factor in [(0,1),(4,1),(7,.9),(8,1),(9,1.000001)]:
            rows, zero = series[step], series[100]
            deviation = maximum(rows-(zero-precision(str(factor))**2*(zero-series[101])))
            assert deviation < 1.e-10 and ((rows[1:-1].min() < -1.e-10) == (step==9))
            reloads.append(dict(case=name,step=step,slip_um=precision(str(factor))*target*1.e6,
                                min_J_m2=rows[1:-1].min(),scaled_min=rows[1:-1].min()*n/1250,
                                negatives=sum(rows[1:-1]<-1.e-10),identity_J_m2=deviation))
    save(out,"reload",reloads)


if __name__ == "__main__":
    audit(*map(Path,sys.argv[1:]))
