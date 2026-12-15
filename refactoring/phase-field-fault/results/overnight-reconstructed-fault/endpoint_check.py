"""C++ wall-driven implicit trial against 9D and independent field integrals."""
import csv
from pathlib import Path
import subprocess
import sys

import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent/"endpoint-equilibrium"))
from endpoint import G, Slab, loading
from evolution import State, step
from line import section_data, signed_entry


def save(file, rows):
    with file.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def solve(root, folder, slab, loaded, control, duration):
    s = slab.s
    model, _ = section_data(slab, loaded, "signed")
    signed = control != "quiet"
    parent = signed_entry if signed else State(.0015, 1., .0015*(1+.5/model.J))
    if control == "reverse":
        parent = State(-parent.U, parent.age, -parent.wall)
    changes = [0., 0., -1.e-5, 0., 1.e-5, 0.]
    walls = parent.wall + np.cumsum(changes)*np.sign(parent.U)
    folder.mkdir()
    coefficients = np.pad(loaded["D"][s.ids], 3*s.cells//2).reshape(-1, 3)
    with (folder/"input").open("w") as out:
        print(len(coefficients), *slab.xi, *slab.w, file=out)
        np.savetxt(out, coefficients, "%.17g")
        print(int(signed), *parent, file=out)
        for wall in walls:
            print(duration, wall, file=out)
    with (folder/"input").open() as data, (folder/"summary").open("w") as out:
        subprocess.run([root/"slab"], cwd=folder, stdin=data, stdout=out, check=True)
    history = np.loadtxt(folder/"states").reshape(len(walls)+1, -1, 13, 3)
    summary = np.loadtxt(folder/"summary")
    # Check the affine Z recovery between sites as well as at Q8 nodes.
    xi = np.r_[slab.xi, [-1., -.51, 0., .39, 1.]]
    x = (xi+1)/2
    d = coefficients@np.array([(1-x)**2, 2*x*(1-x), x*x])
    H = 24*d*(1+d)/(1-d)**2
    p, inv = slab.strain(H[:, :8].ravel())
    c, l, _ = inv
    shape = c[:, None]+l[:, None]*xi
    weights = s.dz*slab.w
    check = np.testing.assert_allclose
    rows = []
    profile = slab.evaluate(loaded["D"], .003)
    for i, (fields, numbers) in enumerate(zip(history, summary)):
        J, rate, f, mid_age, U, age, wall, fend, instant = numbers
        check(J, model.J, rtol=1.e-12)
        if i:
            if signed:
                reference = step(model, "M", parent, walls[i-1], duration)
                stage = reference.stages[0]
                ref = reference.end
                check([rate,f,mid_age,instant,fend], [stage.speed,stage.friction,stage.state.age,
                                                      ref.speed,ref.friction], atol=1.e-10, rtol=1.e-9)
                target = ref.state
            else:
                target = State(wall/(1+.5/model.J), parent.age, wall)
            check([U,age,wall], target, atol=1.e-14, rtol=1.e-12)
        z, strain, stress = np.moveaxis(fields,-1,0)
        # Solve the independent moment basis at the reference inventory.
        expected_U = parent.U if not i else target.U
        reaction = model.force(parent if not i else target) if signed else 0.
        effective = shape*expected_U/model.J
        expected_t = G*effective/(1+H)+reaction
        expected_a = H/(1+H)*effective
        check(stress, expected_t, atol=1.e-10, rtol=1.e-9)
        check(strain, expected_a, atol=1.e-14, rtol=1.e-12)
        check(z, expected_a + expected_t/G, atol=1.e-14, rtol=1.e-12)
        t = stress[:, :8]
        a = strain[:, :8]
        shear = G*(wall-U)/.5
        weak = np.max(abs((t-shear)@np.array([slab.w, slab.w*slab.xi]).T))
        integral = np.sum(a@weights)
        check([weak,integral-U],0.,atol=1.e-10)
        bulk = np.sum((t**2)@weights)/(2*G)
        spring = .5*np.sum(((t-fend)*a)@weights)
        check([bulk,spring],model.storage(State(U,age,wall)),rtol=1.e-10,atol=1.e-13)
        old = history[max(i-1,0),:,:8,1]
        delta = a-old
        travel = np.sum(abs(delta)@weights)
        signed_delta = np.sum(delta@weights)
        work = (wall-parent.wall)*.5*(shear+G*(parent.wall-parent.U)/.5)
        defect = work-(bulk+spring-sum(model.storage(parent)))-duration*rate*f
        assert abs(defect) < 1.e-12
        if i:
            assert abs(signed_delta-duration*rate)<1.e-14
            if not signed and i<=2:
                assert travel < 5.e-13
        # Physical Bernstein action on the full uncondensed central strip.
        native = slice(s.cells//2, -s.cells//2)
        phase = d[native,:8].ravel()
        slope = 24*(1+3*phase)/(1-phase)**3
        drive = slope*(t[native].ravel()-fend)**2/(2*G)
        raw = profile["surface"]-s.N.T@(s.weights*drive)
        target_row = profile["surface"]-s.N.T@(s.weights*profile["Y"])*(U/.003)**2
        check(raw,target_row,atol=1.e-10,rtol=1.e-9)
        rows.append(dict(cells=s.cells, control=control, dt=duration, step=i, U_m=U, age_s=age,
                         mid_m_s=rate, end_m_s=instant, mid_Pa=f, end_Pa=fend,
                         signed_m=signed_delta, absolute_m=travel, bulk=bulk, spring=spring,
                         wall_work=work, friction=duration*rate*f, defect=defect, weak_Pa=weak,
                         moment_m=integral-U, max_stress_Pa=np.max(abs(stress-expected_t)),
                         max_a=np.max(abs(strain-expected_a)), raw_min=float(min(raw[1:-1])),
                         row_error=float(max(abs(raw-target_row)))))
        if i:
            parent = target
    return rows


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    results = []
    for n in (128, 256):
        slab = Slab(root/"initial", f"base-{n}", "Q2")
        loaded = list(loading(slab, 6))[-1][1]
        for name in ("quiet","signed","reverse"):
            results += solve(root, root/f"{name}-{n}", slab, loaded, name, .25)
        if n == 128:
            for k in (1,2):
                solve(root, root/f"retry-{k}", slab, loaded, "signed", .25/2**k)
    save(root/"measure/endpoint.csv", results)
    for key in ("weak_Pa","moment_m","max_stress_Pa","max_a","defect","row_error"):
        print(key,max(abs(row[key]) for row in results))
