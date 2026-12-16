"""Check physical arrays on the actual attempt clocks, including all vetoes."""
from pathlib import Path
from types import SimpleNamespace as Record
from hashlib import sha256
import re
import sys
import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent/"inclined-cut-equilibrium"))
from compare import Replay, nfree
import reduced as ref
import section
from reduced import peak, table, k, c, r, beta, F, D

names = ("attempt step parent end dt cumulative energy external energy_error endpoint local "
         "inventory rate midpoint work defect increment").split()
norm = np.linalg.norm


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def attempts(case):
    raw = np.loadtxt(case/"attempts.txt", ndmin=2)
    accepted = np.loadtxt(case/"output-stationary-cuts/band.txt", ndmin=2)
    assert accepted[-1, 1] == 13*D
    count = 0
    previous = None
    for j, values in enumerate(raw, 1):
        a = Record(**dict(zip(names, values)))
        assert a.attempt == j
        a.veto = int(j < len(raw) and raw[j, 1] == a.step)
        a.prefix = case/str(j)
        a.parent_hash = digest(case/f"{j}-parent")
        a.candidate_hash = digest(case/f"{j}-candidate")
        assert previous is None or previous == a.parent_hash, (case, j)
        previous = a.parent_hash if a.veto else a.candidate_hash
        if not a.veto:
            published = accepted[count]
            assert np.array_equal(published[:3], values[[1, 3, 4]])
            assert published[6] == a.cumulative and published[8] == a.endpoint
            assert published[7] < 1.e-13 and published[11] == a.energy_error
            count += 1
        yield a
    assert count == len(accepted)


def read(a, m, old):
    path = str(a.prefix)
    x, z, residual, load, initial, correction = np.fromfile(path+"-rows").reshape(6, -1)
    ray, segment, xx, yy, dr, ds, stress, shear, signed, absolute = np.fromfile(path+"-samples").reshape(-1, 10).T
    age, slip, travel, v, f, T = np.loadtxt(path+"-cuts").T
    assert np.array_equal(ray, m.ray)
    a.geometry = peak(np.c_[xx, yy, dr, ds]-np.c_[m.xy, m.dr, m.ds[m.ray]])
    assert a.geometry < 1.e-14
    a.ratio = a.dt*peak(v)*1.e6
    assert a.veto == (a.ratio > .25) or a.prefix.parent.name == "fixed"
    # Physical inventory uses metres. c in the independent model uses µm/MPa.
    inventory = m.integral@(F*(old.stress/r.G+old.shear)-old.shear)
    fe = 2*f-inventory*1.e12/c
    child = Record(x=x, stress=stress, shear=shear, signed=signed, absolute=absolute,
                   slip=slip, travel=travel, age=age, work=a.cumulative, energy=a.energy)
    trial = Record(z=z, residual=residual, correction=correction, reaction=fe, f=f, v=v, T=T,
                   segment=segment, ds=ds, dr=dr, load=load, initial=initial)
    return trial, child


def check_rows(m, a, old, trial, child):
    """Reassemble the two mixed equations, including the pressure pin and the energy pairing."""
    z = trial.z[m.free]*1.e6
    mid = z.copy()
    mid[:nfree] += old.x[m.free][:nfree]*1.e6
    end = child.x[m.free]*1.e6
    expected = beta(a.parent+a.dt/2)*m.l
    corr = m.correction(mid, trial.f*1.e-6)
    residual = m.K0@mid+corr-expected
    residual[nfree:] = (m.K0@z)[nfree:]
    endpoint = m.K@end+m.column@(trial.reaction*1.e-6)-beta(a.end)*m.l
    measured = trial.residual[m.free]
    line = a.dt*(m.ds@(trial.f*trial.v))
    gate = 1.e-11*max(1.e-12, abs(a.increment))
    inventory = m.integral@(F*(child.stress/r.G+child.shear)-child.shear)
    # Omit the first segment of the most active cut in a copy of the area sum.
    active = np.argmax(abs(trial.v*trial.f*m.ds))
    segment = (m.ray == active) & (trial.segment == 0)
    removed = np.sum(trial.ds[segment]*trial.dr[segment]*trial.f[active]
                     *(child.signed-old.signed)[segment])
    pairing = -2*(z[:nfree]@residual[:nfree]-z[nfree:]@residual[nfree:])/k
    row = dict(midpoint_m=norm(measured), endpoint_m=a.endpoint, local_s=a.local, inventory_m=a.inventory,
               rate_m_s=a.rate, area_J_m=abs(a.defect), gate_ratio=abs(a.defect)/gate,
               energy_J_m=abs(a.energy_error), unexplained_J_m=abs(a.energy_error-pairing),
               row_m=peak(1.e-6*residual-measured), end_norm_m=abs(1.e-6*norm(endpoint)-a.endpoint),
               load_m=peak(1.e-6*expected-trial.load[m.free]), initial_m=peak(trial.initial[m.free]),
               correction_m=peak(1.e-6*corr-trial.correction[m.free]),
               cut_m=peak(1.e-6*(m.B@end)-inventory-child.slip),
               external_J_m=abs(2*(expected@z)/k-a.external), work_J_m=abs(line-a.increment),
               missing_segment_J_m=abs(removed), gate_J_m=gate, geometry_m=a.geometry)
    assert max(row["midpoint_m"], a.midpoint, norm(residual)*1.e-6) < 1.e-13
    assert max(a.endpoint, norm(endpoint)*1.e-6) < 2.e-12
    assert a.local < 1.e-14 and a.rate < 1.e-14 and a.inventory < 1.e-18
    assert max(abs(a.defect), abs(a.work-line), abs(a.increment-line)) <= gate, (a, row)
    assert abs(a.energy_error) < 1.e-5 and row["unexplained_J_m"] < 1.e-7
    assert row["external_J_m"] < 1.e-7
    assert max(row[key] for key in ("load_m", "initial_m", "row_m", "end_norm_m", "cut_m", "correction_m")) < 1.e-15
    return row


def check_budget(errors):
    for key in ("displacement_m", "slip_m", "travel_m", "integrated_m", "correction_m",
                "shear", "native_signed", "native_abs"):
        assert errors[key] < 1.e-12, (key, errors)
    for key in ("velocity_m_s", "speed_m_s", "work_J_m", "energy_J_m"):
        assert errors[key] < 1.e-6, (key, errors)
    for key in ("pressure_Pa", "end_pressure_Pa", "f_Pa", "end_f_Pa", "stress_Pa"):
        assert errors[key] < 1., (key, errors)
    assert max(errors["T_s"], errors["age_s"]) < 1.e-7
    assert errors.get("section_um", 0) <= 1.e-11


def maxima(rows):
    return {key: max(abs(row[key]) for row in rows) for key in rows[0]}


def replay(case, events):
    ref.band = ref.Band(16, 0 if case == "horizontal" else 30)
    direct = .014 if case == "changed" else .0137
    section.alpha = 70*direct
    section.scale = ref.scale = 2*np.exp(-.75/direct)
    m = ref.System(8)
    assert (len(m.s), len(m.dr)) == ((96, 768) if case == "horizontal" else (352, 5184))
    old = Record(x=np.zeros(ref.size), stress=np.full_like(m.dr, r.prestress),
                 shear=np.full_like(m.dr, r.H*r.prestress/r.G), signed=np.zeros_like(m.dr))
    audits, records = [], []
    for a in events:
        trial, child = read(a, m, old)
        audits.append(check_rows(m, a, old, trial, child))
        records.append((a, trial, child))
        if not a.veto:
            old = child
    summary = []
    for perturb in (False, True):
        path = Replay(m, perturb)
        results = [path.step(*record) for record in records]
        maximum = maxima(results)
        check_budget(maximum)
        summary.append(dict(case=case, **maximum))
    return summary, audits, records


def compare_records(case, reference, records):
    assert len(reference) == len(records)
    differences = []
    identical = 0
    for (base, t, q), (a, b, child) in zip(reference, records):
        assert (base.step, base.veto) == (a.step, a.veto)
        identical += (base.candidate_hash == a.candidate_hash)
        if case in ("clean", "same"):
            assert base.candidate_hash == a.candidate_hash, (case, a.attempt)
            assert base.parent_hash == a.parent_hash and np.array_equal(t.z, b.z)
        differences.append(dict(clock_s=max(abs(base.end-a.end), abs(base.dt-a.dt)),
                                displacement_m=peak(q.x[:ref.nv]-child.x[:ref.nv]),
                                velocity_m_s=peak(2*t.z[:ref.nv]/base.dt-2*b.z[:ref.nv]/a.dt),
                                pressure_Pa=peak(t.z[ref.nv:]-b.z[ref.nv:])*r.G,
                                end_pressure_Pa=peak(q.x[ref.nv:]-child.x[ref.nv:])*r.G,
                                f_Pa=peak(t.f-b.f), end_f_Pa=peak(t.reaction-b.reaction),
                                speed_m_s=peak(t.v-b.v), T_s=peak(t.T-b.T), age_s=peak(q.age-child.age),
                                slip_m=peak(q.slip-child.slip), travel_m=peak(q.travel-child.travel),
                                stress_Pa=peak(q.stress-child.stress), shear=peak(q.shear-child.shear),
                                native_signed=peak(q.signed-child.signed), native_abs=peak(q.absolute-child.absolute),
                                integrated_m=peak(q.absolute-child.absolute)*.125,
                                correction_m=peak(t.correction-b.correction),
                                work_J_m=abs(q.work-child.work), energy_J_m=abs(q.energy-child.energy)))
    maximum = maxima(differences)
    check_budget(maximum)
    return dict(case=case, identical=identical, attempts=len(records), **maximum)


def cost(case):
    log = (case/"log").read_text()
    data = np.array([np.loadtxt(path) for path in sorted(case.glob("cost-*"))])
    final = [float(x) for x in re.findall(r"final condensed free residual (\S+),", log)]
    krylov = [float(x) for x in re.findall(r"Growing FGMRES .*?maximum true relative residual (\S+)", log)]
    assert max(final+krylov) <= 8.e-13
    solves = re.findall(r"Growing Newton work: directions=(\d+) prescribed_solves=(\d+).*?backtracks=(\d+)", log)
    directions, prescribed, backtracks = np.sum(np.array(solves, dtype=int), axis=0)
    return dict(case=case.name, ranks=len(data), attempts=len(solves), corrections=directions,
                backtracks=backtracks, prescribed=prescribed, linear_calls=len(final)+len(krylov),
                refinements=sum(map(int, re.findall(r"residual polishes (\d+)", log))),
                fgmres=sum(map(int, re.findall(r"Growing FGMRES iterations (\d+)", log))),
                true_max=max(final+krylov), elapsed_s=float((case/"elapsed").read_text()),
                cpu_s=data[:, 1:3].sum(), max_rank_MiB=data[:, 3].max()/1024)


def controls(root, out):
    line, defect, rounded = np.loadtxt(root/"serial/cancellation.txt")
    gate = max(1.e-12, abs(line))*1.e-11
    assert abs(line-2.1283354106254e-12) < gate and abs(defect) < gate < abs(rounded)
    table(out/"cancellation.csv", [dict(line_J_m=line, wide_error=defect, rounded_error=rounded, gate=gate)])
    tangent = np.loadtxt(root/"krylov/tangent.txt")
    assert np.all(tangent[:, 5] > 0) and np.all(tangent[:, 2] > 0)
    for disjoint in (0, 1):
        result = tangent[tangent[:, 0] == disjoint]
        assert min(result[:, 3]) < 1.e-8 < min(result[:, 4])
        assert max(result[:, 6]) > 1.e-6
    np.savetxt(out/"tangent.csv", tangent, delimiter=",", fmt="%.14g", comments="",
               header="disjoint,epsilon,norm_m,relative,frozen_relative,split_cuts,discarded_residual_m")


def check_action(root, out, records):
    ref.band = ref.Band(16, 30)
    section.alpha = 70*.0137
    section.scale = ref.scale = 2*np.exp(-.75/.0137)
    m = ref.System(8)
    a, trial, _ = records[8]
    assert a.parent == 8*D and a.veto
    theta = records[7][2].age
    x = np.arcsinh(trial.v*1.e6/ref.scale)
    f, _, df, dv = section.midpoint(x, theta, .5*a.dt)
    assert peak(f*1.e6-trial.f) < 1.
    slope = df/(.5*a.dt*dv+c*df)
    actions = []
    for name in ("full", "cross"):
        direction, observed, mask = np.fromfile(root/"krylov"/(name+".bin")).reshape(3, -1)[:, m.free]
        select = mask.astype(bool)
        base = m.K@direction
        if name == "cross":
            assert np.all(base[select] == 0)
        predicted = base+m.column@(slope*(m.B@direction))
        error = norm((predicted-observed)[select])/norm(observed[select])
        assert error < 1.e-8, (name, error)
        actions.append(dict(direction=name, selected=sum(select), norm_m=norm(observed[select]), relative=error))
    table(out/"actions.csv", actions)


def check_publication(root, out, records):
    """Read actual accepted exports. Independently integrate stresses over each Cartesian cell."""
    folder = root/"export/output-stationary-cuts"
    assert (folder/"band.txt").read_bytes() == (root/"serial/output-stationary-cuts/band.txt").read_bytes()
    ref.band = ref.Band(16, 30)
    m = ref.System(8)
    cells = np.arange(256)
    nodes = ref.indices(ref.band, cells)
    # Tensor Simpson rule for mean gradients of the Q2 interpolant.
    x, y = np.meshgrid([0., .5, 1.], [0., .5, 1.])
    grid = np.c_[x.ravel(), y.ravel()]
    weights = np.outer([1., 4., 1.], [1., 4., 1.]).ravel()/36.
    dx, dy = ref.gradients(ref.band, np.zeros(9, dtype=int), grid/16)
    nx, ny = weights@dx, weights@dy
    area = m.ds[m.ray]*m.dr
    phase = .25*256*np.bincount(m.cell, area, minlength=256)
    plane = np.array([-np.sqrt(.75), np.sqrt(.75), .5])
    # The distributed unit-box grid labels its 16x16 coarse cells in
    # Morton order. Verify this permutation at all fitted physical points.
    def physical_cell(label):
        return sum(((label >> (2*j)) & 1) << j | ((label >> (2*j+1)) & 1) << (j+4) for j in range(4))

    rows = []
    for step, record in enumerate([None]+[rec for rec in records if not rec[0].veto]):
        fields = np.loadtxt(folder/f"fields-{step:04}-r0.csv", delimiter=",", skiprows=1,
                            converters={0: lambda s: physical_cell(int(s.split("_")[0]))}, encoding="utf8")
        cuts = np.loadtxt(folder/f"cuts-{step:04}.csv", delimiter=",", skiprows=1)
        points = np.loadtxt(folder/f"points-{step:04}-r0.csv", delimiter=",", skiprows=1,
                            converters={0: lambda s: physical_cell(int(s.split("_")[0]))}, encoding="utf8")
        points = points[np.argsort(points[:, 1])]
        assert np.array_equal(points[:, 0], m.cell)
        points = points[:, 1:]
        assert np.array_equal(points[:, 0], np.arange(len(area)))
        assert peak(points[:, 1:4]-np.c_[m.xy, area]) < 1.e-14 and np.all(points[:, 6] == .25)
        assert np.array_equal(cuts[:, 0], np.arange(len(m.s)))
        if step == 0:
            assert peak(cuts[:, 4]-m.initial().theta) < 1.e-14 and not cuts[:, 5:].any()
            assert peak(points[:, 7]-r.prestress) == 0 and not points[:, 9:].any()
            expected = np.broadcast_to(plane*r.prestress, (len(cells), 3))
        else:
            a, trial, child = record
            assert np.array_equal(cuts[:, 4:], np.c_[child.age, child.slip, child.travel, trial.v, trial.f, trial.T])
            assert np.array_equal(points[:, 7:], np.c_[child.stress, child.shear, child.signed, child.absolute])
            ux, uy = child.x[2*nodes], child.x[2*nodes+1]
            xx, yy = ux@nx, uy@ny
            third = (xx+yy)/3
            elastic = r.G*np.c_[2*(xx-third), 2*(yy-third), ux@ny+uy@nx]
            average = 256*np.bincount(m.cell, area*child.signed, minlength=256)
            expected = elastic+(r.prestress-r.G*average[:, None])*plane
            book = np.genfromtxt(folder/f"balance-{step:04}.csv", delimiter=",", names=True)
            assert book["Wext"] == a.external
            assert abs(book["Df"]-a.increment) <= 1.e-11*max(1.e-12, abs(a.increment))
            for key in ("fracture", "phase_work", "phase_KKT", "transport_energy", "outgoing_transport_energy"):
                assert book[key] == 0
        stress = fields[(fields[:, 1] >= 4) & (fields[:, 1] < 7)]
        measured = expected[stress[:, 0].astype(int), stress[:, 1].astype(int)-4]
        observed = fields[fields[:, 1] == 7]
        phase_error = peak(observed[:, 3]-phase[observed[:, 0].astype(int)])
        stress_error = peak(measured-stress[:, 3])
        assert phase_error < 1.e-13 and stress_error < 1., (step, phase_error, stress_error)
        rows.append(dict(step=step, max_phase=phase_error, max_stress_Pa=stress_error))
    table(out/"publication.csv", rows)


def verify(root, out, cases):
    out.mkdir(parents=True, exist_ok=True)
    histories, totals, errors, checks, comparisons, costs = [], [], [], [], [], []
    curves = {}
    for case in cases:
        path = root/case
        costs.append(cost(path))
        if case == "export":
            check_publication(root, out, curves["serial"])
            continue
        if case.startswith("plain"):
            a = np.loadtxt(path/"output-stationary-cuts/band.txt")
            assert np.array_equal(a, np.loadtxt(root/("krylov" if case == "plain-two" else "serial")/
                                                "output-stationary-cuts/band.txt"))
            continue
        events = list(attempts(path))
        assert len(events) == costs[-1]["attempts"]
        if case in ("same", "split", "joined"):
            parent = "parallel" if case == "joined" else "serial"
            prefix = [a for a, _, _ in curves[parent] if a.step <= 8]
            assert events[0].parent == 8*D and prefix[-1].candidate_hash == events[0].parent_hash
            events = prefix+events
        summary, audits, records = replay(case, events)
        curves[case] = records
        errors.extend(summary)
        checks.append(dict(case=case, **maxima(audits)))
        if case in ("same", "split", "joined", "parallel", "krylov", "clean"):
            comparison = curves["serial"]
            if case == "clean":
                comparison = [record for record in comparison if not record[0].veto]
            if case in ("same", "split", "joined"):
                comparison = comparison[8:]
                records = records[8:]
            comparisons.append(compare_records(case, comparison, records))
        accepted = [a for a in events if not a.veto]
        vetoes = len(events)-len(accepted)
        if case == "fixed":
            assert peak(np.array([a.end for a in accepted])-np.loadtxt(here/"data/fixed.txt")) < 1.e-16
        elif case != "changed":
            assert (len(accepted), vetoes) == ((13, 0) if case == "horizontal" else (16, int(case != "clean")))
        if case == "serial":
            assert events[8].veto and events[8].parent_hash == events[9].parent_hash
            assert abs(events[9].dt-.90*events[8].dt*.25/events[8].ratio) < 1.e-17
            assert audits[8]["missing_segment_J_m"] > audits[8]["gate_J_m"]
        if case == "changed":
            assert abs(events[-1].cumulative-curves["serial"][-1][0].cumulative) > 1.e-5
        for (a, trial, child), audit in zip(curves[case], audits):
            histories.append(dict(case=case, step=a.step, start=a.parent, end=a.end, dt=a.dt, veto=a.veto,
                                  max_speed=peak(trial.v), ratio=a.ratio, slip_um=peak(child.slip)*1.e6,
                                  work=a.cumulative, storage=a.energy, external=a.external, **audit))
        totals.append(dict(case=case, cuts=len(child.slip), samples=len(child.stress), accepted=len(accepted),
                           vetoes=vetoes, work=a.cumulative, slip_um=peak(child.slip)*1.e6, storage=a.energy,
                           external=sum(event.external for event in accepted)))
        print(totals[-1], flush=True)
    for name, data in (("attempts", histories), ("totals", totals), ("replay", errors), ("gates", checks),
                       ("equivalence", comparisons), ("cost", costs)):
        if data:
            table(out/(name+".csv"), data)
    if "krylov" in cases:
        controls(root, out)
        check_action(root, out, curves["krylov"])


if __name__ == "__main__":
    default = "serial parallel krylov fixed horizontal clean same split joined changed export plain plain-two"
    verify(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:] or default.split())
