"""B1 probe. Verify each transport leg and the state on either side of it."""
from pathlib import Path
import sys

import numpy as np

from check import write
from check_finite_slip import frame
from inventory import ledger, stress
from mobile import project, advect, reconstruct, depart
from records import Pilot, check, compliance, exact, peak
from run import G, H, B


def publication(p):
    old, new, d, e = p.start, p.end, p.first, p.second
    check(d["phi0"], old["phi"])
    check(d["phi1"], p.trial["phi"])
    check(d["phi1"], e["phi0"])
    check(e["phi1"], new["phi"])
    for k in ("xx", "yy", "xy"):
        check(d["stress"+k], old["tau"+k])
        check(d["A"+k], old["A"+k])
        check(e["transport"+k], new["tau"+k])
        check(e["arrived"+k], new["A"+k])
    check(stress(e, "transport")[2], new["tauzz"])
    for key in ("signed", "absolute"):
        check(d[key+"0"], old[key+"_shear"])
        check(e[key+"1"], new[key+"_shear"])
    check(d["arrivedyy"]-d["arrivedxx"], p.trial["parent_a"])
    check(.5*(d["transportyy"]-d["transportxx"]), p.trial["parent_tau"])
    check(e["Ayy"]-e["Axx"], p.raw["returned_a"])
    check(.5*(e["stressyy"]-e["stressxx"]), p.raw["returned_tau"])
    check(e["signed0"], p.raw["signed_shear"])
    q = e["signed0"]/(2*H)
    check(p.raw["returned_a"], (2*B-1)*p.trial["parent_a"]+2*B*H*q)


def verify_leg(p, leg):
    data = p.first if leg == 1 else p.second
    check(data["time"], leg*H)
    check(data["duration"], H)
    grid = lambda k: p.grid(data[k])
    C, target = compliance(grid("phi0")), compliance(grid("phi1"))
    a = grid("Ayy")-grid("Axx")
    predicted = reconstruct(a, C, target, .96, 10)
    errors = dict(ranks=p.ranks, leg=leg)

    def compare(name, computed, recorded):
        check(computed, recorded)
        errors[name] = peak(computed-recorded)

    phase = advect(grid("phi0"), .96, 10, 0., True)
    compare("phase", phase, grid("phi1"))
    source = a[C > 0]/C[C > 0]
    check(data["low"], source.min())
    check(data["high"], source.max())
    for name, key in [("projected", "projection"), ("local", "local"), ("donor", "donor"),
                      ("change", "change"), ("final", "arrived")]:
        compare(name, predicted[name], grid(key+"yy")-grid(key+"xx"))
        check(grid(key+"xy"), 0.)
        check(grid(key+"yy")+grid(key+"xx"), 0.)
    for key, inlet in (("xx", -2500.125), ("yy", 2500.125), ("xy", 0.)):
        dg = project(grid("stress"+key))
        compare("projection_"+key, dg, grid("dg"+key))
        compare("transport_"+key, advect(dg, .96, 10, inlet), grid("transport"+key))
    pos, neg = [depart(.5*(grid("absolute0")+sign*grid("signed0")), .96) for sign in (1, -1)]
    compare("signed", np.maximum(pos, 0.)-np.maximum(neg, 0.), grid("signed1"))
    compare("absolute", np.maximum(pos, 0.)+np.maximum(neg, 0.), grid("absolute1"))
    errors.update(clip_peak=peak(predicted["correction"]), clipped=np.sum(abs(predicted["correction"]) > 1.e-12),
                  stress_projection=peak(grid("stressxx")-grid("dgxx")))
    return errors, {key: p.flat(value) for key, value in predicted.items()}


def receivers(p, results):
    rows = []
    bad = abs(.5*(p.trial["parent_tau"]+p.trial["returned_tau"])-2500)
    order = np.lexsort((p.y, p.x))
    first = order[bad[order] > 600][0]
    assert first == 36*472+5
    for leg, (d, r) in enumerate(zip((p.first, p.second), results), 1):
        target, rate, tau, a = exact(p.x, p.y, .03*leg, leg == 2)
        C, C1 = compliance(d["phi0"]), compliance(d["phi1"])
        for label, i in (("first", first), ("worst", bad.argmax()),
                         ("limiter", abs(r["correction"]).argmax()), ("loaded", abs(d["Axx"]).argmax())):
            F = C[i]/(1+C[i])
            row = dict(leg=leg, label=label, cell=int(d["cell"][i]), q=int(d["q"][i]), x=p.x[i], y=p.y[i],
                       H0=C[i], F0=F, H1=C1[i], F1=C1[i]/(1+C1[i]), exact_phi=target[i],
                       exact_a=a[i], exact_tau=tau[i], exact_q=rate[i], rigid_error=bad[i])
            row.update({k: v[i] for k, v in d.items() if k not in ("cell", "q")})
            row["Azz"] = -row["Axx"]-row["Ayy"]
            for key in ("xx", "yy", "zz", "xy"):
                row["Z"+key] = row["A"+key]/F if F else "intact"
            row["plane_change"] = r["change"][i]+r["donor"][i]-r["local"][i]
            row.update({k: r[k][i] for k in ("raw", "correction", "final")})
            rows.append(row)
    return rows


def sums(p):
    N = frame(p.x, p.y, .03)[2]
    trial = p.trial
    C = compliance(trial["phi"])
    free = (C*trial["parent_tau"]/G-trial["parent_a"])/(H*(1+C))
    mobility = C/((1+C)*G*B*H)
    records, parts = [], []
    for rank in range(p.ranks):
        weights = p.area*(p.owner == rank)
        load = N.T @ (weights*free)
        K = N.T @ ((weights*mobility)[:, None]*N)
        data = np.loadtxt(p.case/f"sums-{rank}.txt").reshape(-1, 2, 20)
        check(data[0, 0], np.r_[load, K.ravel()], 1.e-16)
        parts.append(data)
        for j in range(4):
            records.append(dict(ranks=p.ranks, rank=rank, points=np.sum(p.owner == rank), vertex=j,
                                independent=load[j], local=data[0, 0, j], summed=data[0, 1, j],
                                K_local=data[0, 0, 4+5*j], K_summed=data[0, 1, 4+5*j]))
    total = sum(x[:, 0] for x in parts)
    for rank in parts:
        np.testing.assert_array_equal(rank[:, 1], total)
    return records, total


def differences(one, two):
    rows = []
    for leg, (a, b) in enumerate(((one.first, two.first), (one.second, two.second)), 1):
        if leg == 1:
            for key in a:
                np.testing.assert_array_equal(a[key], b[key])
        for name in ("stress", "dg", "transport"):
            u, v = stress(a, name), stress(b, name)
            for k, x, y in zip(("xx", "yy", "zz", "xy"), u, v):
                i = abs(x-y).argmax()
                outside = ~np.isclose(x, y, atol=1.e-8, rtol=3.e-11)
                rows.append(dict(leg=leg, field=name, component=k, peak=abs(x[i]-y[i]),
                                 cell=i//36, q=i%36, two_owner=two.owner[i], count=outside.sum(),
                                 one=x[i], two=y[i]))
    return rows


def retry(root):
    parent, trial, retry_parent, retry_trial, clean, short = [
        np.fromfile(root/name/f"leg-{leg}-0.bin").reshape(-1, 43)
        for name, leg in (("veto", 1), ("veto", 2), ("veto", 3), ("veto", 4), ("clean", 1), ("clean", 2))]
    check(parent[:, 3], .005)
    check(retry_parent[:, 3], .0025)
    np.testing.assert_array_equal(parent[:, [0, 1, 4, 6, 7, 8, 30, 31, 32, 39, 40]],
                                  clean[:, [0, 1, 4, 6, 7, 8, 30, 31, 32, 39, 40]])
    np.testing.assert_array_equal(retry_parent, clean)
    np.testing.assert_array_equal(retry_trial, short)
    assert peak(trial[:, 7]-short[:, 7]) > 1.e-4


def run(root, out):
    out.mkdir(parents=True, exist_ok=True)
    retry(root)
    one, two = Pilot(root, 1), Pilot(root, 2)
    energy, discrete, reductions, totals = [], [], [], []
    for pilot in (one, two):
        publication(pilot)
        results = []
        for leg in (1, 2):
            errors, arrays = verify_leg(pilot, leg)
            discrete.append(errors)
            results.append(arrays)
        if pilot.ranks == 1:
            write(out/"receivers.csv", receivers(pilot, results))
        energy.append(ledger(pilot, [r["raw"] for r in results]))
        local, total = sums(pilot)
        reductions.extend(local)
        totals.append(total)
    delta = totals[0]-totals[1]
    write(out/"sums.csv", reductions)
    write(out/"reductions.csv", [dict(call=i+1, load=peak(row[:4]), mobility=peak(row[4:]))
                                for i, row in enumerate(delta)])
    write(out/"mpi.csv", differences(one, two))
    write(out/"discrete.csv", discrete)
    write(out/"storage.csv", energy)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
