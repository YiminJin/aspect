"""Independent verification of the two actual recorded parcel legs."""
from pathlib import Path
import csv
import re
import sys
import tempfile

import numpy as np

from check import write
from records import Pilot, peak, check
from transport import publication, sums, differences, verify_leg
from mobile import project, depart
from overlap import translate, range_check, check_bounds, modal
from incoming import mobile, reconstruct
from energy import overlap_flux, rigid_integrals
from inventory import stress
import inventory
from partition import rows


def parcels(p, leg, data):
    grid = lambda key: p.grid(data[key])
    old, new = grid("phi0"), grid("phi1")
    check(data["time"], .005*leg)
    check(data["duration"], .005)
    check(translate(old, .96, limit=True), new)
    free = translate(old, .96)
    mean = peak(modal(new)[:, 0, :, 0]-modal(free)[:, 0, :, 0])
    check(mean, 0.)
    a = grid("Ayy")-grid("Axx")
    z = mobile(old, a)
    resolved = project(z)
    donor = depart(z-resolved, .96)
    transport = translate(resolved, .96)
    raw, final = reconstruct(new, transport+donor, old, a)
    for name, value in (("projection", resolved), ("local", z-resolved), ("donor", donor),
                        ("change", transport-resolved), ("arrived", final)):
        check(grid(name+"yy")-grid(name+"xx"), value)
        check(grid(name+"yy")+grid(name+"xx"), 0.)
        check(grid(name+"xy"), 0.)
    for sign in (-1, 1):
        signed_part = depart((grid("absolute0")+sign*grid("signed0"))/2, .96)
        check((grid("absolute1")+sign*grid("signed1"))/2, np.maximum(signed_part, 0.))
    stress_error = 0.
    for name, inlet in zip(("xx", "yy", "xy"), (-2500.125, 2500.125, 0.)):
        expected = project(grid("stress"+name))
        check(grid("dg"+name), expected)
        transported = translate(expected, .96, inlet)
        check(transported, grid("transport"+name))
        stress_error = max(stress_error, peak(transported-grid("transport"+name)))
    return p.flat(raw), mean, stress_error


def audit(root, out):
    energies, checks, ranks = [], [], []
    dg_flux = inventory.stress_flux
    for label in ("dg64", "ov64"):
        pilots = []
        for n in (1, 2):
            case = root/f"{label}-{n}"
            if label == "dg64":
                for f in (root/f"prod/sharp/moving-r{n}/output").glob("*.csv"):
                    assert f.read_bytes() == (case/"output"/f.name).read_bytes(), f
            with tempfile.TemporaryDirectory(dir=root) as directory:
                (Path(directory)/f"legs{n}").symlink_to(case)
                p = Pilot(Path(directory), n)
                p.case, p.folder = case, case/"output"
            pilots.append(p)
            publication(p)
            contributions, _ = sums(p)
            assert all(any(r["rank"] == i and abs(r["local"]) > 0 for r in contributions) for i in range(n))
            raw = []
            for leg, data in enumerate((p.first, p.second), 1):
                if label == "ov64":
                    before, mean, err = parcels(p, leg, data)
                else:
                    errors, r = verify_leg(p, leg)
                    before, mean = r["raw"], ""
                    err = max(errors["transport_"+i] for i in ("xx", "yy", "xy"))
                raw.append(before)
                bounds = range_check(p.grid(data["phi1"]))
                check_bounds(bounds)
                mass = p.area @ (data["phi1"]-data["phi0"])
                check(mass, 0.)
                checks.append(dict(method=label, ranks=n, leg=leg, phase_mass_defect=mass,
                                   bound_mean_change=mean, stress_defect_Pa=err, **bounds))
            # Reuse the original full tensor, SIPG, native work and gradient
            # ledger with the flux belonging to the transport being checked.
            inventory.stress_flux = (dg_flux if label == "dg64" else
                                     lambda p, data: overlap_flux(p, stress(data, "dg")))
            energies.append(dict(method=label, **inventory.ledger(p, raw)))
        ranks += [dict(method=label, **r) for r in differences(*pilots) if r["leg"]==2]
    inventory.stress_flux = dg_flux
    write(out/"storage.csv", energies)
    write(out/"transport.csv", checks)
    write(out/"ranks.csv", ranks)
    print("rigid surface, bulk, cohesive", rigid_integrals(20))
    for n in (1, 2):
        independent, common = [root/f"{name}-{n}" for name in ("ov64", "common")]
        np.testing.assert_array_equal(rows(independent, "solved"), rows(common, "solved"))
        np.testing.assert_array_equal(rows(common, "action")[:, 5], rows(root/"ov64-1", "solved")[:, 5])
        np.testing.assert_array_equal(rows(common, "recovered")[:, 3], rows(root/"common-1", "recovered")[:, 3])


def summary(root, out):
    results = []
    for f in sorted(root.glob("*.exit")):
        case = root/f.stem
        if not (case/"cost").exists():
            print("Unfinished", case)
            continue
        prefix = case/"checks"/case.name
        log = (case/"log").read_text()
        mpi = case/"checks/rank-comparison.csv"
        failed = []
        if mpi.exists():
            with mpi.open() as stream:
                failed = [r["column"]+"="+r["violations"] for r in csv.DictReader(stream) if int(r["violations"])]
        row = dict(case=case.name, code=int(f.read_text()), mpi=" ".join(failed),
                   wall_s=(case/"cost").read_text().split()[0],
                   max_rank_KiB=max(int(p.read_text().split()[0]) for p in (case/"output").glob("memory-0001*")),
                   krylov=sum(map(int, re.findall(r"FGMRES iterations (\d+)",log))),
                   true_residual=max(map(float,re.findall(r"true relative residual ([\de+.-]+)",log))))
        for suffix in ("run", "metrics"):
            with Path(str(prefix)+"-"+suffix+".csv").open() as stream:
                records = list(csv.DictReader(stream))
            if suffix == "run":
                for key in ("corrections","retries","max_tangent_error","bulk_work_J_m","nodal_work_J_m",
                            "refined_line_work_J_m","reference_slip_Pa_m","max_incoming_phase_error"):
                    row[key] = records[0][key]
            else:
                for r in records:
                    if any(k in r["quantity"] for k in ("maximum Pa","support RMS","knot")):
                        row[r["quantity"]] = r["value"]
                row["physical_failures"] = " | ".join(r["quantity"] for r in records if not int(r["passed"]))
                assert bool(row["code"]) == bool(row["physical_failures"] or failed)
        with (case/"output/balance-0001.csv").open() as stream:
            ledger = next(csv.DictReader(stream))
        for key in ("bulk", "cohesive", "fracture", "transport_energy", "projection_energy", "outgoing_transport_energy"):
            row[key] = ledger[key]
        results.append(row)
    write(out/"cases.csv", results)


if __name__ == "__main__":
    root, out = map(Path, sys.argv[1:])
    audit(root, out)
    summary(root, out)
