"""Check measured uniform fault stages against a scalar midpoint recursion in SI units."""
import argparse
import json
from pathlib import Path
import re
from statistics import median

import numpy as np

G, H, Z, LAMBDA = 100., 1.5, 20., .2
EPS = np.finfo(float).eps
STRESS, RATE, WORK = 8192*EPS*2, 8192*EPS*.1, 8192*EPS*.01


def equal(actual, expected, atol, label):
    np.testing.assert_allclose(actual, expected, atol=atol, rtol=0, equal_nan=False, err_msg=label)


def table(path):
    return np.atleast_1d(np.genfromtxt(path, delimiter=",", names=True, encoding="utf-8", dtype=None))


def shards(out, name, step):
    return np.sort(np.concatenate([table(f) for f in sorted(out.glob(f"{name}-{step:04}-r[0-9]*.csv"))]),
                   order={"trial": ["cell", "q"], "fields": ["cell", "component", "local"],
                          "points": ["cell", "q"]}[name])


def fields(out, step):
    data = shards(out, "fields", step)
    return [data["value"][data["component"] == c] for c in range(8)]


def measure(out, mature, imposed, switch=.05):
    clocks = np.loadtxt(out/"statistics", ndmin=2)
    stress, normal_difference, normal_slope, a, slip = 2., 0., 1., 0., 0.
    parent_v = np.loadtxt(out/"fault-labels-00000.txt")[0, 4] if mature else 0.
    initial = fields(out, 0)
    equal(initial[0], 0., 1e-11, "initial horizontal rock velocity")
    equal(initial[1], 0., 1e-11, "initial vertical rock velocity")
    equal(initial[6], 2., STRESS, "initial physical shear stress")
    results = []
    for i, t, dt in clocks[1:, :3]:
        step, h = int(i), .5*dt
        b = 1/(1+h/LAMBDA)
        data = shards(out, "trial", step)
        def check(col, value, atol=STRESS):
            equal(data[col], value, atol, f"{out.parent.name} step {step} {col}")
        def mean(col):
            return np.average(data[col], weights=data["area"])
        equal(sum(data["area"]), 1., 1e-13, "area of unit square")
        check("phi", .2, 4e-15)
        imposed_v = .04 if t-h <= .05 else .02
        bulk_rate = .24 if not imposed and t-h > switch else 0.
        check("bulk_shear", bulk_rate, RATE)
        # With zero incoming rock velocity the SSPRK3 parent is stationary.
        # Mature uses the old bulk spin minus slip spin, evaluated with the
        # prescribed target or the last accepted free rate. The affine load
        # on the last interval has zero diagonal strain.
        angle = dt*(imposed_v if imposed else parent_v) if mature else 0.
        c, s = np.cos(angle), np.sin(angle)
        rotated = c*stress+s*normal_difference
        normal_difference = c*normal_difference-s*stress
        check("parent_xy", rotated)
        check("a0", a, STRESS/G)
        predictor = b*(rotated+G*h*bulk_rate)
        mobility = G*b*h
        q0 = G*a/H
        v = imposed_v if imposed else (predictor-b*q0)/(Z+mobility*(1+(0 if mature else 1/H)))
        q = 0. if mature else b*(q0+h*G*v/H)
        stage = predictor-mobility*v
        f = stage-q if imposed else Z*v
        stress = 2*stage-rotated
        normal_difference *= 2*b-1
        check("rate", v, RATE)
        check("stage_xy", stage)
        check("end_xy", stress)
        avg_pressure = mean("pressure")
        equal(data["pressure"]-avg_pressure, b*normal_slope*(data["y"]-.5), STRESS, "pressure with zero mean")
        normal_slope *= 2*b-1
        accepted = fields(out, step)
        equal(accepted[7], initial[7], 0., "every accepted phase coefficient")
        equal(accepted[6], stress, STRESS, "published DG shear")
        equal((accepted[4]-accepted[5])/2, normal_difference, STRESS, "rotated normal stress")
        equal((accepted[4]+accepted[5])/2, normal_slope*initial[4], STRESS, "normal stress gradient")
        slip += dt*v
        energy_old = G*a*a/(2*H)
        a = (2*q-q0)*H/G
        energy = G*a*a/(2*H)
        if mature:
            rows = table(out/f"trial-{step:04}-rows.csv")
            equal(rows["V"], v, RATE, "vertex speed")
            # Q1 integrals on the unit trace: end hats have half support.
            expected = f*np.array([.125, .25, .25, .25, .125]) if imposed else 0.
            equal(rows["residual"], expected, STRESS, "original section forces (Pa m)")
            f_measured = sum(rows["residual"]) + (0. if imposed else Z*mean("rate"))
            labels = np.loadtxt(out/f"fault-labels-{step:05}.txt")
            equal(labels[:, 3], slip, WORK, "published material slip")
            published_slip = np.mean(labels[:, 3])
            inventory = 0.
        else:
            check("f", f)
            check("a1", a, STRESS/G)
            f_measured = mean("f")
            section = table(out/f"sections-{step:04}.csv")
            equal(section["formed"], 1, 0, "established plane")
            equal(section["beta"], 0., 0., "horizontal planes")
            equal(section["slip"], slip, WORK, "published section slip")
            equal(section["V"], v, RATE, "solved section rate")
            equal(section["force"], f, STRESS, "published signed reaction")
            equal(table(out/f"friction-pressure-{step:04}.csv")["compression"], 2., STRESS, "fault compression")
            ledger = table(out/f"balance-{step:04}.csv")[0]
            native = shards(out, "points", step)
            for component in ("Axx", "Ayy", "Azz"):
                equal(native[component], 0., STRESS/G, "horizontal crack shear space")
            equal(2*native["Axy"], a, STRESS/G, "published cohesive engineering strain")
            inventory = np.sum(native["weight"]*G*(2*native["Axy"])**2/(2*H))
            published_slip = sum(section["ds"]*section["slip"])
            equal(inventory, energy, WORK, "native inventory")
            am = q*H/G
            diss = dt*G/H*am**2/LAMBDA
            equal(ledger["cohesive"], energy, WORK, "published storage per metre")
            equal(ledger["Dc"], diss, WORK, "cohesive relaxation per metre")
            equal(dt*q*v, energy-energy_old+diss, WORK, "cohesive midpoint work")
            equal(ledger["Df"], dt*f*v, WORK, "reaction work per metre")
            equal(ledger["phase_work"], 0., 0., "work at prescribed phase")
            if imposed and step==2:
                check("cleared_excess", 8/255)
                if np.any(abs(data["cleared_excess"]-q) <= STRESS):
                    raise ValueError("Resetting incoming inventory escaped the midpoint traction check")
        equal(mean("stage_xy")-f_measured, q, STRESS, "physical midpoint excess")
        results.append(dict(t=t, midpoint=t-h, V=mean("rate"), f=f_measured, q=mean("stage_xy")-f_measured,
                            endpoint=mean("end_xy"), q_end=G*mean("a1")/H, E=inventory, slip=published_slip,
                            reaction_work=dt*f_measured*mean("rate"), pressure_offset=avg_pressure))
        parent_v = v
    return results


def compare(out, other, start=0):
    for file in sorted(out.glob("fields-*-r0.csv")):
        step = int(file.name.split("-")[1])
        if step < start:
            continue
        a, b = fields(out, step), fields(other, step)
        for c in range(8):
            equal(a[c], b[c], 1e-11 if c < 2 else STRESS, f"accepted component {c}, step {step}")
        if (out/f"points-{step:04}-r0.csv").exists():
            a, b = (shards(folder, "points", step) for folder in (out, other))
            for key in ("cell", "q"):
                np.testing.assert_array_equal(a[key], b[key], err_msg=f"native identity at step {step}")
            for col in a.dtype.names:
                if col not in ("cell", "q"):
                    equal(a[col], b[col], STRESS if col.startswith("tau") else RATE, f"native {col}")
            a, b = (table(folder/f"sections-{step:04}.csv") for folder in (out, other))
            for col in a.dtype.names:
                equal(a[col], b[col], STRESS if col == "force" else RATE, f"accepted section {col}")


def timings(work):
    for variant in ("fixed", "natural", "trace"):
        times = {}

        def record(key, value):
            times.setdefault(key, []).append(float(value))

        for pair in range(1, 5):  # Pair zero warms all three routes.
            case = work/f"time-{pair}-{variant}"
            clocks = np.loadtxt(case/"output/statistics")
            equal(clocks[1:, 2], np.full(12, .025), 1e-14, "timed trajectory")
            log = (case/"log").read_text()
            attempts = re.findall(r"\*\*\* Timestep (\d+)", log)
            if len(attempts) != 13 or "failed to converge" in log:
                raise ValueError(f"Unexpected timing attempts in {case}")
            wall = json.loads((case/"runtime.json").read_text())
            elapsed = re.findall(r"Total wallclock time elapsed since start\s+\|\s*([\d.e+-]+)s", log)
            record("launch wall s / simulated s", wall/clocks[-1, 1])
            record("positive interval wall s / simulated s", (float(elapsed[-1])-float(elapsed[0]))/clocks[-1, 1])

            def timer(label):
                matches = re.findall(r"\| "+label+r"\s+\|\s*\d+\s+\|\s*([.\de+-]+)s", log)
                return float(matches[-1])

            record("DG transport timer (s)", timer("Transport DG stress"))
            advection = re.findall(r"DG physical stress transport: .*?wall time ([.\de+-]+) s", log)
            record("DG advection including spatial operator (s)", sum(map(float, advection)))
            if variant == "trace":
                record("Newton corrections", sum(clocks[1:, 7]))
                record("outer FGMRES iterations", sum(clocks[1:, 13]))
                record("inner velocity iterations", sum(clocks[1:, 14]))
                record("inner Schur iterations", sum(clocks[1:, 15]))
                record("coupled Newton incl initialization (s)", timer("Coupled mature fault Newton"))
                record("preconditioner incl initialization (s)", timer("Build Stokes preconditioner"))
            else:
                record("Newton corrections", sum(map(int,re.findall(r"Growing Newton work: directions=(\d+)", log))))
                factorizations = re.findall(r"UMFPACK factorizations (\d+), prescribed solves (\d+),.*?setup ([.\de+-]+) s, solve ([.\de+-]+) s", log)
                for name, values in zip(("factorizations", "solves", "linear setup (s)", "linear solve (s)"), zip(*factorizations)):
                    record(name,sum(map(float,values)))
                record("coupled timestep (s)", timer("Coupled midpoint fault"))
        for key, values in times.items():
            print(f"{variant} {key}: {median(values):.6g} [{min(values):.6g}, {max(values):.6g}]")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("plot", type=Path)
    parser.add_argument("--timing", type=Path)
    args = parser.parse_args()
    if args.timing:
        timings(args.timing)
    def out(name):
        return args.work/name/"output"

    series = {}
    for mode in ("imposed", "free"):
        for route in ("growing", "mature"):
            name = f"{mode}-{route}"
            for rank in (1, 2):
                series[name] = measure(out(f"{name}-{rank}"), route == "mature", mode == "imposed")
                if route == "growing":
                    driven = table(out(f"{name}-{rank}")/"trial-0001-phase.csv")[0]
                    if not (driven["rows"] == 144 and driven["min_gradient"] < -100 and
                            driven["projected"] == 0 and driven["formed"] == 4 and driven["eligible"] == 0):
                        raise ValueError(f"Fixed phase trial: {driven}")
            compare(out(name+"-1"),out(name+"-2"))
            for row in series[name]:
                print(name, " ".join(f"{key}={value:.12g}" for key, value in row.items()))
    compare(out("free-growing-1"),out("natural"))
    compare(out("resolved-fixed"),out("resolved-natural"))
    compare(out("imposed-growing-2"),out("resume"),start=2)
    for variant in ("fixed", "natural"):
        samples = [table(f)[0] for f in sorted(out("resolved-"+variant).glob("trial-*-work.csv"))]
        for col in ("neighborhood_s", "recovery_s"):
            print("private replay", variant, col, sum(r[col] for r in samples))
    for route in ("growing", "mature"):
        refined = [measure(out(f"refine-{route}-{j}"),route == "mature",False, switch=1.) for j in (1, 2)]
        # Continuous zero-wall control over the same final 25 ms window.
        # For the mature law the slip spin rotates the two normal stresses
        # as well as the shear. Integrate slip alongside those stresses.
        if route == "mature":
            from scipy.integrate import solve_ivp
            def rhs(_time, state):
                shear, normal, _slip = state
                speed = shear/Z
                return (normal*speed-shear/LAMBDA-G*speed, -shear*speed-normal/LAMBDA, speed)
            reference = solve_ivp(rhs, (0., .075), (2., 0., 0.), method="DOP853",
                                  t_eval=[.05, .075], rtol=1e-13, atol=1e-15)
            assert reference.success
            mean_speed = np.diff(reference.y[2])[0]/.025
        else:
            decay = 1/LAMBDA+G*(1+1/H)/Z
            mean_speed = (2/Z)*(np.exp(-.05*decay)-np.exp(-.075*decay))/(decay*.025)
        for key, exact in (("V", mean_speed), ("f", Z*mean_speed)):
            coarse = refined[0][-1][key]
            fine = .5*(refined[1][-2][key]+refined[1][-1][key])
            print(f"final interval {route} {key}: {coarse=:.12g} {fine=:.12g} {exact=:.12g} "
                  f"errors {coarse-exact:.6g}, {fine-exact:.6g}")
        case = out("adaptive-"+route)
        attempts = re.findall(r"\*\*\* Timestep (\d+)", (case.parent/"log").read_text())
        equal(list(map(int, attempts)), list(range(6)), 0, "adaptive attempt sequence")
        clocks = np.loadtxt(case/"statistics")[:,1:3]
        equal(clocks[:,1],[0,.00625,.0125,.025,.025,.00625],1e-14,"adaptive clock")
        equal(clocks[-1,0],.075,1e-14,"adaptive endpoint")
    from matplotlib import pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(7.6, 5.1), sharex=True, layout="constrained")
    for column, mode in enumerate(("imposed", "free")):
        axes[0, column].set_title("Prescribed slip" if mode == "imposed" else "Free slip")
        for row, (key, ylabel) in enumerate((("q", "Excess shear traction (Pa)"), ("V", "Slip speed (m/s)"))):
            ax = axes[row, column]
            for route, label, style in (("growing", "Fixed cohesive", "o-"),("mature", "Storage-free", "x--")):
                values = series[f"{mode}-{route}"]
                ax.plot([r["midpoint"] for r in values],[r[key] for r in values],style,label=label)
            if column == 0:
                ax.set_ylabel(ylabel)
            if row == 1:
                ax.set_xlabel("Midpoint time (s)")
    axes[0, 0].legend(frameon=False)
    fig.savefig(args.plot,dpi=170)


if __name__=="__main__":
    main()
