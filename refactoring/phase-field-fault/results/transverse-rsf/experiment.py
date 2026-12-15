"""Run both loading histories, recording physical observables and closure checks."""
import csv
from pathlib import Path

import numpy as np

from profiles import G, columns, lookup, peak, profile_integral
from sliding import audit, integrate, speed, year


def write(file, rows):
    with Path(file).open("w", newline="") as output:
        writer = csv.DictWriter(output, rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f"{v:.11g}" if isinstance(v, float) else v for k, v in row.items()})


def observe(column, solution, label, history):
    errors, wall, wall_work, stored = audit(column, solution)
    z = column.position
    center = np.argmin(abs(z))
    flank = np.argmin(abs(z-400))
    time = solution.seconds/year
    weight = column.weights.sum()
    nominal = speed/weight
    rate = solution.rate/nominal
    odd = (rate - rate[:, ::-1])/2
    contrast = np.max(abs(odd), axis=1, initial=0.)
    first_year = time <= 1
    growth = 0.
    if contrast[0] > 0:
        growth = np.polyfit(time[first_year], np.log(contrast[first_year]), 1)[0]
    else:
        assert max(contrast) < 1.e-11
    measures = dict(W=weight, K_min_MPa_m=column.stiffness.min()/1.e6,
                    K_max_MPa_m=column.stiffness.max()/1.e6,
                    gamma_integral=column.width@column.gamma if column.gamma is not None else "",
                    growth_per_yr=growth if contrast[0] else "",
                    center_m=z[center], flank_m=z[flank])
    for i in range(0, len(time), 25):
        slip = solution.slip[i]
        row = dict(year=time[i], odd_max=contrast[i], spread=np.ptp(rate[i]),
                   peak_z_m=z[rate[i].argmax()], peak_nm_s=solution.rate[i].max()*1.e9,
                   center_nm_s=solution.rate[i, center]*1.e9, flank_nm_s=solution.rate[i, flank]*1.e9,
                   center_age_s=solution.age[i, center], flank_age_s=solution.age[i, flank],
                   center_slip_m=slip[center], flank_slip_m=slip[flank],
                   slip_m=slip@column.weights, wall_m=wall[i], shear_MPa=solution.shear[i]/1.e6,
                   work_MJ_m2=solution.work[i]/1.e6, loss_MJ_m2=solution.dissipation[i]/1.e6,
                   stored_MJ_m2=stored[i]/1.e6, wall_work_MJ_m2=wall_work[i]/1.e6)
        if label["n"] == 64:
            history.append(label | row)
    return label | measures | row | errors | dict(evaluations=solution.evaluations)


def sweep():
    summary, history, temporal = [], [], []
    for n in (16, 32, 64):
        for offset in (0., .5):
            for column in columns(n, offset):
                for test, seed, years in [("odd", 1.e-6, 8), ("long", 0., 32)]:
                    times = np.linspace(0, years, 100*years+1)*year
                    label = dict(n=n, offset=offset, law=column.name, test=test)
                    solution = integrate(column, times, seed, .25, 1.e-11)
                    summary.append(observe(column, solution, label, history))
                    if n == 64:
                        for ceiling, tolerance in [(.5, 1.e-10), (.125, 1.e-12)]:
                            other = integrate(column, times, seed, ceiling, tolerance)
                            audit(column, other)
                            differences = dict(rate_U=np.max(abs(solution.rate-other.rate))/speed,
                                               age_rel=np.max(abs(other.age/solution.age-1)),
                                               slip_m=np.max(abs(solution.slip-other.slip)),
                                               shear_Pa=np.max(abs(solution.shear-other.shear)),
                                               work_J_m2=np.max(abs(solution.work-other.work)))
                            temporal.append(label | dict(other_ceiling=ceiling) | differences)
    fine = [row for row in temporal if row["other_ceiling"] == .125]
    for field, limit in [("rate_U", 1.e-5), ("age_rel", 1.e-5), ("slip_m", 1.e-8),
                         ("shear_Pa", 5.), ("work_J_m2", .01)]:
        assert max(row[field] for row in fine) < limit, field
    write("stacks.csv", summary)
    write("history.csv", history)
    write("temporal.csv", temporal)
    for key in ('stress_Pa', 'speed_rel', 'slip_error_m', 'wall_error_m', 'energy_Jm2', 'wall_trap_rel'):
        print(key, max(r[key] for r in summary))
    for key in differences:
        print(key, max(r[key] for r in fine))


if __name__ == "__main__":
    print("Full, truncated, table I (m)", profile_integral(peak),
          profile_integral(peak, .01), lookup(peak))
    print("Elastic stiffness (MPa/m)", G/profile_integral(peak)/1.e6)
    sweep()
