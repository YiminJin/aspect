"""Prescribed inputs and the two accepted Stage 17A starting records."""
import csv
from math import pi
from pathlib import Path
import sys

import numpy as np
from scipy.integrate import quad

baseline = Path(__file__).resolve().parent.parent / "curved-section-measures"
sys.path.insert(0, str(baseline))
from sections import distance, height, modulus, width, write
from sliding import compression, damping, evolution, laws, reference_speed


radius = .1
duration = 50.e-6
direct = laws["weak"]
samples = 16
weights = {"rotation": -1, "area": 1}


def start(measure, source="cycle"):
    with (baseline / "data" / (source + ".csv")).open() as stream:
        matches = [r for r in csv.DictReader(stream) if r["law"] == "weak"
                   and r["measure"] == measure and float(r["t_s"]) == .00059375]
    row, = matches
    return {k: float(v) for k, v in row.items() if k not in ("measure", "law")}


def mean_offset():
    def moment(n):
        value, error = quad(lambda x: x**n*(1-x*x)**2/(1+width*x/radius)**3, -1., 1.,
                            epsabs=2.e-14, epsrel=2.e-14)
        assert error < 5.e-14
        return value
    return moment(1)/moment(0)


mean_x = mean_offset()


def profile(path, x, s):
    """H and its material time derivative at the same physical points."""
    base = height*np.maximum(0., 1-x*x)**2
    if path == "fixed":
        return base, np.zeros_like(x)
    factor = {"asymmetric": 1+x, "uniform": 1+mean_x}[path]
    return (base*(1+.05*s*s*(3-2*s)*factor),
            base*factor*.3*s*(1-s)/duration)


def observation(s, slip, travel, age, speed, stress, resistance, bulk, spring,
                friction, exchange, compliance, centroid):
    """All energies and hold work are per unit reference length and thickness."""
    return dict(t_s=s*duration, U_m=slip, travel_m=travel, age_s=age, V_m_s=speed,
                T_Pa=stress, f_Pa=resistance, torque_N=2*pi*radius**2*stress,
                bulk_J_m2=bulk, spring_J_m2=spring, friction_J_m2=friction,
                exchange_J_m2=exchange, C_m_Pa=compliance, centroid_m=centroid)


def errors(first, second):
    """Maxima at corresponding times, measured in the units of the column."""
    for a, b in zip(first, second, strict=True):
        assert a["t_s"] == b["t_s"]
    return {k: max(abs(a[k]-b[k]) for a, b in zip(first, second))
            for k in first[0] if k != "t_s"}


def balance(rows):
    initial = rows[0]["bulk_J_m2"] + rows[0]["spring_J_m2"]
    return [r["bulk_J_m2"]+r["spring_J_m2"]-initial+r["friction_J_m2"]+r["exchange_J_m2"]
            for r in rows]
