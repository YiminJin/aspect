"""Independent positive-slip, backward-Euler check of the Fei stack.

Solve for all log rates and one common shear with the age eliminated by
(A.11). This uses matrix and interface shear directly. No call to the
continuous-time rate inversion inside a timestep.
"""
import numpy as np

from experiment import write
from profiles import G, columns
from sliding import (Dc, a, b, direct, integrate, mu0, pressure, radiation,
                     reference_speed, speed, year)


def discrete(column, steps_per_year):
    dt = year/steps_per_year
    weight = column.width*(1-column.g)*column.gamma
    rate = np.full_like(weight, speed/weight.sum())
    age = Dc/rate
    age *= 1+np.sign(column.position)*1.e-6
    slip = np.zeros_like(age)
    shear = 32.e6
    records = []
    corrections = 0
    for step in range(1, 8*steps_per_year+1):
        for iteration in range(15):
            travel = dt*rate/Dc
            trial_age = (age+dt)/(1+travel)
            argument = rate/(2*reference_speed)*np.exp((mu0+b*np.log(trial_age*reference_speed/Dc))/a)
            interface = direct*np.arcsinh(argument)+radiation*rate
            matrix = interface + G*column.gamma*(slip+dt*rate)
            residual = column.g*matrix + (1-column.g)*interface - shear
            constraint = weight@rate - speed
            if max(abs(residual)) < 1.e-6 and abs(constraint) < speed*1.e-13:
                break
            # Eliminate local log-rate increments in the scalar speed row.
            derivative = (pressure*(a-b*travel/(1+travel))*argument/np.hypot(1., argument)
                          + radiation*rate + column.g*G*column.gamma*dt*rate)
            assert min(derivative) > 0
            response = weight*rate/derivative
            increment = (response@residual - constraint)/sum(response)
            rate = rate*np.exp((increment-residual)/derivative)
            shear += increment
            corrections += 1
        else:
            raise ArithmeticError("discrete stress iteration failed")
        age = trial_age
        slip += dt*rate
        if step % (steps_per_year//32) == 0:
            records.append((rate, age, slip.copy(), shear))
    return (*map(np.asarray, zip(*records)), corrections)


if __name__ == "__main__":
    results = []
    for offset in (0., .5):
        column = list(columns(16, offset))[-1]
        ref = integrate(column, np.linspace(0., 8., 257)*year, 1.e-6, .125, 1.e-12)
        previous = np.inf
        for count in (128, 256, 512, 1024):
            v, age, slip, shear, corrections = discrete(column, count)
            row = dict(offset=offset, steps_per_yr=count, corrections=corrections,
                       max_rate_U=np.max(abs(v-ref.rate[1:]))/speed,
                       max_log_age=np.max(abs(np.log(age/ref.age[1:]))),
                       max_slip_m=np.max(abs(slip-ref.slip[1:])),
                       max_shear_Pa=np.max(abs(shear-ref.shear[1:])),
                       end_rate_U=np.max(abs(v[-1]-ref.rate[-1]))/speed)
            print(offset, count, row["max_rate_U"], row["max_shear_Pa"], row["end_rate_U"])
            assert row["max_rate_U"] < previous
            previous = row["max_rate_U"]
            results.append(row)
    write("appendix.csv", results)
