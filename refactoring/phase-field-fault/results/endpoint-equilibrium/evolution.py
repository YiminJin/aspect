"""Independent evolving variables on the stationary line. SI, per fault area."""
from dataclasses import dataclass
from math import asinh, exp, expm1, log, sinh, sqrt
from typing import NamedTuple

from scipy.optimize import brentq

G, L, Dc, impedance = 1.e6, .5, .001, 250000.
gamma = 2-sqrt(2)
alpha, b = gamma/2, 1/(2*(2-gamma))


class State(NamedTuple):
    U: float
    age: float
    wall: float


class Stage(NamedTuple):
    state: State
    speed: float
    friction: float


def aging(age, speed, h):
    x = abs(speed)*h/Dc
    return exp(-x)*age + h*(-expm1(-x)/x if x else 1.)


def strength(law, v, age):
    if law == "linear":
        return impedance*v
    return 3*asinh(v/.0002*exp((.06+.01*log(.1*age))/.015))


def age_rate(law, stage):
    return 1-abs(stage.speed)*stage.state.age/Dc if law == "signed" else 0.


@dataclass(frozen=True)
class Section:
    law: str
    J: float
    spring_factor: float
    local_factor: float

    def storage(self, state):
        # The weak stress fluctuations contribute to bulk storage on a Q2 mesh.
        host = G*(state.wall-state.U)**2/(2*L)
        total = G*state.U**2/(2*self.J)
        return host+(1-self.spring_factor)*total, self.spring_factor*total

    def force(self, state):
        return G*((state.wall-state.U)/L-state.U/self.J)

    def endpoint(self, state):
        if state.age <= 0:
            raise ArithmeticError("nonpositive endpoint age")
        f = self.force(state)
        if self.law == "linear":
            speed = f/impedance
        else:
            speed = .0002*sinh(f/3)*exp(-4)*(.1*state.age)**(-2/3)
        return Stage(state, speed, f)

    def implicit(self, base, wall, dt, exact_age):
        if base.age <= 0:
            raise ArithmeticError("nonpositive incoming stage age")
        def age(v):
            if self.law == "linear":
                return base.age
            if exact_age:
                return aging(base.age, v, dt)
            return (base.age+dt)/(1+dt*abs(v)/Dc)

        # Solve the signed balance, bracketed by the zero-strength speed.
        load = G*((wall-base.U)/L-base.U/self.J)
        slope = dt*G*(1/L+1/self.J)
        if self.law == "linear":
            v, calls = load/(slope+impedance), 0
        else:
            def residual(v):
                return slope*v + strength(self.law, v, age(v)) - load
            v, info = brentq(residual, 0., load/slope, xtol=1.e-20, full_output=True)
            calls = info.function_calls
        state = State(base.U+dt*v, age(v), wall)
        return Stage(state, v, strength(self.law, v, state.age)), calls


@dataclass(frozen=True)
class Step:
    end: Stage
    stages: tuple
    weights: tuple
    positive: float
    negative: float
    work: float
    friction: float
    defect: float
    residual: float
    compatibility: float
    calls: int


def step(section, method, parent, wall, h):
    """No shared mutable history. All weights below refer to the whole step."""
    motion = wall-parent.wall
    if method == "M":
        mid, calls = section.implicit(parent, parent.wall+.5*motion, .5*h, True)
        age = aging(parent.age, mid.speed, h) if section.law == "signed" else parent.age
        end = section.endpoint(State(parent.U+h*mid.speed, age, wall))
        stages, weights = (mid,), (1.,)
        quadratic = 0.
    else:
        assert method == "TR"
        start = section.endpoint(parent)
        def shift(duration, terms):
            return State(parent.U+duration*sum(z.speed for z in terms),
                         parent.age+duration*sum(age_rate(section.law, z) for z in terms), parent.wall)
        first, calls = section.implicit(shift(alpha*h, [start]), parent.wall+gamma*motion,
                                        alpha*h, False)
        end, evaluations = section.implicit(shift(b*h, [start, first]), wall, alpha*h, False)
        calls += evaluations
        stages, weights = (start, first, end), (b, b, alpha)
        # Wall and U are both coordinates. Include wall terms before any cancellation.
        A = ((0., 0., 0.), (alpha, alpha, 0.), weights)
        quadratic = 0.
        for i, x in enumerate(stages):
            for j, y in enumerate(stages):
                coefficient = weights[i]*A[i][j]+weights[j]*A[j][i]-weights[i]*weights[j]
                quadratic += .5*G*coefficient*((motion-h*x.speed)*(motion-h*y.speed)/L
                                                + h*h*x.speed*y.speed/section.J)
    positive = negative = work = friction = 0.
    for st, weight in zip(stages, weights):
        amount = h*weight*st.speed
        positive += max(0., amount)
        negative += max(0., -amount)
        work += motion*weight*G*(st.state.wall-st.state.U)/L
        friction += st.friction*amount
    defect = work - (sum(section.storage(end.state))-sum(section.storage(parent))) - friction
    residual = abs(quadratic-defect)
    compatibility = max(abs(section.force(z.state)-strength(section.law,z.speed,z.state.age))
                        for z in (*stages, end))
    assert residual < 1.e-12 and compatibility < 1.e-9
    assert abs(end.state.U-parent.U-positive+negative) < 1.e-14 and friction >= 0
    return Step(end, stages, weights, positive, negative, work, friction, defect, residual,
                compatibility, calls)
