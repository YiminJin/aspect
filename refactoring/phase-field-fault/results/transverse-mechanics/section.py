"""Exact primitive equations on two 1 m layers. SI units, per unit fault area."""
import csv
from fractions import Fraction as F
from pathlib import Path
import sys

G = eta = F(10)
beta = F(1)
dt = F(1, 2)
h = dt/2
B = 1/(1+h*G/eta)
kappa = G*B*h
wall_speed = initial_t = F(3, 10)
compatible = (F(5, 1000), F(15, 1000))
perturbed = (F(6, 1000), F(14, 1000))
shape = (F(1, 4), F(3, 4))
scales = (1, 4, 16, 64)
loads = ("wall", "jump", "held")
unknowns = "g1 g2 q1 q2 t1 t2 V".split()


def eliminate(rows):
    """Reduced rows, coefficient rank, augmented rank. Keep inconsistent rows."""
    matrix = [list(map(F, row)) for row in rows]
    rank = 0
    for j in range(len(unknowns)):
        pivot = next((i for i in range(rank, len(matrix)) if matrix[i][j]), None)
        if pivot is None:
            continue
        matrix[rank], matrix[pivot] = matrix[pivot], matrix[rank]
        pivot_value = matrix[rank][j]
        row = [x/pivot_value for x in matrix[rank]]
        matrix[rank] = row
        for i, other in enumerate(matrix):
            if i != rank:
                matrix[i] = [x-other[j]*y for x, y in zip(other, row)]
        rank += 1
    return matrix, rank, rank + int(any(row[-1] for row in matrix[rank:]))


def section(model, load, epsilon, parent=compatible, held_rate=wall_speed/2):
    """Use reciprocal compliance so exact zero stiffness needs no large constant."""
    assert model in ("L", "R") and load in loads
    assert model == "L" or parent == compatible
    epsilon = F(epsilon)
    assert epsilon >= 0
    inverse_H = (epsilon, epsilon/3)
    inverse_I = epsilon/4
    U = sum(parent)
    # Total gradients, slip gradients, midpoint stresses, line speed, RHS.
    k = kappa
    equations = [
        [-k, 0, k, 0, 1, 0, 0, B*initial_t],
        [0, -k, 0, k, 0, 1, 0, B*initial_t],
        [0, 0, 1, 1, 0, 0, -1, 0],
    ]
    if load == "held":
        equations += [[1, 0, 0, 0, 0, 0, 0, held_rate],
                      [0, 1, 0, 0, 0, 0, 0, held_rate]]
    else:
        jump = F(1, 25) if load == "jump" else F(0)
        equations += [[1, 1, 0, 0, 0, 0, 0, wall_speed],
                      [0, 0, 0, 0, -1, 1, 0, jump]]
    if model == "L":
        for i in range(2):
            row = [0]*8
            row[2+i] = -k*inverse_H[i]
            row[4+i] = 1
            row[6] = -beta
            row[7] = G*B*parent[i]*inverse_H[i]
            equations.append(row)
    else:
        equations += [[0, 0, 1, 0, 0, 0, -shape[0], 0],
                      [0, 0, 0, 0, *shape, -beta-k*inverse_I, G*B*U*inverse_I]]

    reduced, rank, augmented = eliminate(equations)
    result = dict(model=model, load=load, epsilon=epsilon, rank=rank, augmented=augmented)
    if rank < 7:
        assert not epsilon and model == "L" and rank == 6
        null = (1, -1, 1, -1, 0, 0, 0)
        assert all(sum(x*y for x, y in zip(row, null)) == 0 for row in equations)
        if load == "jump":
            assert augmented == 7
            return dict(result, status="incompatible")
        # Choose only a representative of the family for the work check.
        assert load == "wall" and augmented == 6
        reduced, _, _ = eliminate(equations + [[0, 0, 1, 0, 0, 0, -shape[0], 0]])
    solution = [row[-1] for row in reduced[:7]]
    assert all(sum(x*y for x, y in zip(row, solution)) == row[-1] for row in equations)
    result.update(zip(unknowns, solution))
    g1, g2, q1, q2, t1, t2, V = solution
    t, q = (t1, t2), (q1, q2)
    average = sum(c*s for c, s in zip(shape, t))
    assert average == beta*V + G*B*inverse_I*(U+h*V)
    result.update(status="unique" if rank == 7 else "representative",
                  t_bar=average, f=beta*V, internal_force=t1-t2)

    end_t = [2*s-initial_t for s in t]
    bulk = sum((s*s-initial_t**2)/(2*G) for s in end_t)
    viscous = dt*sum(s*s/eta for s in t)
    relaxation = cohesive = F(0)
    if epsilon:
        mid = [B*(old+h*rate) for old, rate in zip(parent, q)]
        end = [2*a-old for a, old in zip(mid, parent)]
        reaction = [s-beta*V-G*a*r for s, a, r in zip(t, mid, inverse_H)]
        for i in range(2):
            if model == "L":
                assert reaction[i] == 0
                assert q[i]-shape[i]*V == ((t[i]-average)/(k*inverse_H[i])
                                            - (parent[i]-shape[i]*U)/h)
            else:
                assert q[i] == shape[i]*V and mid[i] == shape[i]*sum(mid)
        assert sum(rate*r for rate, r in zip(q, reaction)) == 0
        for stage, a in (("n", parent), ("m", mid), ("end", end)):
            energy = sum(G*x*x*r/2 for x, r in zip(a, inverse_H))
            excess = energy - G*sum(a)**2*inverse_I/2
            assert excess == sum(G*(x-c*sum(a))**2*r/2 for x, c, r in zip(a, shape, inverse_H))
            result.update({f"a1_{stage}": a[0], f"a2_{stage}": a[1],
                           f"Ec_{stage}": energy, f"excess_{stage}": excess})
        cohesive = result["Ec_end"]-result["Ec_n"]
        relaxation = dt*sum(G*G*x*x*r/eta for x, r in zip(mid, inverse_H))
    else:
        # No auxiliary recoverable degree of freedom at zero stiffness.
        reaction = [s-beta*V for s in t]
        assert sum(rate*r for rate, r in zip(q, reaction)) == 0

    friction = dt*beta*V**2
    top_speed = 2*held_rate if load == "held" else wall_speed
    work = dt*(t2*top_speed + (t1-t2)*g1)
    assert work == dt*(t1*g1+t2*g2)
    assert work == bulk+cohesive+viscous+relaxation+friction
    return dict(result, reaction1=reaction[0], reaction2=reaction[1],
                t1_end=end_t[0], t2_end=end_t[1], work=work,
                internal_work=dt*(t1-t2)*g1, bulk=bulk, cohesive=cohesive,
                viscous=viscous, relaxation=relaxation, friction=friction)


def cases():
    for load in loads:
        for m in scales:
            L, R = (section(law, load, F(1, m)) for law in ("L", "R"))
            if load == "wall":
                assert all(L[k] == R[k] for k in L if k != "model")
                if m == 1:
                    assert [L[k] for k in ("work", "bulk", "cohesive", "viscous", "relaxation", "friction")] == [
                        F(x, 100000) for x in (5100, 544, 1008, 1156, 392, 2000)]
            elif load == "jump":
                assert all(L[k] == R[k] for k in ("V", "t1", "t2"))
                assert L["q1"]-R["q1"] == -F(15, 1000)*m
                assert L["work"]-R["work"] == F(3, 10000)*m
                assert L["excess_end"] == F(24, 100000)*m
                assert L["internal_work"] and R["internal_work"]
            elif m == 1:
                assert L["V"] == F(5, 26) and R["V"] == F(2, 11)
            for row in (L, R):
                yield f"{load}_{m}_{row['model']}", row

    local = section("L", "wall", F(1), perturbed)
    projected = section("R", "wall", F(1))
    assert local["excess_n"] == local["excess_end"] == F(1, 150000)
    assert local["excess_m"] == 0
    assert local["a1_end"]-projected["a1_end"] == -F(1, 1000)
    yield "perturbed_L", local
    yield "projected_R", projected

    for load in loads:
        for model in ("L", "R"):
            row = section(model, load, F(0))
            if load == "held":
                assert row["V"] == (F(27, 100) if model == "L" else F(24, 100))
            yield f"{load}_zero_{model}", row


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Verification needs Python assertions")
    data = dict(cases())
    with Path(sys.argv[1]).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, ["case", *data["wall_1_L"]], lineterminator="\n")
        writer.writeheader()
        for name, row in data.items():
            writer.writerow(dict(case=name, **row))
            print(f"{name:20} {row['rank']}/{row['augmented']} {row['status']:14}",
                  *(f"{float(row[k]):.9g}" for k in ("V", "g1", "q1", "q2", "work", "cohesive") if k in row))
