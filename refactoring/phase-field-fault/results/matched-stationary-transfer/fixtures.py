"""Generate test-only SI inputs from the matched 15D loading equations."""
from pathlib import Path
import sys
import numpy as np

stage = Path(__file__).resolve().parents[1] / "phase-equilibrium-handoff"
sys.path.insert(0, str(stage))
from phase import G, Kf, Profile, ell, frozen, initial, m, precision, target
from checks import warm_start


def donor(n, order, space):
    s = Profile(n, space, order)
    if n == 64 and order == 8:
        with np.load(stage / "data" / (space + ".npz")) as data:
            np.testing.assert_array_equal(data["r"], ell*s.x)
            np.testing.assert_array_equal(data["weights"], s.weights)
            np.testing.assert_array_equal(data["edges"], ell*s.nodes)
            assert data["U"] == target
            return s, dict(data)

    previous = lower = frozen(np.zeros(s.count, precision))
    shear = np.zeros(len(s.x), precision)
    absolute = shear.copy()
    travel = last = 0
    for k in range(1, 33):
        U = target*k/32
        guess = 2*lower-previous
        if k == 1:
            guess = initial(s, U, 1.4) if n <= 32 else warm_start(s, U)
        state, _ = s.advance(lower, U, guess)
        absolute += abs(state["A"]-shear)
        travel += abs(U-last)
        last, shear = U, state["A"]
        previous, lower = lower, state["D"]
    return s, dict(D=lower, lower=previous, t=state["stress"], A=shear,
                   T=state["t"], absolute=absolute, travel=travel)


def rebalance(s, source):
    # Isolate the changed equilibrium. No obstacle solve. A new rule has
    # no transferred point history, so use the minimal variation there.
    state = s.evaluate(source["D"], target)
    A = state["A"]
    absolute = abs(A)
    if A.shape == source["A"].shape:
        absolute = source["absolute"]+abs(A-source["A"])
    return dict(source, t=state["stress"], T=state["t"], A=A, absolute=absolute)


def emit(folder, name, s, data):
    # Print the actual binary value, including the original binary64 Gauss
    # rule. Do not round either DG trace to a diagnostic output precision.
    def write(*values):
        print(*(np.format_float_scientific(precision(v), precision=37, unique=False)
                for v in values), file=stream)

    D, lower = data["D"], data["lower"]
    with (folder / (name+".in")).open("w") as stream:
        print(s.cells, s.order, file=stream)
        write(ell*s.nodes[0], s.dz, G, m, ell, Kf, 90, target, data["T"], data["travel"], 1)
        for xi, dr in zip(s.strain.xi, s.weights[:s.order]):
            write(xi, dr)
        for i, ids in enumerate(s.ids.reshape(-1, 3)):
            write(*lower[ids], *D[ids])
            for q in range(i*s.order, (i+1)*s.order):
                write(data["t"][q], data["A"][q], data["absolute"][q])
    np.savez(folder / name, n=round(ell/s.dz), order=s.order, **data)
    rows = s.original_rows(D, data["t"])[1:-1]
    print(name, np.min(rows), np.sum(rows < -1.e-10))


def generate(folder):
    assert np.finfo(precision).eps < np.finfo(float).eps
    folder.mkdir()
    for n in (8, 64):
        s, matched = donor(n, 8, "Q2")
        s4, matched4 = donor(n, 4, "Q2")
        _, uniform = donor(n, 8, "uniform")
        emit(folder, f"matched{n}", s, matched)
        emit(folder, f"matched4_{n}", s4, matched4)
        emit(folder, f"converted{n}", s, rebalance(s, uniform))
        emit(folder, f"rule{n}", s4, rebalance(s4, matched))
        if n == 64:
            emit(folder, "uniform", s, uniform)
            emit(folder, "rounded", s, dict(matched, D=matched["D"].astype(float).astype(precision)))


if __name__ == "__main__":
    generate(Path(sys.argv[1]))
