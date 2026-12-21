"""Cold restart, rejected trial, tangent and independent low/high checks."""
import sys

import numpy as np

from cases import ActivationPlane, native, aspect, read, write, root, base, wide, peak, recover
from matched_stages import as_trial, native_read, check_pair, gate, keys, results


def identical(a, b, destination=native):
    # Ignore only the six non-value padding bytes of each x87 number.
    left = np.fromfile(native/(a+".bin"), wide)
    right = np.fromfile(destination/(b+".bin"), wide)
    assert left.size and np.isfinite(left).all()
    assert np.array_equal(left, right), (a, b)
    return dict(left=a, right=b, count=len(left), maximum=peak(left-right))


def ledger(run):
    return np.loadtxt(native/run/"accepted.txt", dtype=wide, ndmin=2)


def controls():
    pairs = [("veto/start","veto/after"), ("veto/rejected","parent/pair1"),
             ("veto/pair1","parent-half/pair1"), ("veto/pair2","parent-half/pair2"),
             ("first/pair1","restart/start"), ("restart/start","parent-half/pair1"),
             ("restart/pair1","parent-half/pair2")]
    control = ledger("parent-half")
    for replay in (ledger("veto"), np.vstack((ledger("first"), ledger("restart")))):
        assert np.array_equal(control[:, 8:], replay[:, 8:])
    write(results/"retry.csv", [identical(*args) for args in pairs])
    matrix = np.loadtxt(native/"alias/tangent.txt")
    local = np.loadtxt(native/"alias/slope.txt", dtype=wide)
    for sign in (-1., 1.):
        _, delta, slope, adverse, fd = local[local[:, 0]==sign].T
        error = abs(fd/slope-1)
        assert np.all(np.diff(delta)<0) and error[-1] < 1.e-8
        assert min(abs(adverse/slope-1)) > 1.e-3
        assert max(error[1:]/error[:-1]) < .03
    assert matrix.shape == (6, 8) and np.max(matrix[:, 2::2]) < 1.e-8
    print("Veto, clean retry, restart and derivative checks passed.")


def confirmation():
    """Check cold replays and reimports after rebuilding the diagnostic overlay."""
    folder = root/"terms"
    records = []
    for run, count in (("alias", 1), ("parent-half", 2), ("import-iAll", 0), ("import-iDeep", 0)):
        assert (native/run/"accepted.txt").read_bytes() == (folder/run/"accepted.txt").read_bytes()
        for label in ["start", *[f"pair{i+1}" for i in range(count)]]:
            name = run+"/"+label
            record = identical(name, name, folder)
            record.update(ledger_equal=1)
            records.append(record)
    write(results/"confirmation.csv", records)


def restart(run):
    k = int(np.where(ledger(run)[:,2].astype(float) == float(
        (native/run/"formation.txt").read_text().split()[2]))[0][0])+1
    name = "birth"+run.removeprefix("active")
    times = ledger(run)[k:k+2, 2].astype(float)
    path = native/run/"permission.bin"
    aspect(name, "handoff", times, restart=path)
    pairs = [(name+"/start", f"{run}/pair{k}"),
             (name+"/pair1", f"{run}/pair{k+1}"), (name+"/pair2", f"{run}/pair{k+2}")]
    write(results/(name+"_retry.csv"), [identical(*args) for args in pairs])
    assert np.array_equal(ledger(name)[:, 8:], ledger(run)[k:k+2, 8:])


def formation(o, name):
    folder = native/name
    label = name.replace("free", "active")
    a, target, lo, hi, internal, lower, upper, nties, count = np.loadtxt(
        folder/"formation.txt", dtype=wide)
    times = ledger(name)[:,2].astype(float)
    point, = np.flatnonzero(times == float(lo))
    old = native_read(folder/f"pair{point}.bin", o).end.s
    assert old.time == float(a)
    pairs = [native_read(folder/f"{kind}.bin", o) for kind in ("low", "high")]
    python, = read(base/label/"event.csv")
    assert float(python["proposal"]) == float(target)
    assert float(python["origin"]) == old.time and nties == 2 and count == len(keys)
    assert 0 <= lower < 2.e-9 and upper < 0 and internal >= 0
    assert 0 < hi-lo < 2.e-6*(target-a)
    # Reassemble both restricted native pairs including the forbidden cells,
    # using the independent quadrature and original uncondensed equations.
    observations, direct_ties, solved_ties = [], [], []
    for side, pair in enumerate(pairs):
        trial = as_trial(pair)
        assert trial[1].time == float((lo,hi)[side])
        for k,(metrics, state, _, _, f) in enumerate(
                check_pair(o, old, trial, recover(o, old), restricted=True)):
            live = state.theta>0
            assert np.array_equal(live, old.theta>0)
            reassembled = f["phase"]
            margin, rows = gate(o, live, trial[k+2])
            other, rebuilt = gate(o, live, reassembled)
            assert (margin < 0) == (other < 0) == (side == k == 1)
            if k:
                solved_ties.append(rows)
                direct_ties.append(rebuilt)
            records = dict(run=name, side=side, stage=k, time=state.time, start=a, target=target,
                           solved=margin, direct=other, phase=metrics["phase"],
                           kkt=metrics["ratio"], speed=peak(state.V),
                           origin_delta=lo-wide(float(python["entry"])))
            observations.append(records)
    ties = np.intersect1d(*solved_ties)
    assert np.array_equal(ties, np.intersect1d(*direct_ties))
    assert np.array_equal(ties, pairs[0].ties)
    union = np.asarray(o.meet[ties//9].sum(axis=0)).ravel() > 0
    assert np.array_equal(np.flatnonzero(union & (old.theta==0)), pairs[0].pending)
    live = old.theta>0
    spread = peak(((pairs[0].end.rows-recover(o, pairs[0].end.s)["phase"])/o.mass)[ties])
    assert spread < lower
    published = native_read(folder/f"pair{point+1}.bin", o)
    assert np.array_equal(published.pending, pairs[0].pending)
    first = native_read(folder/f"pair{point+2}.bin", o)
    for stage in (first.mid, first.end):
        s = stage.s
        assert np.array_equal(np.flatnonzero((s.theta>0) & ~live), pairs[0].pending)
        assert np.all(s.birth[pairs[0].pending] == float(lo))
    assert abs(observations[0]["origin_delta"]) < 1.e-12
    if name == label:
        assert not observations[0]["origin_delta"]
    for record in observations:
        record.update(width=(hi-lo)/(target-a), spread=spread,
                      ties=" ".join(map(str,ties)), count=len(pairs[0].pending))
    write(results/(name+"_formation.csv"), observations)
    print(name, "formation", lo, "solver difference", observations[0]["origin_delta"],
          "ties", ties, "spread", spread, flush=True)


if __name__ == "__main__":
    results.mkdir(exist_ok=True)
    command, *names = sys.argv[1:]
    if command == "controls":
        controls()
    elif command == "confirmation":
        confirmation()
    elif command == "restart":
        for run in names:
            restart(run)
    else:
        assert command == "formation"
        model = ActivationPlane()
        for run in names:
            formation(model, run)
