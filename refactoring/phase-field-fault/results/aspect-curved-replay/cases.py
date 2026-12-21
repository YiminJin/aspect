"""Stage 20C.8 inputs, private ASPECT invocations and independent FE schedules."""
from pathlib import Path
from time import perf_counter
import shutil
import subprocess
import sys

import numpy as np

here = Path(__file__).resolve().parent
loading = here.parent/"aspect-curved-loading"
sys.path.insert(0, str(loading))
from adaptive_ramp import restored
from fe_stream import (ActivationPlane, Unpredicted, base, empty, refine, read, root, save,
                       write, wide, validate, Meter, G, peak)
from audit_tr import recover, check_pair
from rollback import Buffered, ordinary

data = here/"data"
inputs = data/"inputs"
archive = loading/"data/replay"
compact = ("quiet", "alias", "parent", "iAll", "iDeep")
native = root/"native"
starts = root/"input"


def clocks(name):
    if name == "quiet":
        return [3.90625e-9]
    if name == "iAll-quiet":
        with np.load(archive/"native.npz") as z:
            return [float(z["start"])+5.e-12]
    if name in ("iAll", "iDeep"):
        with np.load(archive/"native.npz") as z:
            return list(refine(float(z["start"]), float(z["time"]), 32))
    key = name.split("-")[0]
    row, = read(archive/("alias.csv" if key == "alias" else "request.csv"))
    start, end = float(row["start"]), float(row["end"])
    if name == key:
        return [end]
    return [(start+end)/2, end]


def parent(o, name):
    if name == "quiet":
        state = o.initial_state()
        rows = o.direct(state.d)
        return (state, state, rows, rows), o.core
    source = inputs if name == "handoff" else archive
    pair = restored(source/(name+".npz"), o)
    prior = restored(inputs/(name+"-prior.npz"), o)[1]
    return pair, prior.d


def export_state(o, name):
    pair, obstacle = parent(o, name)
    # A headerless private interchange with implicit tensor grid sizes.
    # No outgoing data, masks, capacity, point shear or reactions.
    with (starts/(name+".bin")).open("wb") as stream:
        def put(array):
            np.asarray(array, wide).tofile(stream)
        put(obstacle)
        for state in pair[:2]:
            put([state.time])
            displacement = np.zeros((2, o.full_nodes), wide)
            displacement[:, o.free] = state.u[:o.nu].reshape(2, -1)
            put(displacement)
            put([0])
            put(state.u[o.nu:])
            put(state.d)
            live = o.live(state.d)
            assert np.array_equal(live, state.theta > 0)
            put(np.array([np.where(live, state.birth, 0), state.theta, state.V,
                          state.f, state.slip, state.travel]).T)
            put(state.local[live[o.station]])


def prepare(o, names):
    assert np.finfo(wide).nmant == 63 and np.dtype(wide).itemsize == 16
    starts.mkdir(exist_ok=True)
    for name in names:
        if name != "quiet":
            s = restored(inputs/(name+"-prior.npz"), o)[1]
            pair, _ = parent(o, name)
            validate(o, s, pair)
            rows = [row for row, *_ in check_pair(o, s, pair, recover(o, s))]
            write(starts/(name+".csv"), rows)
            if name == "handoff":
                assert pair[1].time == 5.71875e-6
                # Compare the recorded last loading stage to the imported pair.
                rows = [r for r in read(loading/"data/stages.csv.gz") if r["run"] == "iAll"]
                assert any(float(r["time"]) == pair[1].time for r in rows)
        export_state(o, name)
        print("Prepared", name, flush=True)


def aspect(run, name, times, *, veto=0., restart=None, diagnostic=False, free=False):
    folder = native/run
    folder.mkdir(parents=True)
    for path in ("seed.prm", "libfinite_seed.release.so"):
        shutil.copyfile(root/"seed"/path, folder/path)
    (folder/"entry.prm").write_text(
        "include seed.prm\nset Output directory = stage\nset End time = 1.5625e-8\n")
    (folder/"entry.rule").write_text(".08 6 6\n")
    if restart:
        shutil.copyfile(restart, folder/"restart.bin")
    else:
        shutil.copyfile(starts/(name+".bin"), folder/"parent.bin")
    options = [int(flag) for flag in (name == "handoff", restart is not None, diagnostic, free)]
    (folder/"replay.in").write_text(" ".join(map(str, [*options, veto]))+"\n"+
                                    "".join(f"{t:.17g}\n" for t in times))
    timer = here.parent/"aspect-first-growth/timed.py"
    with (folder/"run.log").open("w") as stream:
        subprocess.run([sys.executable, timer, root/"replay/aspect", "entry.prm"],
                       cwd=folder, check=True, stdout=stream, stderr=subprocess.STDOUT)
    log = (folder/"run.log").read_text()
    assert "Private TR-BDF2 replay complete" in log and "Termination requested by criterion: end time" in log
    print(run, log.splitlines()[-1], flush=True)


def independent(o, name):
    folder = base/name
    folder.mkdir(parents=True)
    trial, _ = parent(o, name.split("-")[0])
    solver = Unpredicted(o)
    meter = Meter(solver)
    for step, end in enumerate(clocks(name), 1):
        old = trial[1]
        trial = solver.trial(old, end, empty)
        validate(o, old, trial)
        save(folder/f"pair{step}", trial, empty)
    write(folder/"done.csv", [meter.cost()])
    print(name, solver.pairs, solver.corrections, perf_counter()-meter.start, flush=True)


class Recorded(Buffered):
    """The unchanged bounded rollback. Retain both stages of each accepted pair."""
    def accept(self, trial, grant, target, depth):
        super().accept(trial, grant, target, depth)
        save(self.folder/f"pair{len(self.clocks)}", trial, grant)


def activation(o, n):
    label = "active"+str(n)
    run = Recorded(o, label, "iAll", 4)
    run.mode, run.factor = "bounded", 4
    run.run(ordinary("iAll", run, n, 0.))
    # Verify every regenerated stage clock against the 20C.7 archive.
    prior = [r for r in read(loading/"data/stage.csv.gz") if r["run"] == f"iAll_{n}a_c4"]
    observed = [r for path in sorted(run.folder.glob("rows*.csv.gz")) for r in read(path)]
    assert [float(r["time"]) for r in prior] == [float(r["time"]) for r in observed]
    assert all(int(float(a["count"])) == int(float(b["count"])) for a, b in zip(prior, observed))
    print("Reproduced", len(observed), "stage clocks", flush=True)


def replay(run):
    if run.startswith("import-"):
        return aspect(run, run.split("-")[1], [], diagnostic=run=="import-alias")
    if run.startswith(("active", "free")):
        n = int(run.removeprefix("free").removeprefix("active"))
        label = f"iAll_{n}a_c4"
        recorded = loading/"data"
        times = [float(r["time"]) for r in read(recorded/"stage.csv.gz")
                 if r["run"] == label and int(r["stage"]) == 1]
        assert times[-1] == 5.75e-6
        free = run.startswith("free")
        if free:
            # Remove the extra localized low. Only original target clocks
            # and the ordinary switch refinements remain in this search.
            event, = (r for r in read(recorded/"formation.csv.gz") if r["run"] == label)
            times.remove(float(event["entry"]))
        return aspect(run, "handoff", times, free=free)
    if run == "veto":
        return aspect(run, "parent", clocks("parent-half"), veto=clocks("parent")[0])
    if run == "first":
        return aspect(run, "parent", clocks("parent-half")[:1])
    if run == "restart":
        return aspect(run, "parent", clocks("parent"), restart=native/"first/committed.bin")
    aspect(run, run.split("-")[0], clocks(run), diagnostic=run=="alias")


if __name__ == "__main__":
    mode, *names = sys.argv[1:]
    if mode == "native":
        for name in names:
            replay(name)
    else:
        plane = ActivationPlane()
        if mode == "prepare":
            prepare(plane, names or compact)
        elif mode == "reference":
            for name in names:
                independent(plane, name)
        elif mode == "activation":
            (base/"iAll").mkdir(parents=True, exist_ok=True)
            shutil.copyfile(inputs/"handoff.npz", base/"iAll/k100.npz")
            for name in names:
                activation(plane, int(name))
        else:
            raise ValueError(mode)
