"""Unmodified incremental matrix residual on the 64-step grid 3 parent."""
from hold import (Path, sys, np, Slab, System, restore, minimum, bracket, store,
                  reconstruct, check_stage, save, peak, work)


def run(parent, destination):
    destination.mkdir(parents=True)
    o = Slab(3)
    old = restore(o, parent/"3-0-6-82-64")
    solver = System(o, 6)
    queue = list(np.arange(257, 641)*1.e-6/16)
    release = None
    records = []
    start = reconstruct(o, old)
    while queue:
        t = queue.pop(0)
        proposal = solver.trial(old, t, old.shear, release)
        if minimum(o, proposal[1], proposal[3])[1] < -o.tol/o.scale:
            assert release is None
            proposal, _, row, _ = bracket(solver, old, proposal[1], proposal)
            release = np.arange(o.nx) == np.unravel_index(row, o.shape)[1]
            queue.insert(0, t)
        else:
            release = None
        mid, end, rm, re = proposal
        middle, final = reconstruct(o, mid), reconstruct(o, end)
        for state, before, fields, prev, rows in ((mid, start, middle, old, rm),
                                                  (end, middle, final, mid, re)):
            direct = fields["phase"]
            errors = np.where(state.d > prev.d, abs(direct), np.maximum(-direct, 0.))*o.allowed
            index = np.argmax(errors)
            records.append(dict(time=state.time, row=index, incremental=rows[index],
                                direct=direct[index], tolerance=o.tol,
                                worst_matrix=o.violation(state.d, prev.d, rows),
                                error=peak(direct-rows)))
            try:
                check_stage(o, solver.N, old, prev, state, start, before, fields,
                            mid.V, state.time-old.time)
            except AssertionError:
                store(destination/"failed", mid, end)
                store(destination/"incoming", old, old)
                save(destination/"residual.csv", records)
                print("Rejected", records[-1], flush=True)
                raise
        work(o, old, mid, end, start, final)
        old, start = end, final
        if len(records) % 40 == 0:
            print(old.time, solver.corrections, flush=True)
    save(destination/"residual.csv", records)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
