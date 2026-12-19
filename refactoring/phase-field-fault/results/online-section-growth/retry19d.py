"""Diagnose the one rejected proposal with the archived 19B iteration limit."""
from pathlib import Path
import sys
from time import process_time, perf_counter
import numpy as np
from sections19d import inputs, Bulk, here
from growth19d import Growth
from material19d import restore
from campaign19d import record_decision
from auditor19d import FullSearch
from chart import peak, save


def replay(root):
    begun,wall = process_time(),perf_counter()
    spec = inputs("3_p_0")
    bulk = Bulk(spec)
    parent = restore(root/"neutral/step0043.npz",spec,bulk)
    solver = Growth(bulk,spec)
    solver.stop_cycles = False  # historical 60-iteration failure diagnostic only
    correct = solver.correction
    def progress(*args):
        result = correct(*args)
        if solver.corrections%50==0:
            print(solver.corrections,process_time()-begun,flush=True)
        return result
    solver.correction = progress
    try:
        solver.decide(parent,44)
        raise AssertionError("expected rejection")
    except ArithmeticError as error:
        reason = str(error)
        assert error.args[0][0]=="Newton"
    audit = FullSearch(spec)
    record_decision(solver,audit)
    assert audit.results[-1]["stage"]=="failed_end"
    # The reference is opened after this isolated rejection.
    from replay19d import references
    trial = solver.unconverged
    with np.load(references["rise"]/"unconverged1.npz") as original:
        assert np.array_equal(trial["shear"],[original["shear"].item(),0])
        for k in ("h","permitted","phase","obstacle","pressure_and_displacement"):
            assert np.array_equal(trial[k],original[k]),k
        assert np.array_equal(trial["target"],original["target"][parent.labels])
        assert not original["target"][~np.isin(np.arange(audit.o.ns),parent.labels)].any()
    with np.load(root/"neutral/failed44.npz") as early:
        for k in ("obstacle","h","permitted","target","shear"):
            assert np.array_equal(trial[k],early[k])
        phase = peak(early["phase"]-trial["phase"])
        displacement = peak((early["pressure_and_displacement"]-trial["pressure_and_displacement"])[:bulk.nu])
    save(here/"data"/"retry60.csv",[dict(reason=reason,corrections=solver.corrections,
        start_us=parent.end.time*1.e6,target_us=parent.targets[0]*1.e6,
        early_d=phase,early_u=displacement,reference_error=0,
        cpu=process_time()-begun,wall=perf_counter()-wall)])


if __name__=="__main__":
    replay(Path(sys.argv[1]))
