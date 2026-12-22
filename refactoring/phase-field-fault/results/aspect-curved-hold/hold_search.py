"""Investigate the failed prescribed-clock comparison without qualifying the interval."""
from native_hold import (ActivationPlane, compact, expand, hold_audit, incoming,
                         independent_search, overlap, read, replay_native, root, runs,
                         store_phase, wide)


def investigate():
    o = ActivationPlane()
    name = "coarse15"
    folder = runs/name
    assert not (folder/"complete").exists()
    matches = read(folder/"comparison.csv.gz")
    low, = [r for r in matches if max(wide(r[k]) for k in ("actual","rebuilt","left_sub","right_sub"))>=.5]
    event, = read(folder/"events.csv")
    assert low["time"]==event["low"] and low["actual_row"] in event["ties"].split()
    hold_audit(folder)
    replay_native(o,name)
    for case in runs.glob(name+"-permission*"):
        compact(root,case.name)
    # Let the native solver choose the bracket using only the original
    # targets from 27 to 29 microseconds. Preserve the failed comparison.
    free = "free-"+name
    if not (runs/free/"complete").is_file():
        independent_search(o,"coarse",15,"coarse",stream=incoming(o,folder,"coarse14"))
    expand(root,free)
    overlap("coarse",15,"coarse")
    hold_audit(runs/free)
    store_phase(runs/free,o)
    compact(root,free)


if __name__=="__main__":
    investigate()
