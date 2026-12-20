"""Keep the four-piece post-handoff method fixed and vary only the loading history."""
import sys

from adaptive_ramp import ActivationPlane, Observer, write
from fe_stream import root
from activation_trace import boxes, trace
from common_grid import replay
from linked_span import linked, spans as stopping_spans
from observe_time import solve_clocks


def spans(names, hull):
    """Traverse release and stop together, through two further whole holds on both sides."""
    for name in names:
        a = trace(name)
        # Use one list of requested clocks for the whole plane. Select spans
        # only for diagnosis after each independent event search is complete.
        for event in a.events():
            assert event["valid"]
            start = min(a.transitions(event["release"])[0]-1, a.t.searchsorted(hull["r0"]))
            after = a.t.searchsorted(hull["s1"], side="right")+1
            first = max(event["first"], after)
            final = 2*(first//2+1)+4
            assert start > a.first and final <= len(a.t)
            for row in (event["stop"], event["release"]):
                for i in range(start, final):
                    yield dict(run=name, row=row, index=i, start=a.t[i-1], time=a.t[i],
                               growth=a.rows[i][f"inc{row}"], reaction=a.rows[i][f"r{row}"])


def within(o, source, letter, task):
    refs = [source+"_"+p+"512" for p in "aq"]
    ref = source+"_"+letter+"512"
    runs = [source+"_"+n for n in ("32a_c4", "64a_c4")]
    targets = ["+"+name for name in runs]
    if task == "resolve":
        # Separate probes on either side of a stop need not share one history.
        # Repeat both references through the full union of disputed stop clocks.
        hull = boxes(refs)
        requests = list(stopping_spans(refs, hull))
        for factor in (8, 16):
            linked(o, ref, requests, hull, factor, .01, "reference")
    elif task == "observe":
        solve_clocks(o, ref, targets)
        if letter == "q":
            solve_clocks(o, ref, [refs[0]])
    else:
        hull = boxes(refs)
        requests = list(spans(runs, hull))
        linked(o, ref, requests, hull, int(task), .01 if int(task) == 8 else .1, "both")


def between(o, name, other):
    """Compare every available native stage, then carry the whole stop suffix on one clock."""
    left, right = name+"_64a_c4", other+"_64a_c4"
    solve_clocks(o, right, ["+"+left])
    suffix, stages, cost = replay(o, Observer(o), left, right)
    label = name+"_"+other
    write(root/(label+"_suffix.csv"), suffix)
    write(root/(label+"_suffix_stages.csv.gz"), stages)
    write(root/(label+"_suffix_cost.csv"), [cost])


if __name__ == "__main__":
    action, name, other = sys.argv[1:]
    o = ActivationPlane()
    if action == "between":
        between(o, name, other)
    else:
        within(o, name, other, action)
