"""Bounded discretization controls for the 40 µs rising-branch decision."""
from pathlib import Path
import sys
import datetime
from post import process
from evolve import advance
from reflect import verify

# Compare signs at fixed warp. Integrate one negative bend independently
# for the vertical reflection. Keep the true restart queue to 44 µs.
controls = ("3_p_0_q","3_p_1","3_p_-1")


def run(root,name):
    flat = "3_f_0_split_q" if name.endswith("_q") else name.replace("_p_","_f_")
    for case in (flat,name):
        process(root,case,0)
    for dose in (2,-2):
        print(datetime.datetime.now().isoformat(),name,dose,flush=True)
        advance(root,name,dose,until=40)
        process(root,name,dose,40)
    verify(root,name,2,name)
    if name=="3_p_1":
        process(root,"3_m_-1",0)
        advance(root,"3_m_-1",-2,until=40)
        process(root,"3_m_-1",-2,40)
        verify(root,name,2,"3_m_-1")


if __name__=="__main__":
    for name in sys.argv[2:] or controls:
        assert name in controls
        run(Path(sys.argv[1]),name)
