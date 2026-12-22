"""Run the unchanged 20C.10 recovery experiment before introducing alternative seeds."""
from initial_guess import SecondGuess
import hold_fe as fe
from pathlib import Path
import traceback
archive=Path(fe.__file__).parent/"data"
o=fe.ActivationPlane()
for label,name in (("peakWindow/even2","even"),("peakWindow/shift1","shift"),("fine/06a","early")):
    folder=archive/label
    start=fe.checkpoint(o,folder)
    target=next(t for t in fe.np.loadtxt(folder/"targets.txt").tolist() if t>start[0][1].time)
    probe=SecondGuess(o,-1,True)
    print("Probe",label,"to",target,flush=True)
    try:
        fe.solve(o,"pilot/"+name,start,[target],solver=probe)
    except (ArithmeticError,AssertionError):
        traceback.print_exc()
    if probe.retries: fe.write(fe.root/"pilot"/name/"seeds.csv",probe.retries)
    original=fe.checkpoint(o,folder)
    fe.same(start[0],original[0])
    for a,b in zip(original[1:],start[1:]): assert fe.np.array_equal(a,b)
