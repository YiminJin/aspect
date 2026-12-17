"""Reproduce the first two disputed phase rows with exact Bernstein products."""
from pathlib import Path
import sys

from resolve import Continuation, TraceEquilibrium, advance, incoming, pair, ramp, schedule
from check_row import exact_stiffness
from driver_checks import surface_rows
from damage_reference import write


def test(root,law,interval,time,k):
    # Clocks of the original 0.1 Dc shortened interval (weakening) and
    # first secant probe for 10 nm (strengthening). Discard the candidate.
    base = Continuation(root/"input",16,law)
    left = incoming(root,16,law,1,"coupled")
    for i,q in enumerate(schedule(law,1),1):
        if i==interval:
            break
        _,left = advance(base,left,q,"coupled")
        if law=="weak" and i==1:
            # The 10 nm observation was made before the next full step.
            base.factor = None
            advance(base,incoming(root,16,law,1,"coupled"),3.7646157806782554,"coupled")
    result = []
    for model in (Continuation,TraceEquilibrium):
        s = model(root/"input",16,law)
        m,_ = advance(s,left,time,"coupled")
        y = m.state
        _,row,_,_ = Continuation.rows(s,y.x,y.b,y.load,y,0.,0.,y.slip)
        trace = surface_rows(s,y.b)[k]
        matrix = (s.surface0+s.L@y.b)[k]
        drive = matrix-row[k]
        exact = exact_stiffness(s.op,y.b,k)
        reference = s.surface0[k]+exact-drive
        assert abs(trace-drive-reference)<1.e-14
        assert (abs(reference)>=s.tol)==(model==Continuation)
        result.append(dict(law=law,method=model.__name__,left=left.q,q=m.q,end=time,row=k,
                           gap=y.b[k]-left.state.b[k],assembled=row[k],trace=trace-drive,
                           rational=reference,limit=s.tol,penalty_error=matrix-trace,drive=drive))
    return result


def coarse(root):
    """Retain the rejected high-resolution stencil path as a negative control."""
    raw = root/"stencil"
    if not raw.exists():
        raw.mkdir()
        for directory in ("baseline","input"):
            (raw/directory).symlink_to(root.resolve()/directory)
    if not (raw/"r4/8-weak/coupled127-e.npz").exists():
        ramp(raw,8,"weak",4,["coupled"],Continuation)
    s = Continuation(root/"input",8,"weak")
    result = []
    k = 1115
    for base,label in [(raw,"Continuation"),(root,"TraceEquilibrium")]:
        mid,end = pair(base/"r4/8-weak","coupled127")
        y = end.state
        row = s.rows(y.x,y.b,y.load,y,0.,0.,y.slip)[1]
        trace = surface_rows(s,y.b)[k]
        matrix = (s.surface0+s.L@y.b)[k]
        drive = matrix-row[k]
        reference = s.surface0[k]+exact_stiffness(s.op,y.b,k)-drive
        assert abs(trace-drive-reference)<1.e-14
        assert (abs(reference)>=s.tol)==(base==raw)
        result.append(dict(law="weak",method=label,left=2*mid.q-end.q,q=end.q,end=end.q,row=k,
                           gap=y.b[k]-mid.state.b[k],assembled=row[k],trace=trace-drive,
                           rational=reference,limit=s.tol,penalty_error=matrix-trace,drive=drive))
    write(root/"coarse-roundoff.csv",result)


if __name__=="__main__" and len(sys.argv)==3:
    coarse(Path(sys.argv[1]))
elif __name__=="__main__":
    root = Path(sys.argv[1])
    rows = test(root,"weak",9,3.85945389039628,4544)+test(root,"strength",4,3.857755535602076,4680)
    write(root/"roundoff.csv",rows)
