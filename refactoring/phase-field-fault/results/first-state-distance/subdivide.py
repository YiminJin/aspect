"""Compare only local errors, holding the incoming fields fixed."""
from pathlib import Path
import sys

from resolve import Continuation, D, advance, frame, pair, peak, size, work
from measure import force, fastest
from damage_reference import write


def compare(s,left,right,mode,hold=False):
    rows = []
    k = fastest(abs(left.rate))
    for parts in (1,2,4):
        p = left
        s.factor = None
        friction = error = maximum = 0.
        for i in range(1,parts+1):
            start = p
            q = left.q+(right-left.q)*i/parts
            mid,p = advance(s,start,q,mode,hold)
            old,E0 = frame(s,start)
            end,E = frame(s,p)
            terms = work(s,old,frame(s,mid)[0],end,E0,E,D*(p.q-start.q))
            friction += terms["friction"]
            error += terms["defect"]
            maximum = max(maximum,terms["mid_limit"])
        rows.append(dict(mode=mode,clock=left.q,q=q,parts=parts,max_Dc=maximum,cut=k,
                         mid_last_m_s=mid.rate[k],end_m_s=p.rate[k],f_Pa=force(s,p)[k],
                         age_s=p.state.age[k],U_Dc=size(p),friction=friction,defect=error,
                         max_b=peak(p.state.b),travel_m=p.state.travel[k]-left.state.travel[k]))
    return rows


def check(root,n,law):
    if n!=8:
        print("Using the completed whole-path temporal refinements on the fine grid.")
        return
    s = Continuation(root/"input",n,law)
    run = root/"r1"/f"{n}-{law}"
    steps = (4,16,29,42) if law=="weak" else (4,9,17,33)
    rows = []
    for i in steps:
        left = pair(run,f"coupled{i}")[1]
        end = pair(run,f"coupled{i+1}")[1]
        rows.extend(compare(s,left,end.q,"coupled"))
        assert abs(size(end)-rows[-3]["U_Dc"])<1.e-9
    write(run/"local.csv",rows)


if __name__=="__main__":
    check(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3])
