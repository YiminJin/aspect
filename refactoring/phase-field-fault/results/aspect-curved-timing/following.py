"""Compare whole moving increments and subsequent work at common physical clocks."""
import numpy as np
from trajectories import track, ledger, work, file, tips, match, young, write


def after(left,reference):
    a = track(left)
    b = track(reference)
    c = track("after_"+reference)
    k = np.argmin(abs(a.t-b.start))
    assert abs(a.t[k]-b.start)<=4*np.spacing(b.start) and k%2
    with np.load(file(reference,0)) as z:
        d0 = z["ed"]
    for other in (b,c):
        p,q = match(a,other)
        for i,j in zip(p,q):
            assert i>k
            values = {}
            for x in work:
                # Start both work sums at the left boundary of the
                # coarse last moving step. Each g is a partial sum.
                values[x] = sum(r[x] for r in a.rows[k+2:i:2])+a.rows[i][x]
                values["other_"+x] = ledger(other,x)[j]+(b.summary()[x] if other is c else 0.)
                values["difference_"+x] = values[x]-values["other_"+x]
            for l,row in enumerate(tips):
                d = "d%d"%row
                yield dict(run=left,other=reference,start=b.start,time=a.t[i],stage=i%2,
                           row=row,move=int(a.moving[i,l]),other_move=int(other.moving[j,l]),
                           reaction=a.margin[i,l],other_reaction=other.margin[j,l],
                           own_d=a.rows[i][d],other_d=other.rows[j][d],
                           own_growth=a.rows[i][d]-a.rows[k][d],other_growth=other.rows[j][d]-d0[row],
                           f=max(abs(a.x[i,5]-other.x[j,5])),
                           new_f=max(abs(a.x[i,5,young]-other.x[j,5,young])),
                           V=max(abs(a.x[i,6]-other.x[j,6])),**values)


def history(name):
    a = track(name)
    for i,r in enumerate(a.rows):
        for k,j in enumerate(tips):
            yield dict(run=name,row=j,time=r["time"],stage=i%2,d=r[f"d{j}"],margin=a.margin[i,k],
                       move=int(a.moving[i,k]),new_force=max(abs(a.x[i,5,young])),
                       **{key:r[key] for key in work})


if __name__=="__main__":
    write("follow",(r for a in ("e64-4","s64-4") for b in ("cparent","cref") for r in after(a,b)))
    write("local",(r for n in ("same16","other16","cparent","cref","edge","v64","s64","s64-4","e64-4","e32-7")
                   for r in history(n)))
