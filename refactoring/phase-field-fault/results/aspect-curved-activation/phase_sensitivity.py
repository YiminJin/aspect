"""At common physical times only, substitute signed endpoint forces on exactly shared new keys."""
import numpy as np
from activation_plane import ActivationPlane
from windows import root, keys, tips
from check_entry import recover, table
from evolution import restore
from plane import G, magnitude, peak


def endpoints(o,name):
    folder = root/"fe"/name
    for file in sorted(folder.glob("step*.npz")):
        yield restore(file,o)[0][1]


def comparison(o,a,b):
    # Keep only small station data for the other history.
    other = [(end.time,end.f,end.theta>0,end.V) for end in endpoints(o,b)]
    left = root/"fe"/a
    rows = []
    for file in sorted(left.glob("step*.npz")):
        pair,_ = restore(file,o)
        mid,s = pair[:2]
        clock,force,live,rate = min(other,key=lambda r:abs(r[0]-s.time))
        if abs(s.time-clock)>4*np.spacing(s.time) or not (s.theta[keys]>0).all():
            continue
        assert np.array_equal(live,s.theta>0)
        r = recover(o,s)
        phi = o.N@s.d
        tau = r["tau"]
        weight = o.w*magnitude*(1+3*phi)/(2*G*(1-phi)**3)
        blocked = ~o.eligible(live)&o.allowed
        residual = r["phase"]/o.mass
        unique = np.r_[1056:1068,1304:1316]
        for which,use in (("all",keys),("exclusive",unique),("single",[1304])):
            delta = np.zeros(o.ns)
            delta[use] = (s.f-force)[use]
            change = o.R*delta[o.station]/(1+r["H"])
            dr = -(o.N.T@(weight*change*(2*tau+change)))/o.mass
            for i in tips if which!="single" else (4086,):
                # Also record the worst sign change over every blocked row.
                rows.append(dict(run=a,other=b,group=which,step=int(file.stem[4:]),time=s.time,
                                 row=i,margin=residual[i],delta=dr[i],after=residual[i]+dr[i],
                                 held=int(s.d[i]==mid.d[i]),blocked=min(residual[blocked]),
                                 blocked_after=min((residual+dr)[blocked]),blocked_delta=peak(dr[blocked]),
                                 force=peak(delta),traction=peak(change),rate=peak((s.V-rate)[use])))
    assert rows and abs(rows[-1]["time"]-other[-1][0])<=4*np.spacing(other[-1][0])
    return rows


if __name__=="__main__":
    o = ActivationPlane()
    data = []
    for a,b in (("e16","s16"),("e16","e32"),("e32","s32"),("e32","e64"),
                ("e64","s64"),("l16","l32"),("l32","g32"),("u8","v8"),
                ("u8","u16"),("u16","u8"),("u16","v16"),("u16","u32"),
                ("u32","u16"),("u32","v32")):
        data.extend(comparison(o,a,b))
        table(root/"sensitivity.csv",data)
        print(a,b,len(data),flush=True)
