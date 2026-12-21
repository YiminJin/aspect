"""Physical event brackets and the local terms behind large traction differences."""
from collections import defaultdict

import numpy as np

from common import wide, a, b, eta, compression, Dc, trace


def resistance_terms(theta,rate):
    """For a post-processed force attribution only. Preserve sign down to zero."""
    v0 = 1.e-6
    state = b*np.log(theta*v0/Dc)
    return np.arcsinh(rate/(2*v0)*np.exp((.75+state)/a))*a*compression


def force_diagnostic(left,right,index,x,y,records,g):
    """Hold the right age, then the left rate. No log-velocity approximation at rest."""
    t,m,n = np.intersect1d(x["time"],y["time"],return_indices=True)
    assert len(t)==len(records)
    for j,r in enumerate(records):
        if wide(r["force"])<822:
            continue
        key = int(r["force_key"])
        u,v = (np.searchsorted(h["keys"],key) for h in (x,y))
        i,k = m[j],n[j]
        row = dict(left=left,right=right,index=index,time=t[j],key=key,s_m=g.s[key],ds_m=g.ds[key],
                   smooth=r["smooth"],left_stage=r["left_stage"],right_stage=r["right_stage"])
        for side,h,obs,col in (("left",x,i,u),("right",y,k,v)):
            present = col<len(h["keys"]) and h["keys"][col]==key
            for field in ("C","D","travel","theta","f","V"):
                row[side+"_"+field] = h[field][obs,col] if present else wide(0)
        V,W = row["left_V"],row["right_V"]
        p,q = row["left_theta"],row["right_theta"]
        row["delta_f"] = row["left_f"]-row["right_f"]
        assert abs(row["delta_f"])==wide(r["force"])
        if min(p,q)>0:
            middle = resistance_terms(q,V)
            rate = middle-resistance_terms(q,W)
            age = resistance_terms(p,V)-middle
            damping = eta*(V-W)
            error = abs(row["delta_f"]-(rate+age+damping))
            row.update(rate_term=rate,age_term=age,radiation_term=damping,closure=error,
                       C_delta_f=max(x["C"][i,u],y["C"][k,v])*abs(row["delta_f"]))
            assert error<2.e-4
        yield row


def movement(series,initial):
    before = initial["motion"]
    previous = initial["time"]
    result = defaultdict(list)
    for block in series:
        h = trace(block)
        for time,packed in zip(h["time"],h["masks"][:,0],strict=True):
            current = np.unpackbits(packed).astype(bool)
            for row in np.flatnonzero(current!=before):
                result[row].append((previous,time,int(current[row])))
            before,previous = current,time
    return result


def releases(name,other,x,y):
    """Preserve the ordinal comparison and flag rows with ambiguous event correspondence."""
    for row in sorted(set(x)|set(y)):
        compatible = [u[2] for u in x[row]]==[v[2] for v in y[row]]
        for n in range(max(len(x[row]),len(y[row]))):
            event = dict(left=name,right=other,row=row,number=n+1,matching_sequence=int(compatible))
            for side,data in (("left",x),("right",y)):
                if n<len(data[row]):
                    lo,hi,moving = data[row][n]
                    event.update({side+"_lo":lo,side+"_hi":hi,side+"_moving":moving})
            if n<min(len(x[row]),len(y[row])):
                low,high = x[row][n][:2],y[row][n][:2]
                event.update(delay=high[1]-low[1],separation=max(0,max(low[0],high[0])-min(low[1],high[1])),
                             same_direction=int(x[row][n][2]==y[row][n][2]))
                if compatible:
                    event["within_ns"] = int(abs(event["delay"])<1.e-9)
            yield event


def established_transfer(left,right,x,y,parent_x,parent_y,origin="common"):
    """Compare the signed increment on every original section, retaining both tip identities."""
    established = np.flatnonzero(parent_x["birth"]==0)
    assert len(established) and np.array_equal(established,np.flatnonzero(parent_y["birth"]==0))
    for key in established:
        carries = []
        for h,s in ((x,parent_x),(y,parent_y)):
            i = np.searchsorted(h["keys"],key)
            assert h["keys"][i]==key
            carries.append(h["slip"][-1,i]-s["slip"][key])
        p,q = carries
        assert x["time"][-1]==y["time"][-1]
        delta = abs(parent_x["time"]-parent_y["time"])
        if origin=="common":
            assert delta==0.
        relative = abs(p/q-1) if q else (np.inf if p else 0.)
        yield dict(left=left,right=right,key=key,tip=int(key in (established[0],established[-1])),
                   origin=origin,start=parent_x["time"],
                   other_start=parent_y["time"],delay=delta,time=x["time"][-1],
                   slip_left=p,slip_right=q,relative=relative,
                   timing_pass=int(delta<1.e-9),transfer_pass=int(relative<.01))


def endpoint_sums(label,directory,guide):
    """Measure just the last 100 ns using endpoint samples and no incoming travel."""
    parent,first,second = [trace(directory/number) for number in ("43","44","45")]
    keys = parent["keys"]
    assert np.array_equal(first["keys"],keys) and np.array_equal(second["keys"],keys)
    assert np.all(parent["C"][-1]>0)
    time = np.r_[parent["time"][-1],first["time"][1::2],second["time"][1::2]]
    speed = np.vstack([parent["V"][-1],first["V"][1::2],second["V"][1::2]])
    assert time[0]==7.90e-6 and time[-1]==8.e-6 and np.all(np.diff(time)>0)
    earlier = np.diff(time)@abs(speed[:-1])/Dc
    later = np.diff(time)@abs(speed[1:])/Dc
    observed = (second["travel"][-1]-parent["travel"][-1])/Dc
    for j,key in enumerate(keys):
        yield dict(label=label,key=key,birth=parent["birth"][-1,j],s_m=guide.s[key],
                   ds_m=guide.ds[key],V_min=min(speed[:,j]),V_max=max(speed[:,j]),
                   increasing=int(np.all(np.diff(speed[:,j])>=0)),left_Dc=earlier[j],
                   right_Dc=later[j],observed_Dc=observed[j])
