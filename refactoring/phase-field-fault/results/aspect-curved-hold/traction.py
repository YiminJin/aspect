"""Localize the largest clock discrepancy with a crossed-history replay at fixed clocks."""
import numpy as np

from hold_fe import root, trace, peak, write
from measures import Origins
from contrast import decompose


def indices(history,times):
    k = np.searchsorted(history["time"],times)
    assert np.array_equal(history["time"][k],times)
    return k


def inspect(location,output):
    """Separate changing the clock after 40 µs from changing the incoming state."""
    origin = Origins(location,"coarse")
    grid = origin.grid
    main = trace(location/"coarse/21")
    fine = trace(location/"fine/21")
    records = {tag:trace(location/"peakWindow"/tag)
               for tag in ("even0","even1","shift0")}
    coarse,child = records["even0"],records["even1"]
    keys = coarse["keys"]
    for history in (main,fine,*records.values()):
        assert np.array_equal(history["keys"],keys)
    coarse_times = coarse["time"]
    local = indices(main,coarse_times)
    for key in ("f","V","slip","travel","theta","birth","masks","C","D"):
        assert np.array_equal(coarse[key],main[key][local])
    nested = indices(fine,child["time"])
    common = indices(child,coarse_times)
    # Use the actual stored time. The nominal 40 µs lies one ulp
    # from its decimal literal after partitioning the 39–41 µs block.
    with np.load(location/"peakWindow/even0/start.npz") as f:
        start_time = float(f["etime"])
    assert abs(start_time-40.e-6)<=np.spacing(40.e-6)
    parent = indices(main,[start_time])[0]
    other = indices(fine,[start_time])[0]
    assert parent%2==other%2==1
    records["carried"] = {k:(v if k=="keys" else v[nested]) for k,v in fine.items()}
    right = records["carried"]
    force = coarse["f"]-right["f"][common]
    clock = coarse["f"]-child["f"][common]
    history = child["f"][common]-right["f"][common]
    assert peak(force-clock-history)<1.e-10
    polarity = coarse["V"]*right["V"][common]<0
    a,b = np.unravel_index(abs(force).argmax(),force.shape)
    selected = polarity.any(axis=0) | (abs(force).max(axis=0)>=1.e5)
    assert selected[b]
    print("Peak Pa",force[a,b],"local",clock[a,b],"history",history[a,b],
          "key",keys[b],"time",coarse_times[a],"selected",keys[selected],flush=True)
    visits = []
    for j,t in enumerate(coarse_times):
        for k in np.flatnonzero(selected):
            index = keys[k]
            row = dict(time=t,stage=j%2,key=index,x=grid.x[index],s=grid.s[index],ds=grid.ds[index],
                       total=force[j,k],clock=clock[j,k],history=history[j,k],opposite=int(polarity[j,k]))
            for tag,h,i in (("left",coarse,j),("child",child,common[j]),("right",right,common[j])):
                for field in ("V","f","C","D","theta","birth","travel","slip"):
                    row[tag+"_"+field] = h[field][i,k]
            decompose(row)
            visits.append(row)
    write(output/"traction_split.csv",visits)

    # Sum both loss terms at the implicated stations on both sides,
    # including every opposite-sign pair in the common observations.
    summary = []
    ds = grid.ds[keys[selected]]
    for tag,h in records.items():
        start,i = (fine,other) if tag=="carried" else (main,parent)
        assert np.all(h["V"]*h["f"]>=0)
        friction = h["friction"][-1]-start["friction"][i]
        radiation = h["radiation"][-1]-start["radiation"][i]
        travel = h["travel"][-1]-start["travel"][i]
        power = h["V"][:,selected]*h["f"][:,selected]
        assert np.min(friction)>=0 and np.min(radiation)>=0 and np.min(travel)>=0
        summary.append(dict(case=tag,steps=len(h["time"])//2,first=h["time"][0],end=h["time"][-1],
                            count=len(ds),length=sum(ds),peak_speed=peak(h["V"][:,selected]),
                            peak_force=peak(h["f"][:,selected]),max_power=peak(power),
                            peak_travel=peak(travel[selected]),last_travel=peak(h["travel"][-1,selected]),
                            least_C=np.min(h["C"][:,selected]),most_C=np.max(h["C"][:,selected]),
                            losses=ds@(friction+radiation)[selected],all_losses=grid.ds[keys]@(friction+radiation),
                            negative_rates=np.count_nonzero(h["V"][:,selected]<0)))
    write(output/"traction_window.csv",summary)
    # The two nested runs have identical clocks but different accepted parents.
    same_clock = []
    for j,t in enumerate(child["time"]):
        delta = child["f"][j]-right["f"][j]
        same_clock.append(dict(time=t,key=keys[abs(delta).argmax()],force=peak(delta),
                               speed=peak(child["V"][j]-right["V"][j]),
                               opposite=np.count_nonzero(child["V"][j]*right["V"][j]<0)))
    write(output/"incoming_history.csv",same_clock)


if __name__=="__main__":
    inspect(root,root/"measure")
