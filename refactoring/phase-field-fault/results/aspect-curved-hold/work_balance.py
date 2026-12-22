"""Audit wall and station work at both stages and telescope accepted endpoints in J/m."""
from collections import defaultdict
import math

import numpy as np

from hold_fe import (corner, data, energy, read, recover, restore, trace, write, wide, G, peak)
from common import eta, Dc

loads = ("external","friction","radiation")
diagnostics = ("raw","obstacle","numerical","wall_rule","section_rule","phase_rule")
fields = ("V","theta","slip","travel","f","friction","radiation")


def recover_stop(o, label, destination):
    folder = data/"blocks"/label/"45"
    previous = read(folder/"stages.csv.gz")[-1]
    pair,grant = restore(data/"states"/label/"45/end.npz",o)
    assert not len(grant) and pair[1].time==corner and pair[1].shear==82.e6
    actual = recover(o,pair[1])
    for key in energy:
        assert abs(actual[key]-wide(previous[key]))<1.e-9
    row = dict(time=corner,shear_lift=pair[1].shear,reaction=actual["reaction"],
               resultant=actual["resultant"])
    for key in (*energy,"wall_total","friction_total","radiation_total"):
        row[key] = previous[key]
    write(destination,[row])


def record(row):
    return {k:wide(row[k]) for k in ("time","shear_lift","reaction","resultant",*energy,
                                     "wall_total","friction_total","radiation_total")}


def mechanics(old,new,h,indices,dt,stage):
    # Independent quadrature from retained rates, including the right-limit age.
    a = 1-1/np.sqrt(wide(2))
    b = 1/(2*np.sqrt(wide(2)))
    weights = (a,a) if not stage else (b,b,a)
    v,f,theta = (np.vstack((old[k],h[k][indices])) for k in ("V","f","theta"))
    theta[0,theta[0]==0] = 1.
    def integral(x):
        return dt*np.dot(np.array(weights),x)
    live = new["theta"]>0
    slip = integral(v)
    travel = integral(abs(v))
    friction = integral((f-eta*v)*v)
    radiation = integral(eta*v*v)
    assert np.all(friction>=0) and np.all(radiation>=0)
    error = {}
    for name,increment in (("friction",friction),("radiation",radiation),
                           ("slip",slip),("travel",travel)):
        error[name+"_error"] = peak(new[name]-old[name]-increment)
    error["age_error"] = peak((new["theta"]-theta[0]-integral(1-abs(v)*theta/Dc))[live])
    assert max(error["slip_error"],error["travel_error"])<1.e-15
    assert error["age_error"]<1.e-13
    return friction,radiation,error


def balance(origin, initial, blocks):
    opening = record(initial)
    accum = defaultdict(wide)
    # For native runs the stored ramp totals, the restart and the hold must
    # agree exactly. The FE work sum reassembled on that ramp is a separate
    # numerical comparison. Preserve its discrepancy at the restart.
    restart = blocks[0]/"opening.txt"
    if restart.is_file():
        totals = np.loadtxt(restart,dtype=wide)
        for name,total in zip(("wall_total","friction_total","radiation_total"),totals,strict=True):
            gap = opening[name]-total
            assert abs(gap)<1.e-9
            accum["opening_gap_"+name] = gap
            opening[name] = total
    before = opening
    start = origin.end
    grid = origin.grid
    assert float(opening["time"])==corner and opening["shear_lift"]==82.e6
    results,maxima = [],defaultdict(float)
    total_stages = 0
    for folder in blocks:
        h = trace(folder)
        ids = h["keys"]
        old = {k:start[k][ids] for k in fields}
        rows = read(folder/"stages.csv.gz")
        assert len(rows)==len(h["time"]) and len(rows)%2==0
        for j,row in enumerate(rows):
            stage = j%2
            assert stage==int(row["stage"]) and float(row["time"])==h["time"][j]
            r = record(row)
            assert r["shear_lift"]==82.e6 and r["wall_total"]==opening["wall_total"]
            assert wide(row["external"])==wide(row["wall_rule"])==wide(row["wall"])==0
            now = {k:h[k][j] for k in fields}
            dt = wide(row["dt"])
            index = slice(j-stage,j+1)
            f,q,errors = mechanics(old,now,h,index,dt,stage)
            friction,radiation = grid.ds[ids]@f,grid.ds[ids]@q
            assert max(abs(friction-wide(row["friction"])),abs(radiation-wide(row["radiation"])))<1.e-9
            raw = -sum(r[k]-before[k] for k in energy)-friction-radiation
            rebuilt = sum(wide(row[k]) for k in ("wall_rule","section_rule","phase_rule"))-wide(row["obstacle"])
            assert max(abs(raw-wide(row["raw"])),abs(raw-rebuilt))<1.e-9
            assert abs(raw+wide(row["obstacle"])+wide(row["numerical"]))<1.e-9
            assert abs(r["reaction"]-r["resultant"])*1.e6/G<1.e-9
            if not stage:
                middle = r
                # Wrong-velocity controls, including the very first incoming power.
                bogus = dt*(1-1/math.sqrt(2))*(82.e6/8.e-6)/G*before["reaction"]
                if total_stages==0:
                    accum["wrong_incoming"] = bogus
                    accum["wrong_incoming_full"] = dt/(2*np.sqrt(wide(2)))*(82.e6/8.e-6)/G*before["reaction"]
                    assert abs(accum["wrong_incoming_full"])>abs(bogus)>1.e-9
            for k in ("identity","wall_probe","phase","ratio","raw_ratio","momentum","projection",
                      "inventory","equation","slope","excursion","law","variation","divergence",
                      "obstacle","numerical","raw"):
                errors[k] = abs(wide(row[k]))
            errors["work_gap"] = abs(raw-rebuilt)
            for k,value in errors.items():
                maxima["max_"+k] = max(maxima["max_"+k],value)
            total_stages += 1
            if not stage:
                continue
            for name in (*loads,*diagnostics):
                accum[name] += wide(row[name])
                if name in ("raw","obstacle","numerical"):
                    accum["abs_"+name] += abs(wide(row[name]))
            accum["wrong_ramp"] += dt*(82.e6/8.e-6)/G*(
                (before["reaction"]+middle["reaction"])/(2*np.sqrt(wide(2)))+
                (1-1/np.sqrt(wide(2)))*r["reaction"])
            for name in ("friction","radiation"):
                line = grid.ds[ids]@(now[name]-origin.end[name][ids])
                error = max(abs(line-accum[name]),abs(r[name+"_total"]-opening[name+"_total"]-line))
                assert error<1.e-9
                maxima["max_account"] = max(maxima["max_account"],error)
            old,before = now,r
        start = {k:np.zeros(len(grid.x),wide) for k in fields}
        for k in fields:
            start[k][ids] = old[k]
        change = {k:before[k]-opening[k] for k in energy}
        assert abs(sum(change.values())+accum["raw"]+accum["friction"]+accum["radiation"])<1.e-9
        demand = change["spring"]+change["fracture"]+accum["friction"]+accum["radiation"]
        supply = -change["bulk"]+accum["obstacle"]+accum["numerical"]
        assert abs(demand-supply)<1.e-9
        results.append(dict(demand=demand,supply=supply,time=before["time"],stages=total_stages,start_reaction=opening["reaction"],
                            reaction=before["reaction"],**change,**accum,**maxima))
    return results
