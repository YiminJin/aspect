"""Independent verification from serialized records. This file imports no experiment code."""
import argparse
from collections import defaultdict
import csv
import gzip
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq


real = np.longdouble
length = .0625
bend = 1.5*length
levels = (.010,.0125,.015,.0175,.020)
marks = (1.5,2.,2.25,2.50)


def load(path):
    with (gzip.open(path,"rt") if path.suffix==".gz" else path.open()) as f:
        return list(csv.DictReader(f))


def save(path,rows):
    with path.open("w") as f:
        w = csv.DictWriter(f,sorted(set().union(*rows)),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def unpack(path, key):
    if key in path:
        return path[key]
    if key=="travel" and "identical_travel" in path and path["identical_travel"]:
        return unpack(path,"slip")
    paired = key+"_paired80" in path
    data = path[key+("_paired80" if paired else "_x87")]
    zero = np.zeros(data.shape[1:]+(16,),np.uint8)
    zero[...,:10] = np.moveaxis(data,0,-1)
    if paired:
        m = zero.shape[1]//2
        zero[:,:m] ^= zero[:,-m:][:,::-1]
    return zero.view(real)[...,0]


def basis(t):
    return np.array([(1-t)**2,2*t*(1-t),t*t])


def elevation(s):
    # s is the nonnegative Cartesian abscissa. Integrate the guide slope.
    z = np.clip((s-bend)/(.25-bend),0.,1.)
    return 1.28*(.25-bend)*z**3*(1/3-z/2+z*z/5)


def arc(s):
    def integrand(x):
        z = (x-bend)/(.25-bend)
        return np.hypot(1.,1.28*z*z*(1-z)**2)
    return min(s,bend)+max(s-.25,0)+(
        quad(integrand,bend,min(.25,s),epsabs=2.e-15)[0] if s>bend else 0.)


def touching(x):
    j = int(round(x))
    return (j-1,j) if abs(x-j)<1.e-12 else (int(np.floor(x)),)


def sample(d,x,y):
    ny,nx = d.shape[:2]
    u,v = x*nx/.75+nx/2,y*ny/.5+ny/2
    return [basis(v-j)@d[j,i]@basis(u-i) for j in touching(v) for i in touching(u)]


def section(d,side,transverse):
    """Independently evaluate polynomials by interior sampling in physical coordinates.

    Test both DG traces at every boundary. On open segments recover the
    tensor restriction by Chebyshev interpolation and isolate every level
    crossing on monotone pieces, checking interior roots against the original field.
    """
    ny,nx = d.shape[:2]
    h = .75/nx
    assert h==.5/ny
    points = np.arange(ny//2+1 if transverse else nx//2+1)*h
    if not transverse:
        points = np.unique(np.append(points,[bend,.25]))
    def evaluate(q):
        if transverse:
            return sample(d,0.,side*q)
        return sample(d,side*q,side*elevation(q))
    result = {q:points[-1] for q in levels}
    for left,right in zip(points[:-1],points[1:]):
        if max(result.values())<=left:
            break
        face = min(evaluate(left))
        for level in levels:
            if face<level:
                result[level] = min(left,result[level])
        if max(result.values())<=left:
            break
        # Do not sample a DG boundary from the adjacent cell while locating a root.
        degree = 12 if not transverse and bend<=left<.25 else 2
        nodes = np.polynomial.chebyshev.chebpts1(degree+1)
        abscissa = (left+right)/2+(right-left)*nodes/2
        restrictions = np.array([evaluate(x) for x in abscissa])
        for j,y in enumerate(restrictions.T):
            poly = np.polynomial.Chebyshev.fit(nodes,y,degree,domain=(-1.,1.))
            roots = poly.deriv().roots()
            splits = [-1.,*sorted(z.real for z in roots if abs(z.imag)<1.e-7 and abs(z.real)<1),1.]
            for level in levels:
                if result[level]<=left:
                    continue
                for a,b in zip(splits[:-1],splits[1:]):
                    if poly(a)<level:
                        t = a
                    elif poly(b)<level:
                        t = brentq(lambda r:poly(r)-level,a,b)
                    else:
                        continue
                    crossing = left+(t+1)*(right-left)/2
                    if -1+1.e-6<t<1-1.e-6:
                        assert abs(evaluate(crossing)[j]-level)<1.e-11
                    result[level] = min(result[level],crossing)
                    break
    return result


def test_trace(phase,nx,record,side):
    d = phase.astype(float).reshape(-1,nx,3,3)
    x,s = section(d,side,False),section(d,side,True)
    gap = 0.
    for level in levels:
        k = str(int(round(10000*level)))
        for name,value in (("x",x[level]),("s",arc(x[level])),("r",s[level])):
            gap = max(gap,abs(value-float(record[name+k])))
    assert gap<2.e-11,(gap,record["time"],side)
    return gap


def check_increment(previous,values,ds,h,k):
    # Use the two-step difference formula at e, not the weighted rate sum.
    g,e = values[0],values[k]
    gamma = 2-np.sqrt(real(2))
    scale = gamma*h/2
    if k==0:
        def change(a,b,c):
            return b-a
        def source(a,b):
            return scale*(a+b)
    else:
        def change(a,b,c):
            return c-b+(gamma-1)**2/(gamma*(2-gamma))*(a-b)
        def source(a,b):
            return scale*b
    live = e["C"]>0
    age0 = np.where(previous["theta"]>0,previous["theta"],1.)
    v0,v = previous["V"],e["V"]
    result = {}
    for name,old,new in (("slip",v0,v),("travel",abs(v0),abs(v)),
                         ("theta",1-abs(v0)*age0/1.e-6,1-abs(v)*e["theta"]/1.e-6)):
        first = age0 if name=="theta" else previous[name]
        error = change(first,g[name],e[name])-source(old,new)
        result[name] = np.max(abs(error[live]))
        assert result[name]<(1.e-13 if name=="theta" else 1.e-15)
    assert np.all(e["theta"][live]>0) and not np.any(e["theta"][~live])
    assert np.array_equal(live,np.isfinite(e["birth"]))
    f = e["f"]
    expected = 6.e6*.0137*np.arcsinh(v/(2.e-6)*np.exp(.75/.0137)*e["theta"]**(.0156/.0137))
    result["law"] = np.max(abs(expected+4203173.4*v-f))
    assert result["law"]<1.e-4
    balance = e["D"]-e["slip"]-e["C"]*f
    denom = abs(e["D"])+abs(e["slip"])+abs(e["C"]*f)
    result["kinematics"] = np.max(abs(balance[denom>0])/denom[denom>0])
    assert result["kinematics"]<1.e-11
    # For loss at g, old power enters the trapezoid. At e, use the BDF equation.
    for name,v1,v2 in (("friction",(previous["f"]-4203173.4*v0)*v0,(f-4203173.4*v)*v),
                       ("radiation",4203173.4*v0*v0,4203173.4*v*v)):
        delta = change(previous[name],g[name],e[name])
        assert np.all(v2>=0)
        result[name] = ds@abs(delta-source(v1,v2))
        assert result[name]<1.e-9
    return result


def geometry(archive, name):
    if name in ("mesh48","time48"):
        with np.load(archive/name/"grid.npz") as a:
            return 48,a["x"].astype(float),a["ds"].astype(float)
    points = load(archive.parents[1]/"aspect-curved-replay/data/sections.csv")
    assert [int(r["key"]) for r in points]==list(range(len(points)))
    return 36,np.array([float(r["x_m"]) for r in points]),np.array([float(r["ds_m"]) for r in points])


def check_peaks(path, rates, powers):
    """Check all grant neighborhoods and sensitivity to the diagnostic window."""
    rows = []
    for name,samples in (("specimen",rates),("bend",rates),("power",powers)):
        clocks = [s["time"] for s in samples]
        y = [s[name] for s in samples]
        peaks = [clocks[i] for i in range(1,len(y)-1) if y[i]>max(y[i-1],y[i+1])]
        for event in load(path/"groups.csv"):
            if int(event["side"])<0:
                continue
            t = float(event["time"])
            row = dict(name=path.name,quantity=name,time=t,cells=event["cells"])
            for width in (125,250,500,1000):
                row[f"count_{width}ns"] = sum(abs(t-q)<=width/1.e9 for q in peaks)
            assert int(event[name+"_count"])==row["count_250ns"],(path,name,t,row)
            rows.append(row)
    return rows


def verify(path, location, archive):
    name = path.name
    nx,x,ds = geometry(archive,name)
    assert abs(ds.sum()-2*arc(.375))<1.e-13 and np.all(ds>0)
    blocks = []
    for r in load(path/"blocks.csv"):
        b = r["block"]
        blocks.append(archive/b.removeprefix("20C10/") if b.startswith("20C10/") else location/b)
    rates,powers = [],[]
    curves = {(float(r["time"]),int(r["side"])):r for r in load(path/"curve.csv.gz")}
    tests = {(int(r["side"]),float(r["marker"]),int(r["linear"])):r for r in load(path/"passage.csv")
             if r["event"]=="joint" and int(r["endpoints"])}
    seen = set()
    largest = defaultdict(float)
    work = {"friction":real(0),"radiation":real(0)}
    events = {}
    start = blocks[0]/"start.npz"
    with np.load(start) as a:
        old_time = float(a["etime"])
        assert old_time==8.e-6
        start_d = a["ed"]
        born = a["ebirth"]
        old_fields = {k:a["e"+k] for k in ("theta","V","travel","f","slip")}
    assert not np.any(born==old_time)
    last = None
    count = 0
    marker_results = []
    raw = real(0)
    first_area = None
    ntests = 0
    for block in blocks:
        if last is not None:
            with np.load(block/"start.npz") as a,np.load(last/"end.npz") as b:
                if block.is_relative_to(archive):
                    # 20C.10 retained compact openings, full endpoints. Check all
                    # eleven archived fields, including the pending permission.
                    assert set(a.files)=={"md","ed","etime","eshear","eslip","etravel",
                                          "ebirth","etheta","eV","ef","pending"}
                else:
                    assert set(a.files)==set(b.files)
                for k in a.files:
                    assert np.array_equal(a[k],b[k]),(name,block,k)
        rows = load(block/"stages.csv.gz")
        if (block/"events.csv").exists():
            for event in load(block/"events.csv"):
                stop = float(event["low"])
                assert stop not in events and float(event["high"])>stop
                assert min(real(event[k]) for k in ("low0_solved","low1_solved","high0_solved",
                                                     "low0_rebuilt","low1_rebuilt","high0_rebuilt"))>=0
                assert max(real(event[k]) for k in ("high1_solved","high1_rebuilt"))<0
                assert 0<=real(event["spread"])<min(real(event[k]) for k in ("low1_solved","low1_rebuilt"))
                assert 0<real(event["width"])<2.e-6
                events[stop] = np.fromstring(event["keys"],dtype=int,sep=" ")
        with np.load(block/"phase.npz") as phases:
            active,profile = phases["rows"],phases["phase"]
        fields = ("theta","slip","travel","C","D","f","V","birth","friction","radiation")
        with np.load(block/"history.npz") as history:
            keys = history["keys"]
            data = {k:unpack(history,k) for k in fields}
            times = history["time"]
        assert len(times)==len(rows)==len(profile) and len(rows)%2==0
        for j in range(0,len(rows),2):
            count += 1
            vals = [{k:data[k][j+stage] for k in fields} for stage in (0,1)]
            if first_area is None:
                # Use the 8 µs ledger of this mesh and this history, including the ramp.
                if nx==48:
                    ledger = archive/name/"09"
                elif name=="native":
                    ledger = archive/"native/ramp45"
                else:
                    family = "fine" if name=="fine" else "coarse"
                    ledger = archive.parents[1]/"aspect-curved-spread/data/blocks"/family/"45"
                with np.load(ledger/"ledger.npz") as a:
                    first_area = a["areas"]
                opening = load(ledger/"stages.csv.gz")[-1]
                assert float(opening["time"])==old_time
                energy_origin = sum(real(opening[z]) for z in ("bulk","spring","fracture"))
                old_fields.update(friction=first_area[0],radiation=first_area[1])
            previous = {k:old_fields[k][keys] for k in old_fields}
            dt = times[j+1]-old_time
            assert dt>0 and times[j]==float(old_time+(2-np.sqrt(real(2)))*dt)
            for k,q in enumerate(vals):
                rec = rows[j+k]
                time = times[j+k]
                assert int(rec["stage"])==k and float(rec["time"])==time
                assert real(rec["external"])==real(rec["wall_rule"])==0
                assert min(real(rec[z]) for z in ("virgin","minimum"))>=0
                assert max(real(rec[z]) for z in ("raw_ratio","ratio"))<1.
                new = np.flatnonzero((q["C"]>0)&~np.isfinite(born[keys]))
                if not k:
                    assert np.array_equal(keys[new],events.get(old_time,[]))
                else:
                    assert not len(new)
                born[keys[new]] = old_time
                assert np.array_equal(q["birth"],born[keys])
                speed = abs(q["V"])
                section = (abs(x[keys])>bend)&(abs(x[keys])<4*length)
                rates.append(dict(time=time,specimen=max(speed),bend=max(speed[section],default=0.)))
                errors = check_increment(previous,vals,ds[keys],dt,k)
                for key,gap in errors.items():
                    largest[key] = max(largest[key],gap)
                now = np.zeros_like(start_d)
                now[active] = profile[j+k]
                assert np.all(now>=start_d) and max(now)<1
                start_d = now
                if not k:
                    continue
                # Integrate changes of both station ledgers, independently of the saved step powers.
                loss = sum(ds[keys]@(q[key]-previous[key]) for key in work)
                powers.append(dict(time=time-dt/2,power=loss/dt))
                for key in work:
                    work[key] += real(rec[key])
                    row = int(key=="radiation")
                    assert abs(ds[keys]@(q[key]-first_area[row,keys])-work[key])<1.e-9
                total = sum(real(rec[z]) for z in ("bulk","spring","fracture"))
                raw += real(rec["raw"])
                value = total+sum(work.values())+raw
                largest["energy"] = max(largest["energy"],abs(value-energy_origin))
                assert largest["energy"]<1.e-9
                verify_here = time in events or j+2==len(rows)
                d = now.reshape(-1,nx,3,3).astype(float)
                for side in (-1,1):
                    r = curves[time,side]
                    order = np.flatnonzero(x*side>0)[::side]
                    for pos in marks:
                        distance = pos*length
                        p = int(np.searchsorted(abs(x[order]),distance))
                        cell = order[p-1:p+1]
                        f = np.searchsorted(keys,cell)
                        measured = np.zeros((2,2))
                        valid = np.isin(cell,keys)
                        for i,z in enumerate(("slip","travel")):
                            measured[i,valid] = q[z][f[valid]]
                        w = (distance-abs(x[cell[0]]))/(abs(x[cell[1]])-abs(x[cell[0]]))
                        for linear in (0,1):
                            slip,travel = measured@([1-w,w] if linear else [0.,1.])
                            ident = (side,pos,linear)
                            passed = float(r["x200"])>=distance and slip>=1.e-8 and travel>=1.e-6
                            if passed and ident not in seen:
                                verify_here = True
                                first = tests[ident]
                                assert float(first["first"])==time and float(first["previous"])==old_time
                                seen.add(ident)
                                incident = min(sample(d,side*distance,side*elevation(distance)))
                                assert abs(incident-real(first["incident"]))<1.e-13
                                marker_results.append(dict(name=name,side=side,position=pos,linear=linear,
                                                           previous=old_time,first=time,slip=slip,travel=travel,
                                                           minimum=incident))
                            if ident in seen:
                                assert passed and int(tests[ident]["persistent"])
                if verify_here:
                    for side in (-1,1):
                        gap = test_trace(now,nx,curves[time,side],side)
                        largest["contour"] = max(largest["contour"],gap)
                        ntests += 1
                for z in old_fields:
                    old_fields[z] = np.zeros(len(x),real)
                    old_fields[z][keys] = q[z]
                old_time = time
        with np.load(block/"end.npz") as checkpoint:
            assert checkpoint["etime"]==old_time and np.array_equal(checkpoint["ed"],start_d)
            for f in ("theta","slip","travel","f","V"):
                assert np.array_equal(checkpoint["e"+f],old_fields[f])
            assert np.array_equal(checkpoint["ebirth"],born)
            assert np.array_equal(checkpoint["pending"],events.get(old_time,[]))
        with np.load(block/"ledger.npz") as acc:
            assert np.array_equal(acc["areas"],[old_fields["friction"],old_fields["radiation"]])
            for j,key in enumerate(("wall","friction","radiation")):
                assert real(rows[-1][key+"_total"])==acc["totals"][j]
        last = block
    assert seen=={k for k,r in tests.items() if r["first"]}
    for event in load(path/"formations.csv"):
        ids = events[float(event["time"])]
        half = ids[x[ids]*int(event["side"])>0]
        assert np.array_equal(half,np.fromstring(event["keys"],dtype=int,sep=" "))
        assert abs(ds[half].sum()-float(event["length"]))<1.e-15
    return dict(name=name,time=old_time,pairs=count,formations=len(events),traces=ntests,
                **dict(largest)),marker_results,check_peaks(path,rates,powers)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("archive",type=Path)
    p.add_argument("data",type=Path)
    p.add_argument("measure",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("names",nargs="+")
    a = p.parse_args()
    rows,markers,peaks = [],[],[]
    a.output.mkdir(exist_ok=True,parents=True)
    for name in a.names:
        row,events,signals = verify(a.measure/name,a.data,a.archive)
        print(row,flush=True)
        rows.append(row)
        markers.extend(events)
        peaks.extend(signals)
        save(a.output/"independent_peaks.csv",peaks)
        save(a.output/"independent.csv",rows)
        save(a.output/"independent_markers.csv",markers)
