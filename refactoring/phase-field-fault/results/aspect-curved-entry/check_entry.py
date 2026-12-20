"""Recover full Cartesian equations, native histories and physical work from ASPECT and FE stages."""
import csv
from entry_limits import limits
import os
from pathlib import Path
import sys
import numpy as np
from scipy.ndimage import label
from evolution import Plane, restore, gate, Equations
from plane import read, recover, G, peak, a, b, eta, compression, Dc, wide

root = Path(os.environ["z"])
nodes,weights = np.polynomial.legendre.leggauss(10)
energy = ("bulk","spring","fracture")


def table(path, rows):
    with path.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=sorted(set().union(*(r.keys() for r in rows))),
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def checks(record, restricted=False):
    for key,bound in limits.items():
        if key in record and not (restricted and key in ("ratio","projection")):
            if not 0<=record[key]<bound:
                raise AssertionError((record.get("run"),record.get("step"),record.get("stage"),key,record[key],bound))


def stage(o,old,previous,before,s,f,mid,half,duration,native=None,restricted=False):
    live = o.live(s.d)
    prior = old.theta>0
    fresh = live & ~prior
    assert np.array_equal(live,s.theta>0) and np.array_equal(live,np.isfinite(s.birth))
    assert not np.any(prior & ~live) and np.array_equal(old.birth[prior],s.birth[prior])
    assert np.all(s.birth[fresh]==old.time)
    assert np.all(s.f*s.V>=0) and not np.any(s.f[~live])
    assert peak(s.shear-s.time*(82.e6/8.e-6))<1.e-6
    assert np.all(s.d>=previous.d) and np.all(s.d<1.) and not s.d[~o.allowed].any()
    cells = s.d.reshape(o.ny,o.nx,9).max(axis=2)>0
    assert label(cells)[1]==1 and not (cells[[0,-1]].any() or cells[:,[0,-1]].any())
    assert min(f["phase"][~o.allowed])>0
    margin = f["phase"]/o.mass
    projection = peak(np.minimum(s.d-previous.d,margin)[o.allowed])
    ratio = o.violation(s.d,previous.d,f["phase"])
    if restricted:
        free = o.eligible(live)
        contact = (s.d==previous.d)&free
        ratio = max(peak((f["phase"]/o.tol)[s.d>previous.d]),-min((f["phase"]/o.tol)[contact]))
        assert ratio<1
    U = o.integral(f["A"])
    C = o.integral(f["F"]*o.R)/G
    assert np.array_equal(live,C>0)
    drive = o.integral(f["F"]*f["Z"])
    scale = abs(drive)+abs(C*s.f)+abs(s.slip)
    equation = peak((drive-C*s.f-s.slip)[scale>0]/scale[scale>0])
    delta = duration*mid.V
    inventory = max(peak(U-s.slip),peak(drive-C*s.f-s.slip),peak(o.integral(f["A"]-before["A"])-(s.slip-previous.slip)))
    initial = np.where(prior,old.theta,1.)[live]
    rate = abs(mid.V[live])/Dc
    t = (nodes+1)*duration/2
    values = np.exp(-np.outer(t,rate))
    theta = initial*np.exp(-duration*rate)+duration/2*(weights@values)
    law = peak(s.f[live]-eta*s.V[live]-compression*a*np.arcsinh(
        s.V[live]/2.e-6*np.exp(.75/a)*s.theta[live]**(b/a)))
    factor = np.exp(.75/a)*mid.theta[live]**(b/a)/2.e-6
    t = (nodes+1)*half/2
    moment = initial*half*np.exp(-half*rate)+half/2*((weights*t)@np.exp(-np.outer(t,rate)))
    slope = eta+compression*a*factor/np.hypot(1,mid.V[live]*factor)*(1-b/a*rate*moment/mid.theta[live])
    assert min(slope)>0 and max(rate)*half<=.43
    u = s.u[:o.nu]
    sc,sn = (o.w*f["A"]*m for m in (o.metric.cos2,o.metric.sin2))
    load = np.r_[o.ay.T@sc-o.ax.T@sn,o.ax.T@sc+o.ay.T@sn]
    pressure = o.pressure_nodes(s.u)
    momentum = peak(o.K0@u+o.C.T@(pressure/G)-load)
    result = dict(ratio=ratio,projection=projection,momentum=momentum,divergence=peak(o.C@u),
                  gauge=abs(o.mean@pressure),weak=peak(o.integral(f["H"]*o.R))*compression*b/(G*Dc),
                  min_C=min(C[live]),slope=min(slope),excursion=max(rate)*half,law=law,
                  age=peak(s.theta[live]-theta),travel=peak(s.travel-old.travel-abs(delta)),
                  slip=peak(s.slip-old.slip-delta),variation=peak(s.local-previous.local-abs(f["A"]-before["A"])),
                  inventory=inventory,equation=equation,count=sum(live),added=sum(fresh),
                  wall_probe=abs(f["resultant"]-f["reaction"])*1.e6/G,
                  wall_margin=min(margin[~o.allowed]),minimum=gate(o,live,f["phase"])[0],
                  low_time=s.time,bulk=f["bulk"],spring=f["spring"],fracture=f["fracture"])
    assert result["wall_probe"]<1.e-9
    if native:
        assert np.array_equal(native.lower,s.d==previous.d)
        result.update(capacity=peak(native.C[live]/C[live]-1),phase=peak((native.rows-f["phase"])/o.mass),
                      transfer=peak(native.A-f["A"])/max(1.e-12,peak(f["Z"])))
    return result


def work(o,old,mid,end,start,f,increment=None):
    dU = end.slip-old.slip
    work = (end.shear-old.shear)/(2*G)*(start["resultant"]+f["resultant"])
    reactions = (end.shear-old.shear)/(2*G)*(start["reaction"]+f["reaction"])
    friction = o.ds@((mid.f-eta*mid.V)*dU)
    radiation = o.ds@(eta*mid.V*dU)
    stored = sum(f[key]-start[key] for key in energy)
    defect = work-stored-friction-radiation
    predicted = o.ds@((.5*(old.f+end.f)-mid.f)*dU)
    predicted += o.w@(start["tau"]*f["tau"]*(f["H"]-start["H"]))/(2*G)
    predicted -= f["fracture"]-start["fracture"]
    assert min(friction,radiation)>=0
    result = dict(wall=abs(work-reactions),identity=abs(defect-predicted),defect=defect,
                  external=work,friction=friction,radiation=radiation)
    if increment is not None:
        result["ledger"] = peak(increment-np.array([work,friction,radiation,*(f[k] for k in energy)]))
    return result


def compare(o,s,r,f,g):
    assert np.array_equal(s.theta>0,r.theta>0)
    live = s.theta>0
    return dict(clock=max(abs(s.time-r.time),peak(s.birth[live]-r.birth[live])),
                displacement=peak(s.u[:o.nu]-r.u[:o.nu]),damage=peak(s.d-r.d),A=peak(f["A"]-g["A"]),
                force=peak(s.f-r.f),speed=peak(s.V-r.V),shear=peak(f["T"]-g["T"]),
                spring_Pa=peak(f["tau"]-g["tau"]),normal=peak(f["normal"]-g["normal"]),
                pressure=peak(o.pressure_nodes(s.u)-o.pressure_nodes(r.u)),theta=peak(s.theta-r.theta),
                history=max(peak(s.slip-r.slip),peak(s.travel-r.travel)),point_history=peak(s.local-r.local),
                energy=max(abs(f[k]-g[k]) for k in energy),mask_difference=np.count_nonzero((s.d>0)!=(r.d>0)))


def ledger(folder):
    return {int(row[0]):row[1:] for row in np.loadtxt(folder/"work.txt",ndmin=2,dtype=wide)}


def validate(name, reference, start, stop, o):
    folder = root/name/"stage"
    path = root/reference
    first = f"step{start:04}.bin" if name=="rising" else "restored.bin"
    pair = read(folder/first,o)
    old = pair.end.s
    before = recover(o,old)
    if start:
        raw = root/"rising"/"stage"/f"step{start:04}.bin"
        x,y = [np.fromfile(p,wide) for p in (folder/first,raw)]
        assert np.array_equal(x,y)
        print("restored",start,len(x),flush=True)
        initial = ledger(raw.parent)[start]
    else:
        assert old.time==0 and len(pair.end.keys)==64 and np.all(old.theta[pair.end.keys]==1)
        assert peak(old.d-o.base)<1.e-12 and peak((pair.end.rows-before["phase"])/o.mass)<1.e-12
        assert peak(pair.end.C[pair.end.keys]/(o.integral(before["F"]*o.R)/G)[pair.end.keys]-1)<1.e-11
        initial = np.zeros(6,wide)
    entries = ledger(folder)
    records,comparisons = [],[]
    solver = Equations(o)
    for j in range(start+1,stop+1):
        previous,pair = pair,read(folder/f"step{j:04}.bin",o)
        if reference=="ref":
            step = j
        else:
            step = j-start
        oracle,pending = restore(path/f"step{step:03}.npz",o)
        mid,end = pair.mid.s,pair.end.s
        h = (end.time-old.time)/2
        assert h>0 and mid.time==old.time+h and pair.retry==0
        assert np.array_equal(pair.pending,pending)
        assert np.array_equal(mid.birth,end.birth)
        assert np.isin(pair.end.keys[end.birth[pair.end.keys]==old.time],previous.pending).all() or old.time==0
        # Keep the two free searches intact. Independently solve from the
        # native parent at the actual duration as a second, matched test.
        replay = solver.trial(old,end.time,previous.pending) if j>=101 else None
        start_fields = before
        for k,(base,side) in enumerate(((old,pair.mid),(mid,pair.end))):
            s = side.s
            f = recover(o,s)
            record = dict(run=name,step=j,stage=k,dt=2*h,**stage(o,old,base,before,s,f,mid,h,(k+1)*h,side))
            values = compare(o,s,oracle[k],f,recover(o,oracle[k]))
            separation = s.time-oracle[k].time
            shared = abs(separation)<=4*np.spacing(max(s.time,oracle[k].time))
            comparisons.append(dict(run=name,step=j,stage=k,time=s.time,reference=oracle[k].time,
                                    delta=separation,shared=int(shared),**values))
            assert values["clock"]<1.e-12
            if shared:
                checks(dict(run=name,step=j,stage=k,**values))
            if replay:
                matched = compare(o,s,replay[k],f,recover(o,replay[k]))
                record.update(matched)
            else:
                assert shared
                record.update(values)
            if k:
                increment = entries[j].copy()
                increment[:3] -= initial[:3]
                initial = entries[j]
                record.update(work(o,old,mid,end,start_fields,f,increment))
            records.append(record)
            before = f
            checks(record)
        old = end
        if j%10==0:
            print(name,j,flush=True)
    table(root/(name+f"-{stop}.csv"),records)
    table(root/(name+f"-{stop}-free.csv"),comparisons)
    print(name,stop,len(records),"equilibria passed",flush=True)


if __name__=="__main__":
    native = Plane(samples=root/"rising/stage/geometry0.txt")
    for j in range(1,len(sys.argv),4):
        validate(sys.argv[j],sys.argv[j+1],int(sys.argv[j+2]),int(sys.argv[j+3]),native)
