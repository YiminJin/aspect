"""Observe each half of an actual FE trajectory. All output quantities are SI."""
import argparse
from pathlib import Path

import numpy as np

from hold_fe import corner, data, root, read, trace, write, wide
from phase_samples import Stations, phases, store_phase, nominal_grid
from front import front, arclength, ell, entrance, levels, marker_phase

marks = (1.5,2.,2.25,2.5)
thresholds = (1.e-8,1.e-7,1.e-6)


class Origins:
    """Reference states at 5.75 and 8 microseconds. Later births have zero prehistory."""
    def __init__(self, location, label):
        if label in ("coarse","fine","native"):
            self.grid = Stations(36,*nominal_grid())
            if label=="native":
                start = data/"blocks/@coarse/01/start.npz"
                stop = ledger = location/"native/ramp45"
            else:
                start = data/("start/python32.npz" if label=="coarse" else "start/python64.npz")
                stop = data/"states"/label/"45"
                ledger = data/"blocks"/label/"45"
        else:
            with np.load(location/label/"grid.npz") as grid:
                nx = round((grid["d"].size/6)**.5)
                self.grid = Stations(nx,grid["x"],grid["ds"])
            start = location/label/"04/end.npz"
            stop = ledger = location/label/"09"
        with np.load(start) as f:
            assert f["etime"]==5.75e-6
            self.early = f["etravel"]
        with np.load(stop/"end.npz") as f, np.load(ledger/"ledger.npz") as account:
            assert f["etime"]==corner and f["eshear"]==82.e6
            self.end = {name:f["e"+name] for name in ("slip","travel","V","theta","f","birth","d")}
            self.end["friction"],self.end["radiation"] = account["areas"]
            self.end["time"],self.end["stage"] = corner,1
            self.phase = self.grid.phase(self.end["d"])
            self.seed = self.end["birth"]==0
            edge = self.grid.ds@self.seed/2
            assert np.array_equal(self.seed,abs(self.grid.x)<edge)
            self.seed_edge = edge
        assert np.all(self.end["travel"]>=self.early)

    def values(self, s):
        extra = dict(since575=s["travel"]-self.early,phase=self.grid.phase(s["d"]))
        for field in ("slip","travel","friction","radiation"):
            extra["fresh_"+field] = s[field]-self.end[field]
        extra["fresh_phase"] = extra["phase"]-self.phase
        for key in ("fresh_travel","fresh_friction","fresh_radiation","since575"):
            assert min(extra[key])>=0,key
        assert min(extra["fresh_phase"])>=-1.e-16
        assert np.max(abs(extra["fresh_slip"])-extra["fresh_travel"])<1.e-16
        after = s["birth"]>=corner
        assert np.all(self.end["theta"][after]==0)
        return dict(**s,**extra)


def samples(folder,grid):
    """Restore the archived live sets without extrapolating to unformed sections."""
    if not (folder/"phase.npz").is_file():
        store_phase(folder)
    h = trace(folder)
    keys = h["keys"]
    for j,(t,d) in enumerate(zip(h["time"],phases(folder),strict=True)):
        s = dict(time=t,stage=j%2,d=d)
        for name in ("slip","travel","V","theta","f","birth","friction","radiation"):
            value = np.full(grid.x.shape,np.inf if name=="birth" else 0,dtype=wide)
            value[keys] = h[name][j]
            s[name] = value
        assert np.array_equal(h["C"][j]>0,s["theta"][keys]>0)
        yield s


def distance(grid,side,passed):
    """Outermost sample, connected prefix and actual quadrature measure are distinct."""
    order = grid.sides[side]
    hit = np.flatnonzero(passed[order])
    misses = np.flatnonzero(~passed[order])
    n = int(misses[0]) if len(misses) else len(order)
    final = int(hit[-1]) if len(hit) else -1
    keys = order[hit]
    result = dict(count=len(keys),length=sum(grid.ds[keys]),prefix=sum(grid.ds[order[:n]]),
                  islands=np.count_nonzero(np.diff(np.r_[-2,hit])>1),
                  bend=np.sum(grid.ds[keys[abs(grid.x[keys])>entrance]]))
    for key,i in (("last",final),("next",final+1),("connected",n-1),("first_miss",n)):
        j = order[i] if 0<=i<len(order) else -1
        result[key+"_key"] = j
        result[key+"_x"] = abs(grid.x[j]) if j!=-1 else 0.
        result[key+"_s"] = abs(grid.s[j]) if j!=-1 else 0.
    return result


def marker(grid,side,position,q,extent):
    inner,outer,w = grid.locate(side,position)
    xi = position*ell
    phase_ok = extent>=xi
    incident = marker_phase(q["d"],grid.nx,side,position)
    for linear in (0,1):
        # As in 20B, the phase test is made at the physical marker even
        # when the mechanical sample comes from the first outward station.
        point = {}
        for name in ("slip","travel","V","f","theta","since575","fresh_slip",
                     "fresh_travel","fresh_phase","fresh_friction"):
            u = q[name]
            point[name] = u[outer] if not linear else (1-w)*u[inner]+w*u[outer]
        signed,travel = point["slip"]>=1.e-8,point["travel"]>=1.e-6
        yield dict(x_over_ell=position,x=xi,s=float(arclength(xi)),linear=linear,
                   inner=inner,outer=outer,outward_s=abs(grid.s[outer]),trace=int(phase_ok),
                   incident=incident,strict=int(phase_ok and incident>=.020 and signed and travel),
                   signed=int(signed),passed=int(travel),joint=int(phase_ok and signed and travel),
                   **point)


def by_birth(origin,q,bend,base,joint):
    """Keep the work and motion of sections already present at the stop distinct."""
    grid = origin.grid
    live = bend[q["theta"][bend]>0]
    present = origin.end["theta"][live]>0
    assert np.array_equal(present,q["birth"][live]<corner)
    for label,mask in (("existing",present),("later",~present)):
        keys = live[mask]
        ds = grid.ds[keys]
        s = abs(grid.s[keys])
        signed = q["fresh_slip"][keys]
        travel = q["fresh_travel"][keys]
        row = dict(**base,birth=label,stations=len(keys),support=sum(ds),
                   signed_area=ds@signed,travel_area=ds@travel,
                   max_slip=max(signed,default=0.),min_slip=min(signed,default=0.),
                   speed=max(abs(q["V"][keys]),default=0.),
                   friction=ds@q["fresh_friction"][keys],
                   radiation=ds@q["fresh_radiation"][keys])
        # Observe actual overlap. At early times the sliding sections
        # born during the hold can all be ahead of the phase front.
        passing = keys[joint[keys]]
        if label=="later":
            assert np.array_equal(q["slip"][keys],signed)
            assert np.array_equal(q["travel"][keys],travel)
        row.update(joint_count=len(passing),joint_length=sum(grid.ds[passing]),
                   joint_work=grid.ds[passing]@q["fresh_friction"][passing])
        if len(passing):
            assert min(q["phase"][passing])>=.020
            row.update(first_key=passing[0],first_s=abs(grid.s[passing[0]]),
                       last_key=passing[-1],last_s=abs(grid.s[passing[-1]]),
                       joint_min=min(q["fresh_slip"][passing]),joint_max=max(q["fresh_slip"][passing]),
                       joint_phase=min(q["phase"][passing]))
        for level in thresholds:
            name = str(round(1.e9*level))
            row["signed"+name] = sum(ds[signed>=level])
            row["signed_work"+name] = ds[signed>=level]@q["fresh_friction"][keys[signed>=level]]
            row["travel"+name] = sum(ds[travel>=level])
            row["last"+name] = max(s[travel>=level],default=0.)
        yield row


def observations(origin, states):
    grid = origin.grid
    curve,measures,points,groups = [],[],[],[]
    old = origin.end
    for s in states:
        assert np.all(s["d"]>=old["d"]) and np.all(s["travel"]>=old["travel"])
        assert np.all(s["friction"]>=old["friction"])
        q = origin.values(s)
        for side in (-1,1):
            base = dict(side=side,time=s["time"],stage=s["stage"])
            x,along,across = front(s["d"],grid.nx,side)
            ids = grid.sides[side]
            bend = ids[abs(grid.x[ids])>entrance]
            i = bend[abs(q["V"][bend]).argmax()]
            row = dict(**base,seed=origin.seed_edge,speed_key=i,bend_V=q["V"][i],
                       bend_slip=max(q["fresh_slip"][bend]),bend_travel=max(q["fresh_travel"][bend]),
                       bend_friction=grid.ds[bend]@q["fresh_friction"][bend],
                       bend_phase=max(q["fresh_phase"][bend]),entrance=entrance)
            for level,distance_x,distance_s,radius in zip(levels,x,along,across):
                key = str(round(level*1.e4))
                row.update({"x"+key:distance_x,"s"+key:distance_s,"r"+key:radius})
            curve.append(row)
            joint = (abs(grid.x)<=x[-1]) & (s["slip"]>=1.e-8) & (s["travel"]>=1.e-6)
            groups.extend(by_birth(origin,q,bend,base,joint))
            assert abs(sum(g["friction"] for g in groups[-2:])-row["bend_friction"])<1.e-12
            for key in ("since575","fresh_travel","travel"):
                for limit in thresholds:
                    measures.append(dict(**base,criterion=key,level=limit,
                                         **distance(grid,side,q[key]>=limit)))
            measures.append(dict(**base,criterion="joint",level=.02,**distance(grid,side,joint)))
            for position in marks:
                for m in marker(grid,side,position,q,x[-1]):
                    points.append(dict(**base,**m))
        old = s
    return curve,measures,points,groups


def reduce_path(label,location,blocks,output):
    origin = Origins(location,label)
    def view():
        yield origin.end
        previous = origin.end
        for name in blocks:
            folder = location/name
            with np.load(folder/"start.npz") as start:
                assert float(start["etime"])==previous["time"]
                for key in ("d","slip","travel","theta","birth","V","f"):
                    assert np.array_equal(start["e"+key],previous[key]),(key,name)
            for s in samples(folder,origin.grid):
                yield s
                previous = s
    output.mkdir(parents=True,exist_ok=True)
    for table,rows in zip(("curve","reach","markers","birth"),observations(origin,view()),strict=True):
        write(output/(table+".csv.gz"),rows)
    for row in read(output/"curve.csv.gz")[-2:]:
        print(output.name,*[row[k] for k in ("time","side","s200","r200","bend_V","bend_slip")])


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("origin")
    p.add_argument("label")
    p.add_argument("blocks",nargs="*")
    a = p.parse_args()
    reduce_path(a.origin,root,a.blocks,root/"measure"/a.label)
