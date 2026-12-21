"""Reduce stored material-section traces. Position is signed arclength, weights are ds."""
import sys

import numpy as np

from common import (root, prior, read, write, start, wide, Dc, eta, a, b, compression)

levels = (.01,.1,1.)
zones = ("seed","flat","bend","outer")
entrance = .09375
exit_x = .25


def arclength(x,order=32):
    """Signed integral of sqrt(1+y'²) from zero, with explicit limits at both joins."""
    L = exit_x-entrance
    distance = abs(x)
    end = np.clip((distance-entrance)/L,0.,1.)
    q,w = np.polynomial.legendre.leggauss(order)
    t = end[:,None]*(1+q)/2
    slope = (16*.08)*t*t*(1-t)**2
    extra = L*end/2*((np.hypot(1,slope)-1)@w)
    return np.sign(x)*(distance+extra)


def probe(theta):
    """Local resistance in Pa, including radiation, at positive 1 µm/s."""
    v = 1.e-6
    return eta*v+compression*a*np.arcsinh(.5*np.exp((.75+b*np.log(theta*v/Dc))/a))


class Guide:
    def __init__(self):
        rows = read(prior/"data/sections.csv")
        self.x,self.y,self.ds = (np.array([float(r[k]) for r in rows]) for k in ("x_m","y_m","ds_m"))
        self.s = arclength(self.x)
        t = np.clip((abs(self.x)-entrance)/(exit_x-entrance),0.,1.)
        self.angle = np.degrees(np.arctan(16*.08*t**2*(1-t)**2))
        y = np.sign(self.x)*16*.08*(exit_x-entrance)*t**3*(1/3-t/2+t**2/5)
        assert np.max(abs(y-self.y))<1.e-15
        self.ns = len(rows)
        self.keys = np.arange(self.ns)
        assert all(int(r["key"])==k for k,r in enumerate(rows))
        assert np.all(np.diff(self.s)>0) and np.all(self.ds>0)
        assert np.max(abs(self.s-arclength(self.x,64)))<1.e-15
        assert abs(self.ds.sum()-2*arclength(np.array([.375]))[0])<1.e-13
        with np.load(start/"python64.npz") as seed:
            self.seed = seed["ebirth"]==0
        self.edge = .5*self.ds[self.seed].sum()
        assert abs(self.edge-1/12)<1.e-14
        assert np.array_equal(self.seed,abs(self.x)<self.edge)
        self.zone = np.select([self.seed,abs(self.x)<entrance,abs(self.x)<exit_x],zones[:3],zones[3])

    def side(self,sign):
        keys = self.keys[self.x*sign>0]
        return keys[::sign]

    def describe(self):
        return [dict(key=k,x_m=self.x[k],y_m=self.y[k],ds_m=self.ds[k],s_m=self.s[k],
                     tangent_degrees=self.angle[k],region=self.zone[k])
                for k in self.keys]


def open_trace(path):
    with np.load(path/"history.npz") as history:
        return {k:history[k] for k in history.files if k!="masks"}


def origin(path):
    # A section that forms during this observation starts at zero slip and travel.
    with np.load(path/"start.npz") as state:
        return state["eslip"],state["etravel"]


def section_values(g,h,k,selected,reference):
    """Extrema over the current region and ds-integrated friction since the observation began."""
    keys = h["keys"][selected]
    s = {f:h[f][k,selected] for f in ("V","f","theta","slip","travel","C","friction","change")}
    rate = abs(s["V"])
    delta = (s["travel"]-reference[1][keys])/Dc
    slip = s["slip"]-reference[0][keys]
    peak = np.argmax(rate)
    position = keys[np.argmax(delta)]
    speed_key = keys[peak]
    deficit = probe(s["theta"])-s["f"]
    assert np.min(delta)>=0 and np.min(s["C"])>0
    return dict(keys=len(keys),length=g.ds[keys].sum(),phase=max(s["change"]),
                C_min=min(s["C"]),C_max=max(s["C"]),force_min=min(s["f"]),force_max=max(s["f"]),
                deficit_min=min(deficit),deficit_max=max(deficit),
                theta_min=min(s["theta"]),theta_max=max(s["theta"]),
                speed=rate[peak],signed_rate=s["V"][peak],speed_key=speed_key,
                speed_s=g.s[speed_key],negative_rates=np.count_nonzero(s["V"]<0),
                slip_min=min(s["slip"]),slip_max=max(s["slip"]),
                delta_slip_min=min(slip),delta_slip_max=max(slip),travel_total=max(s["travel"]),
                travel_min=min(delta),travel_Dc=max(delta),travel_key=position,
                travel_s=g.s[position],travel_x=g.x[position],friction=g.ds[keys]@s["friction"])


def reach(g,side,travel,level):
    """Stations meeting a descriptive travel level. No interpolation, extrapolation or smoothing."""
    reached = travel[side]>=level
    ids = side[reached]
    misses = np.flatnonzero(~reached)
    connected = side[:misses[0]] if len(misses) else side
    regions = np.flatnonzero(np.diff(np.r_[False,reached,False]))
    row = dict(level=level,count=len(ids),length=g.ds[ids].sum(),prefix=g.ds[connected].sum(),
               islands=len(regions)//2,spans=" ".join(f"{side[i]}-{side[j-1]}"
                         for i,j in regions.reshape(-1,2)))
    for region in zones:
        measure = g.zone[ids]==region
        row[region] = g.ds[ids[measure]].sum()
        row["prefix_"+region] = g.ds[connected[g.zone[connected]==region]].sum()
    for tag,pick in (("last",ids),("front",connected)):
        row[tag+"_key"] = pick[-1] if len(pick) else -1
        row[tag+"_x"] = g.x[pick[-1]] if len(pick) else 0.
        row[tag+"_s"] = g.s[pick[-1]] if len(pick) else 0.
        row[tag+"_next_s"] = g.s[side[len(pick)]] if len(pick)<len(side) and tag=="front" else ""
    return row


def reduce_interval(g,path,reference):
    h = open_trace(path)
    keys = h["keys"]
    assert np.array_equal(h["birth"][-1]==0,g.seed[keys])
    summaries,probes = [],[]
    for k,time in enumerate(h["time"]):
        live = h["C"][k]>0
        assert np.array_equal(live,h["theta"][k]>0)
        assert np.array_equal(live,np.isfinite(h["birth"][k]))
        travel = np.zeros(len(g.keys),wide)
        travel[keys] = (h["travel"][k]-reference[1][keys])/Dc
        for sign in (-1,1):
            side = g.side(sign)
            labels = dict(time=time,stage=k%2,step=k//2+1,sign=sign)
            for region in zones:
                selected = live & (g.x[keys]*sign>0) & (g.zone[keys]==region)
                if selected.any():
                    values = section_values(g,h,k,selected,reference)
                    summaries.append(dict(**labels,region=region,**values))
            for level in levels:
                probes.append(dict(**labels,**reach(g,side,travel,level)))
    write(path/"regions.csv.gz",summaries)
    write(path/"levels.csv.gz",probes)
    end = [q for q in summaries if q["time"]==time and q["sign"]==1]
    print(path.parent.name,path.name,"%8.6f"%(time*1.e6),
          "peak travel / Dc",*(str(r["region"])+" %.8g"%r["travel_Dc"] for r in end),
          "bend mm",*("%.6g"%(1000*r["bend"]) for r in probes[-3:]),flush=True)


def folder(label,i):
    return root/("native/"+label[1:]+f"{i:02}" if label.startswith("@") else label+f"/{i:02}")


if __name__=="__main__":
    labels,first,last,*source = sys.argv[1:]
    g = Guide()
    for label in labels.split(","):
        reference = origin(folder(source[0] if source else label,1))
        for index in range(int(first),int(last)+1):
            reduce_interval(g,folder(label,index),reference)
