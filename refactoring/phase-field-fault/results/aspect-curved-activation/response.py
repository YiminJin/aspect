"""Reconstruct stage rows, key-level traces and the temporal identity on retained pairs."""
import sys
import numpy as np

from activation_plane import ActivationPlane
from windows import root, seed, keys, tips, read, wide, validate
from evolution import restore, gate, Equations
from check_entry import table, work, recover, stage, compare, checks, ledger
from plane import G, magnitude, peak


class Contributions:
    """Compute the nine normalized drives per key in both tip cells and every face neighbor."""
    def __init__(self,o,permitted):
        tip_cells = np.array(tips)//9
        cells = np.unique(tip_cells[:,None]+np.array([0,-36,-1,1,36]))
        mask = np.isin(o.cell,cells)
        self.ids = np.flatnonzero(mask)
        self.rows = (9*cells[:,None]+np.arange(9)).ravel()
        self.station = o.station[mask]
        self.section = np.searchsorted(cells,o.cell[mask])*o.ns+self.station
        self.number = len(cells)*o.ns
        self.factors = (o.N.data.reshape(-1,9)[mask]*o.w[self.ids,None]/(2*G*o.mass[0])).astype(float)
        self.o = o
        self.permitted = permitted
        self.tip_indices = np.searchsorted(self.rows,tips)

    def evaluate(self,s,mid,f,record):
        o = self.o
        i = self.ids
        d = (o.N@s.d)[i]
        Hprime = magnitude*(1+3*d)/(1-d)**3
        tau = f["tau"][i]
        scale = o.R[i]/(1+f["H"][i])
        def by_key(val):
            data = self.factors*np.asarray(Hprime*val,float)[:,None]
            sums = np.array([np.bincount(self.section,x,minlength=self.number) for x in data.T])
            return sums.reshape(9,-1,o.ns).transpose(1,0,2).reshape(-1,o.ns)
        drive = by_key(tau**2)
        # Signed change in residual if this endpoint's force were replaced
        # by its midpoint value, holding displacement and phase fixed.
        delta = scale*(s.f-mid.f)[self.station]
        change = -by_key(delta*(2*tau+delta))
        r = self.rows
        margin = f["phase"][r]/o.mass[r]
        surface = f["surface"][r]/o.mass[r]
        defect = peak(surface-drive.sum(1)-margin)
        assert defect<1.e-12
        blocked = np.flatnonzero(~o.eligible(s.theta>0)[r])
        assert len(blocked)>0 and min(margin[blocked])>0
        worst = blocked[np.argmin(margin[blocked])]
        impacts = change[:,self.permitted]
        # Evaluate a second diagnostic with an absolute 822 Pa perturbation
        # of either sign applied only on positive newborn sections.
        budget = np.isin(self.station,self.permitted[s.theta[self.permitted]>0])*822*scale
        envelope = by_key(budget*(2*abs(tau)+budget)).sum(1)
        record.update(near_row=r[worst],near=margin[worst],decomposition=defect,
                      near_change=peak(impacts[blocked].sum(1)),
                      near_envelope=peak(envelope[blocked]),
                      near_after=min(margin[blocked]+impacts[blocked].sum(1)),
                      near_fraction=peak(envelope[blocked]/margin[blocked]))
        for idx,j in zip(self.tip_indices,tips):
            record[f"r{j}"] = margin[idx]
            record[f"d{j}"] = s.d[j]
            record[f"swap{j}"] = impacts[idx].sum()
            record[f"budget{j}"] = envelope[idx]
            record[f"drive{j}"] = drive[idx].sum()
        # Archive contributions to all four rows and the least stable
        # adjacent blocked row. Full neighborhoods remain reproducible.
        keep = np.r_[self.tip_indices,worst]
        return drive[keep][:,self.permitted],impacts[keep]


def moments(o,f):
    return o.integral(f["F"]*o.R)/G,o.integral(f["F"]*f["Z"])


def audit(o,name,source,pairs,initial,permission,records_path,log=None,initial_work=None):
    origin = old = initial
    before = recover(o,old)
    foot = np.flatnonzero(old.theta)[-1]
    permitted = np.flatnonzero(o.meet[np.array([3689,4086])//9].sum(axis=0).A1>0)
    assert not old.theta[permitted].any()
    if o.ns==2372:
        assert np.array_equal(permitted,keys)
    local = Contributions(o,permitted)
    native = source=="as"
    solver = Equations(o)
    records,saved,forces,changes = [],[],[],[]
    allow = permission
    for j,pair,grant,observation in pairs:
        mid,end,rm,re = pair
        h = (end.time-old.time)/2
        assert h>0 and mid.time==old.time+h and np.array_equal(mid.birth,end.birth)
        added = np.flatnonzero((mid.theta>0)&(old.theta==0))
        assert np.isin(added,allow).all()
        if len(added):
            assert np.array_equal(allow,permitted)
            assert np.all(mid.birth[added]==old.time)
        if len(grant):
            assert np.array_equal(grant,permitted) and not len(allow)
        trial = solver.trial(old,end.time,allow) if native else None
        start = before
        Cn,Dn = moments(o,start)
        for k,(previous,s) in enumerate(((old,mid),(mid,end))):
            side = (observation.mid,observation.end)[k] if native else None
            f = recover(o,s)
            metrics = stage(o,old,previous,before,s,f,mid,h,(k+1)*h,side)
            assert metrics["minimum"]>=0
            if native:
                match = compare(o,s,trial[k],f,recover(o,trial[k]))
                assert not match["mask_difference"]
                metrics.update(match)
            else:
                metrics["phase"] = peak(((rm,re)[k]-f["phase"])/o.mass)
            if k:
                increment = None
                if native:
                    increment = log[j].copy()
                    increment[:3] -= initial_work[:3]
                    initial_work = log[j]
                metrics.update(work(o,old,mid,end,start,f,increment))
            checks(metrics)
            new = (s.theta>0)&(origin.theta==0)
            active = np.flatnonzero(new)
            if len(active):
                assert np.all(s.birth[new]==s.birth[active[0]])
            C,D = moments(o,f)
            Cf = C*s.f
            stats = dict(run=name,source=source,step=j,stage=k,time=s.time,dt=2*h,grant=len(grant),
                         births=len(active),width=o.ds@new,foot=o.rays.foot[foot],
                         established=s.slip[foot]-origin.slip[foot],speed_all=peak(s.V),
                         peak_key=active[np.argmax(abs(s.V[new]))] if len(active) else -1,
                         new_rate=peak(s.V[new]),new_f=peak(s.f[new]),new_U=peak(s.slip[new]),
                         new_travel=peak(s.travel[new]),new_age=peak(s.theta[new]-1),
                         new_increment=peak(2*h*mid.V[new]),**metrics)
            if k:
                # The incoming moment is exactly zero for unformed candidates.
                old_product = Cn*old.f
                curvature = D-2*Dm+Dn
                diff = Cf-2*Cm*mid.f+old_product-curvature
                denom = abs(D)+2*abs(Dm)+abs(Dn)+abs(Cf)+2*abs(Cm*mid.f)+abs(old_product)
                stats["temporal"] = peak(diff[denom>0]/denom[denom>0])
                stats["slip_identity"] = peak(end.slip-2*mid.slip+old.slip)
                assert stats["temporal"]<1.e-11 and stats["slip_identity"]<1.e-15
            else:
                Cm,Dm = C,D
            drive,change = local.evaluate(s,mid,f,stats)
            records.append(stats)
            saved.append(np.array([x[permitted] for x in (C,D,Cf,s.slip,s.f,s.V,s.theta,s.travel)],float))
            forces.append(drive)
            changes.append(change)
            before = f
        old,allow = end,grant
    assert not len(allow)
    path = records_path/(source+"-"+name)
    table(path.with_suffix(".csv"),records)
    np.savez_compressed(path,keys=permitted,trace=saved,drive=forces,swap=changes)
    print(source,name,len(records),"stages",len(active),"born",stats["new_rate"],stats["new_f"],flush=True)


def audit_path(o,source,name,output):
    if source=="as":
        folder = root/"native"/name/"stage"
        first = 100 if name.removeprefix("mpi")[0] in "uv" else 102
        validate(o,first)
        assert np.array_equal(np.fromfile(folder/"restored.bin",wide),
                              np.fromfile(seed/f"step{first:04}.bin",wide))
        begin = read(folder/"restored.bin",o)
        log = ledger(folder)

        def pairs():
            for j in sorted(log):
                item = read(folder/f"step{j:04}.bin",o)
                assert item.retry==0
                assert len(item.pending)==0 or np.array_equal(item.ties,[3689,4086])
                yield j,(item.mid.s,item.end.s,item.mid.rows,item.end.rows),item.pending,item

        audit(o,name,source,pairs(),begin.end.s,begin.pending,output,log,ledger(seed)[first])
    else:
        folder = root/"fe"/name
        first = 100 if name in ("fresh","strike","normal") else 0
        start = folder/("step100.npz" if first else "start.npz")
        pair,permission = restore(start,o)
        def pairs():
            for j,file in enumerate(sorted(folder.glob("step*.npz"))[first:],first+1):
                candidate,grant = restore(file,o)
                if len(grant):
                    old = restore(folder/f"step{j-1:03}.npz" if j>1 else start,o)[0][1]
                    high = restore(folder/f"high{j:03}.npz",o)[0]
                    rejected = restore(folder/f"rejected{j:03}.npz",o)[0]
                    live = old.theta>0
                    mid = gate(o,live,candidate[2])[0]
                    lo,lower = gate(o,live,candidate[3])
                    hi,upper = gate(o,live,high[3])
                    width = (high[1].time-candidate[1].time)/(rejected[1].time-old.time)
                    assert mid>0 and 0<=lo<2.e-9 and hi<0 and 0<width<2.e-6
                    assert np.array_equal(np.intersect1d(lower,upper),[3689,4086])
                    assert gate(o,live,rejected[3])[0]<0
                    table(output/(source+"-"+name+".grant"),
                          [dict(run=name,step=j,mid=mid,low=lo,high=hi,width=width,time=candidate[1].time,
                                original=old.time,proposal=rejected[1].time,permission=len(grant))])
                yield j,candidate,grant,None
        audit(o,name,source,pairs(),pair[1],permission,output)


if __name__=="__main__":
    folder = root/"audit"
    folder.mkdir(exist_ok=True)
    common = None
    for name in sys.argv[2:]:
        if name in ("normal","strike"):
            domain = ActivationPlane(8 if name=="strike" else 6,8 if name=="normal" else 6)
        else:
            if common is None:
                common = ActivationPlane()
            domain = common
        audit_path(domain,sys.argv[1],name,folder)
