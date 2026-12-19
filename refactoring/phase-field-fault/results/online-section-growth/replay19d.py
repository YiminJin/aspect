"""Read-only native replays and negative controls before any new trajectory."""
import hashlib
from pathlib import Path
import numpy as np
from sections19d import Bulk, Layout, Registry, inputs, here, prior, G
from screen19d import screen, tie
from auditor19d import FullSearch
from chart import save, table, peak, columns, loading, ell, density
from steering import archive
from balance19c import recover
from summary19 import chain

root = here.parents[3]
steering_root = root/"build-19c-de4621cb7"
flat_root = root/"build-19b2-6d0726bff"
references = dict(rise=archive.archive/"work/3_p_0",
                  flat=flat_root/"work/3_f_0_split",
                  plus=steering_root/"work/3_p_0@+2")
data = here/"data"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_inputs():
    results = []
    for label,folder in references.items():
        if label=="plus":
            r, = [r for r in table(prior/"data/native.csv") if r["name"]==folder.name]
            sums = dict(native=chain(sorted(folder.glob("step*.npz"))),
                        initial=digest(folder/"start.npz"),audit=digest(folder/"audit.csv"),
                        brackets=chain(sorted(folder.glob("high*.npz"))),
                        manifest=digest(steering_root/"manifests"/(folder.name+".json")))
            assert r["parent"]==digest(references["rise"]/"step0270.npz")
        else:
            r, = [r for r in table(prior/"data/parents.csv") if r["name"]==folder.name]
            sums = archive.hashes(folder)
        assert all(r[k]==value for k,value in sums.items()),(label,sums)
        results.append(dict(label=label,native=sums["native"],initial=sums["initial"],
                            brackets=sums["brackets"],events=digest(folder/"events.csv"),
                            audit=digest(folder/"audit.csv")))
    save(data/"inputs.csv",results)


def geometry(bulk,full):
    o = full.o
    assert np.array_equal(o.base,bulk.base)
    assert np.array_equal(o.mass,bulk.mass)
    for a,b in ((o.K,bulk.K),(o.surface,bulk.surface)):
        assert not (a-b).nnz
    assert np.array_equal(full.solver.modes.action,bulk.action)
    assert not any(hasattr(bulk,k) for k in ("ds","B","station","weights","R","metric"))
    registry = Registry(bulk)
    registry.prepare(bulk.initial,np.zeros_like(bulk.initial))
    try:
        registry.get(0)
    except LookupError:
        pass
    else:
        raise AssertionError("unguarded future normal")
    # A separate exhaustive *test* of construction. Visit one column at
    # a time, without exporting these objects to any history.
    probes = np.random.default_rng(19)
    results = []
    for j in range(bulk.nx):
        isolated = Registry(bulk)
        isolated.expose([j],"test")
        g = isolated.get(j)
        labels,q = g.labels,g.points
        assert np.array_equal(g.ds,o.ds[labels])
        assert np.array_equal(g.weights,o.weights[:,labels])
        assert np.array_equal(g.R,o.R[q]) and not (g.B-o.B[q]).nnz
        left,right = bulk.x.edges[j:j+2]
        length = bulk.chart.arc(right)-bulk.chart.arc(left)
        assert abs(sum(bulk.x.w[labels])-(right-left))<1.e-15
        assert abs(sum(g.ds)-length)<1.e-13
        a = probes.normal(size=g.weights.shape)*.001
        f = probes.normal(size=len(labels))*1.e7
        line = g.ds@(f*np.sum(g.weights*a,axis=0))
        area = bulk.w[q]@(a.ravel()*np.tile(f,len(bulk.y.x))*g.R)
        assert abs(line-area)<1.e-11
        bad = bulk.w[q]@(a.ravel()*np.tile(f,len(bulk.y.x))*np.sqrt(g.R))
        results.append(dict(column=j,count=len(labels),first=labels[0],last=labels[-1],
                            J_min=1/np.sqrt(g.R.max()),length=length,length_error=abs(g.ds.sum()-length),
                            work=line,transpose=abs(line-area),wrong_return=abs(bad-line)))
    assert max(r["wrong_return"] for r in results)>1.e-5
    assert sum(r["count"] for r in results)==o.ns
    save(data/"geometry.csv",results)


def replay(label):
    spec = inputs("3_p_0",2 if label=="plus" else 0)
    bulk = Bulk(spec)
    auditor = FullSearch(spec)
    if label=="rise":
        geometry(bulk,auditor)
    registry = Registry(bulk)
    folder = references[label]
    events = table(folder/"events.csv")
    knots = {int(r["step"]) for r in events}
    checks = []
    rejected = []
    for path in sorted(folder.glob("step*.npz")):
        step = int(path.stem[4:])
        mid,end = loading.read(path)
        if end.time>40.e-6+1.e-16:
            break
        registry.attempt = step
        stages = [("mid",mid),("end",end)]
        if step in knots:
            stages.append(("high",loading.read(folder/f"high{step}.npz")[1]))
        if label=="plus" and step not in knots:
            continue
        for stage,s in stages:
            active = columns(s.d,bulk)
            registry.prepare(active,np.zeros_like(active))
            P = spec.amplitude(s.time)
            face = bulk.variation(s.d)
            result = screen(registry,active,s.u,s.d,s.shear,P,s.time,stage,face)
            auditor.check(result)
            registry.retain(active,np.zeros_like(active),"discard")
            if stage=="end":
                low = result
            if step not in knots:
                continue
            layout = Layout(registry,active)
            indices = layout.labels
            full = auditor.o
            q = np.isin(full.station,indices)
            Z = s.shear/G*layout.metric.cos2+P/G*layout.modes.projected+layout.B@s.u
            fields = recover(auditor.solver,s)
            err = peak(G*(Z-fields["Z"][q]))
            assert err<1.e-4
            A = fields["A"][q]
            slip = layout.integral(A)
            assert peak(slip-s.slip[indices])<1.e-15
            line = layout.ds@(s.f[indices]*slip)
            area = layout.w@(s.f[indices][layout.station]*layout.R*A)
            assert abs(line-area)<1.e-9
            assert np.array_equal(np.isfinite(s.birth),active[full.x.cell])
            if stage=="high":
                a,b = low.rows/bulk.mass,result.rows/bulk.mass
                mask = bulk.allowed
                selected = np.flatnonzero(mask & (a<=min(a[mask])+tie)&(b<=min(b[mask])+tie))
                actual = [r for r in events if int(r["step"])==step]
                assert set(selected)=={int(r["row"]) for r in actual}
                assert min(a[mask])>=0 and min(b[mask])<0
                with np.load(path) as saved:
                    assert set(np.flatnonzero(saved["next_release"]))==set(bulk.column_of[selected])
                outgoing = loading.read(folder/f"step{step+1:04d}.npz")[0]
                born = (outgoing.theta>0)&(end.theta==0)
                assert np.array_equal(born,np.isin(full.x.cell,bulk.column_of[selected]))
                assert np.all(outgoing.birth[born]==end.time)
                for i in selected:
                    checks.append(dict(path=label,step=step,us=end.time*1.e6,row=i,
                                       column=bulk.column_of[i],low=a[i],high=b[i],
                                       born_labels=born.sum(),stress_Pa=err,work=abs(line-area)))
                if not rejected:
                    i = selected[np.argmin(b[selected])]
                    # Remove the common-face term from the nonzero phase
                    # gradient at the first crossing, leaving the other terms.
                    jump,flux,w,penalty = bulk.faces[0]
                    contribution = -2*density*ell**2*(jump.T@(w*(flux@s.d)))
                    wrong = b[i]-contribution[i]/bulk.mass[i]
                    assert wrong>0>b[i]
                    left_out = selected[bulk.column_of[selected]!=bulk.column_of[i]]
                    assert len(left_out)<len(selected)
                    rejected.append(dict(path=label,step=step,row=i,high=b[i],no_flux=wrong,
                                         tied=len(selected),after_omission=len(left_out)))
    return auditor.results,checks,rejected


if __name__=="__main__":
    verify_inputs()
    rows,events,negative = replay("rise")
    accepted = [r for r in rows if r["stage"]!="high"]
    assert len(accepted)==738
    print("Neutral",len(accepted),*(min(r[k] for r in accepted)
                                  for k in ("L","beyond","outside")),flush=True)
    for k,v in zip(("L","beyond","outside"),(-.02309,.03201,.02954)):
        assert abs(min(r[k] for r in accepted)-v)<1.e-5
    signed,other,extra = replay("plus")
    save(data/"replay.csv",rows)
    save(data/"asymmetric.csv",signed)
    save(data/"reference_events.csv",events+other)
    save(data/"omissions.csv",negative+extra)
    print("Event rows",len(events),len(other),negative+extra)
