"""Ownership, tangent and path controls on the C++ exports."""
from pathlib import Path
import sys
from dataclasses import replace
import numpy as np
from cases import Trial, costs, suite, table
from geometry import Band, normal, L, B, panels
from compare import read, peak, describe, rel
from reference_path import C, F, Integration, profile, material


def partition(root):
    directory = root/"mpi"
    timing = costs(directory)
    results,fd = [],[]
    for t in suite("mpi"):
        baseline = replace(t,flip=0)
        one = read(root/"spatial",baseline)
        two = read(directory,t)
        cuts,labels,rows,steps = two
        for a,b in zip(one[:2],two[:2]):
            assert np.array_equal(a[:,:,:2],b[:,:,:2])
        assert np.array_equal(cuts[:,:,2],one[0][:,:,2])
        delta = peak(rows-one[2])
        # Compare ordered states at every ID. Work diagnostics include
        # intentionally damaged controls, so compare work separately.
        state = max(peak(a-b) for a,b in zip(one[:2],two[:2]))
        assert delta<1.e-15 and state<1.e-8 and timing[t.name]["split"]>0
        s,x = cuts[0,:,1],labels[0,:,1]
        band = t.band
        ray,cells,_,dr = normal(band,x)
        assert np.allclose(np.bincount(ray,dr),2*B,atol=1.e-14,rtol=0.)
        upper = cells>=band.n*band.ny//2
        crossing = np.bincount(ray,upper)*np.bincount(ray,~upper)>0
        left = np.maximum(0,np.searchsorted(x,s)-1)
        right = np.minimum(len(x)-1,np.searchsorted(x,s))
        foot = lambda a:np.floor((band.origin+np.outer(a,band.frame[0]))*band.n).astype(int)
        different = np.any(foot(x[left])!=foot(x[right]),axis=1) if t.stations else np.zeros(len(s),bool)
        results.append(dict(case=t.name,**timing[t.name],split_labels=sum(crossing),
                            pairs_across_cells=sum(different),
                            across_midplane=sum((x[left]<0)&(x[right]>0)) if t.stations else 0,
                            rows=delta,states=state,work_difference=peak(steps[:,4]-one[-1][:,4]),
                            **describe(steps)))
        for ranks,folder,name in [(2,directory,t.name),(1,root/"spatial",baseline.name)]:
            if ranks==1 and t.flip:
                continue
            data = np.loadtxt(folder/(name+".fd"))
            for step,kind,eps,scale,err,frozen,missing in data:
                fd.append(dict(case=t.name,ranks=ranks,block=step,kind=["f","band","full"][int(kind)],
                               eps=eps,scale=scale,absolute=err,relative=err/scale,
                               drop_age=frozen/scale,omit_band=missing/scale))
                if eps==1.e-6:
                    assert err/scale<1.e-7 and frozen>100*err and missing>100*err
    for t in suite("cross"):
        one = read(root/"upper",t)
        two = read(root/"cross",t)
        assert peak(one[2]-two[2])<1.e-15
        # A change of direction must preserve both the residual and the
        # accepted physical history at all locations.
        baseline = read(root/"spatial",t)
        for a,b in zip(one[:2],baseline[:2]):
            assert np.array_equal(a[:,:,:6],b[:,:,:6])
        assert np.array_equal(one[2][:,:2],baseline[2][:,:2])
        for ranks,group in enumerate(("upper","cross"),1):
            data = np.loadtxt(root/group/(t.name+".fd"))
            for step,kind,eps,scale,err,frozen,missing in data:
                if kind!=3:
                    continue
                fd.append(dict(case=t.name,ranks=ranks,block=step,kind="opposite_slab",
                               eps=eps,scale=scale,absolute=err,relative=err/scale,
                               drop_age=frozen/scale,omit_band=missing/scale))
                if eps==1.e-6:
                    assert scale>0 and err/scale<1.e-7
    table(root/"measure/mpi.csv",results)
    table(root/"measure/fd.csv",fd)


def convergence(root):
    rows,misses = [],[]
    for count in (0,128):
        def load(k):
            case = Trial(Band(16,30),"front",stations=count,sub=k)
            return read(root/("spatial" if k==1 else "time"),case)
        cuts,labels,_,steps = load(256)
        for k in (1,4,8,32,128):
            c,l,_,log = load(k)
            r = log[:,1,None]*log[:,2:4]/1.e-6
            for j in np.flatnonzero((r[:,0]>.25)!=(r[:,1]>.25)):
                misses.append(dict(sub=k,offset=count,step=j+1,dt=log[j,1],rV=r[j,0],rW=r[j,1]))
            # Compare endpoints only. Midpoints differ when dt changes.
            rows.append(dict(sub=k,offset=count,slip=peak(l[:,:,6]-labels[:,:,6]),
                             travel=peak(l[:,:,7]-labels[:,:,7]),theta=peak(l[:,:,4]-labels[:,:,4]),
                             cut_slip=peak(c[:,:,8]-cuts[:,:,8]),end_force=peak(c[:,:,8]-cuts[:,:,8])/C,
                             work=peak(log[:,4].cumsum()[k-1::k]-steps[:,4].cumsum()[255::256]),
                             storage=peak(log[k-1::k,9]-steps[255::256,9])))
    table(root/"measure/time.csv",rows)
    table(root/"measure/monitor.csv",misses)


def probes(root):
    # Fixed physical probes common to every discretization. Compare exact
    # normal projection to Q2, carrying a passive material state at each s.
    s,ds = panels(np.linspace(-L,L,38),6)
    sub = 128
    def passive(g):
        values = [a for a in material(s,g,np.zeros_like(g),sub) if a["save"]]
        return {k:np.stack([a[k] for a in values]) for k in ("theta","slip","travel","v","f","T","d")}

    results,fields,measures = [],[],[]
    for field in ("front","smooth","affine"):
        exact = F*2*B*profile(s,field)
        continuum = passive(exact)
        for n in (16,32,64):
            band = Band(n,30)
            grid = Integration(band,field,s,ds)
            projected = passive(grid.g)
            errors = {k:peak(a-continuum[k]) for k,a in projected.items()}
            fields.append(dict(field=field,n=n,g=peak(grid.g-exact),rel_g=rel(grid.g,exact),**errors))
            if field=="affine":
                assert fields[-1]["g"]<1.e-14
            if n!=16 or field!="front":
                continue

            trials = [("time",Trial(band,field,stations=c,sub=sub)) for c in (0,128)]
            trials += [("labels",t) for t in suite("labels")]
            trials += [("extra",t) for t in suite("extra") if t.sub==sub]
            trials += [("bounded",t) for t in suite("bounded") if t.sub==sub]
            # Diagnostic interpolation only. These reconstructed quantities
            # never drive an update or contribute work.
            traces = dict(s=s,exact_g=exact,q2_g=grid.g,exact_slip=continuum["slip"][3],
                          own_slip=projected["slip"][3],own_age=projected["theta"][3])
            for group,t in trials:
                c,l,_,_ = read(root/group,t)
                row = dict(case=t.name)
                for name,array,j in [("theta",l,4),("slip",l,6),("travel",l,7),("f",c,4),
                                     ("v",c,3),("d",c,8),("T",c,5)]:
                    sampled = np.array([np.interp(s,x[:,1],x[:,j]) for x in array])
                    delta = sampled-projected[name]
                    row[name] = peak(delta)
                    row[name+"_rms"] = np.sqrt(np.mean(delta**2@ds)/(2*L))
                    if name in ("theta","slip") and t.rule=="fitted" and t.order==4:
                        traces[name+str(t.stations)] = sampled[3]
                measures.append(row)
            results.extend(dict(zip(traces,row)) for row in zip(*traces.values()))
    for name,data in [("profiles",results),("field",fields),("probes",measures)]:
        table(root/"measure"/(name+".csv"),data)


if __name__=="__main__":
    root = Path(sys.argv[1])
    partition(root)
    convergence(root)
    probes(root)
