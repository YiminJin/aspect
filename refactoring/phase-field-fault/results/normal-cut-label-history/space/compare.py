"""Compare complete 55 MPa adaptive trajectories on native and common lines."""
import csv
from pathlib import Path
import sys

from solve import ind, np, r, supplied
if supplied:
    from solve import review
else:
    from integrate import validate

cut_fields=("f","u","abs_u")
station_fields=("fl","age","inventory","signed","travel")


def save(path,rows):
    with path.open("w") as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0].keys(),lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k:format(v,".10g") if isinstance(v,(float,np.floating)) else v
                             for k,v in row.items()})


def split_quad(knots,q):
    x,w=r.gauss(q)
    width=np.diff(knots)[:,None]
    return (knots[:-1,None]+width*x).ravel(),(width*w).ravel()


def polynomial(n,q,x):
    """Interpolate cut observer in one Cartesian element at a time."""
    element=np.floor(x*n).astype(int)
    basis=np.polynomial.legendre.legvander
    weights=basis(2*(x*n-element)-1,q-1)@np.linalg.inv(basis(2*r.gauss(q)[0]-1,q-1))
    columns=(element[:,None]-n//8)*q+np.arange(q)
    assert np.max(abs(weights.sum(axis=1)-1))<1e-12
    return weights,columns


def evaluate(case,field,x):
    if field in station_fields:
        return np.array([np.interp(x,case["sx"],values) for values in case[field]])
    weights,columns=polynomial(case["n"],case["q"],x)
    return np.einsum("tiq,iq->ti",case[field][:,columns],weights)


def observations(name,case,fine,field,location,x,weights):
    test=evaluate(case,field,x) if location!="native" else case[field]
    ref=evaluate(fine,field,x)
    assert abs(weights.sum()-.75)<1e-13
    delta=test-ref
    rms=np.sqrt(delta**2@weights/.75)
    peak=np.unravel_index(abs(delta).argmax(),delta.shape)
    return dict(case=name,field=field,location=location,rms=np.sqrt(np.mean(rms**2)),
                half_resolution_rms=np.sqrt(np.mean(rms[1::2]**2)),
                peak_rms=max(rms),last_rms=rms[-1],peak=abs(delta[peak]),
                time_s=case["t"][peak[0]],x_m=x[peak[1]],value=test[peak],reference=ref[peak])


def boundary_samples(name,case,fine):
    """Evaluate traces just left and right of shared x cell boundaries."""
    edge=np.unique(np.concatenate([np.arange(n//8+1,7*n//8)/n for n in (16,32,48,64)]))
    points=(edge[:,None]+np.array([-1e-9,1e-9])).ravel()
    for field in ("f","u","age"):
        answer=evaluate(case,field,points)
        ref=evaluate(fine,field,points)
        for i,x in enumerate(edge):
            pick=slice(2*i,2*i+2)
            mismatch=abs(answer[:,pick]-ref[:,pick])
            k=int(np.argmax(mismatch.max(axis=1)))
            yield dict(case=name,field=field,x_m=x,time_s=case["t"][k],left=answer[k,2*i],
                       right=answer[k,2*i+1],ref_left=ref[k,2*i],ref_right=ref[k,2*i+1],
                       peak=mismatch[k].max(),jump=answer[k,2*i+1]-answer[k,2*i])


def keys(case):
    return "{}-{}-{}-{}".format("own" if case["own"] else "cut",case["n"],case["q"],case["labels"])


def load(path):
    with np.load(path) as archive:
        case={k:v.item() if not v.ndim else v for k,v in archive.items()}
    np.testing.assert_array_equal(case["t"],np.arange(1,257)/512)
    if len(case["s"])==len(case["sx"]):
        # Both rules are identical at physical collocation. Check P and J.
        np.testing.assert_allclose(case["s"],case["sx"],atol=1e-14,rtol=0)
        W,columns=polynomial(case["n"],case["q"],case["sx"])
        np.testing.assert_allclose(W,np.tile(np.eye(case["q"]),(len(case["sx"])//case["q"],1)),
                                   atol=1.e-12,rtol=0)
    return case


def summary(name,c):
    # The RMS mismatch is weighted by the material measure and physical time.
    mismatch=c["signed"]-c["inventory"]
    weights=ind.stations(8,c["labels"]//64)[1]
    return dict(case=name,tolerance=c["tolerance"],steps=c["knots"],
                max_cut_mm_s=c["peak"][0],max_label_mm_s=c["peak"][1],
                max_used_mm_s=c["peak"][2],work_J_m=c["work"][-1],
                reduced_energy_J_m=c["energy_error"],cut_integral_um=c["cut_error"],
                label_integral_um=c["station_error"],
                label_rms_um=np.sqrt(np.mean(mismatch**2@weights/.75)),
                quadrature_um=c["coarse_error"],
                build_s=c["build"],integration_s=c["solve"],post_s=c["post"],rss_MiB=c["peak_rss"])


def discrepancies(name,c):
    """Separate material labels that can enter the cut law directly."""
    x=c["sx"]
    y=c["s"]
    p=np.array([np.interp(y,x,unit) for unit in np.eye(len(x))]).T
    weight=p.max(axis=0)
    gap=c["signed"]-c["inventory"]
    for group,mask in (("all",np.ones(len(x),dtype=bool)),("coupled",weight>0)):
        indices=np.flatnonzero(mask)
        i,k=np.unravel_index(abs(gap[:,indices]).argmax(),gap[:,indices].shape)
        j=indices[k]
        yield dict(case=name,group=group,count=len(indices),station=j,time_s=c["t"][i],
                   x_m=x[j],weight=weight[j],integral_um=c["signed"][i,j],
                   target_um=c["inventory"][i,j],gap_um=gap[i,j],
                   travel_um=c["travel"][i,j],age_s=c["age"][i,j],reaction_MPa=c["fl"][i,j])


def check_archive():
    model=review.Model()
    slip,rate,force,age=review.read_archive(model)
    steps=list(model.midpoint(32,False))
    U=np.array([s[3] for s in steps])
    V=np.array([s[5] for s in steps])
    f=np.array([s[1] for s in steps])
    theta=np.array([model.P@s[2] for s in steps])
    print("Archive absolute errors in SI",np.max(abs(slip-U))*1e-6,np.max(abs(rate-V))*1e-6,
          np.max(abs(force-f))*1e6,np.max(abs(age-theta)))
    np.testing.assert_allclose(slip,U,atol=1.e-5,rtol=0)
    np.testing.assert_allclose(rate,V,atol=1.e-4,rtol=0)
    np.testing.assert_allclose(force,f,atol=1.e-7,rtol=0)
    np.testing.assert_allclose(age,theta,atol=1.e-8,rtol=0)


def main(folder,out):
    if supplied:
        check_archive()
    else:
        validate(out)
    all_cases=[load(file) for file in sorted(folder.glob("*.npz"))]
    cases={keys(c):c for c in all_cases if c["tolerance"]==2e-7}
    tight={keys(c):c for c in all_cases if c["tolerance"]<2e-7}
    # Include every mechanical cell boundary and every label in the appropriate
    # line rule. Squared observation discrepancies have degree <=14 or <=2.
    cuts=split_quad(np.linspace(.125,.875,145),8)
    stations=split_quad(np.unique(np.concatenate([[.125,.875]]+[c["sx"] for c in cases.values()])),2)
    reference=cases["cut-64-8-384"]
    errors=[]
    traces=[]
    cross=[]
    for name,c in cases.items():
        for field in cut_fields+station_fields:
            if field in cut_fields:
                native=(c["s"],c["ds"])
                locations=cuts
            else:
                native=ind.stations(8,c["labels"]//64)
                locations=stations
            errors.append(observations(name,c,reference,field,"common",*locations))
            errors.append(observations(name,c,reference,field,"native",*native))
            if name in tight:
                cross.append(observations(name,c,tight[name],field,"native",*native))
        traces.extend(boundary_samples(name,c,reference))
    save(out/"spatial.csv",errors)
    save(out/"traces.csv",traces)
    save(out/"controls.csv",cross)
    save(out/"resolution.csv",[summary(keys(c),c) for c in all_cases])
    save(out/"consistency.csv",[item for name,c in cases.items() for item in discrepancies(name,c)])
    # Preserve the entire material line at the largest cumulative discrepancy.
    baseline=cases["cut-16-4-256"]
    candidate=cases["own-16-4-256"]
    i,_=np.unravel_index(np.argmax(abs(baseline["signed"]-baseline["inventory"])),baseline["signed"].shape)
    sample=baseline["sx"]
    rows=[]
    for k,x in enumerate(sample):
        rows.append(dict(x_m=x,time_s=baseline["t"][i],
                         cut_integral=baseline["signed"][i,k],cut_inventory=baseline["inventory"][i,k],
                         own_integral=candidate["signed"][i,k],own_inventory=candidate["inventory"][i,k],
                         fine=np.interp(x,reference["sx"],reference["inventory"][i])))
    save(out/"snapshot.csv",rows)


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]))
