"""Compare prescribed C++ trajectories with independently assembled weak actions."""
from functools import lru_cache
from pathlib import Path
import sys
import numpy as np
from cases import suite, costs, table
from geometry import Band
from reference_path import path, build, histories, intact

norm = np.linalg.norm


def peak(x):
    return np.max(np.abs(x))


def rel(x,y):
    return norm(x-y)/norm(y)


def read(directory,t):
    def array(kind):
        return np.loadtxt(directory/(t.name+"."+kind))
    cuts = array("cuts").reshape(12,-1,10)
    labels = array("labels").reshape(12,-1,9)
    rows = array("rows").reshape(12,4,-1)
    steps = array("steps")
    assert len(steps)==12*t.sub and np.all(cuts[:,:,0]==steps[t.sub-1::t.sub,None,0])
    assert np.all(cuts[:,:,0:1]==labels[:,:1,0:1])
    return cuts,labels,rows,steps


def describe(steps):
    v,w = (steps[:,1,None]*steps[:,2:4]*1.e6).T
    ratio = np.maximum(v,w)
    return dict(steps=len(v),dt=steps[0,1],rV=max(v),rW=max(w),over=int(sum(ratio>.25)),
                label_only=int(sum((w>.25)&(v<=.25))),cut_only=int(sum((v>.25)&(w<=.25))),
                work=steps[:,4].sum(),min_work=steps[:,4].min(),storage=steps[-1,9],
                work_ratio=peak((steps[:,4]-steps[:,5])/steps[:,6]),work_wide=peak(steps[:,7]),
                missing_fails=int(sum(abs(steps[:,8])>steps[:,6])),missing=peak(steps[:,8]),
                energy=peak(steps[:,10]),transpose=peak(steps[:,11]),virtual_work=peak(steps[:,12]),
                rate=peak(steps[:,13]),local=peak(steps[:,14]),inventory=peak(steps[:,15]),
                V_W=peak(steps[:,16]),slope=peak(steps[:,17]),collocated_d=peak(steps[:,18]))


def verification(t,m,cuts,labels,rows,steps):
    stations = build(t.band,t.field,t.stations//8,8) if t.stations else None
    target = histories(m,t.sub,stations)
    at = histories(stations,t.sub) if stations else target
    bulk,mixed,action = intact(t.band,t.field)
    half = np.diff(path)[:,None]/(2*t.sub)
    lam = path[1:,None]-half
    result = dict(case=t.name,intact=peak(rows[:,0]-lam*bulk-half*mixed),
                  intact_J=peak(rows[:,2]-action),correction=peak(rows[:,1]-target["load"]),
                  correction_J=peak(rows[:,3]-target["tangent"]),
                  work=peak(steps[:,4].cumsum()[t.sub-1::t.sub]-target["work"]),
                  storage=peak(steps[t.sub-1::t.sub,9]-target["stored"]),
                  s=peak(cuts[:,:,1]-m.s),ds=peak(cuts[:,:,2]-m.ds),
                  label_s=peak(labels[:,:,1]-(stations or m).s))
    for i,key in enumerate(("v","f","T","df","dv","d","native_abs"),3):
        result[key] = peak(cuts[:,:,i]-target[key])
    for i,key in enumerate(("v","f","theta","d","slip","travel","df"),2):
        result["label_"+key] = peak(labels[:,:,i]-at[key])
    # Recover the positive force column separately. The other term in
    # the correction is the negative bilinear action on this same rule.
    observed = dict(load=rows[:,1],column=rows[:,1]+lam*m.bilinear[0],tangent=rows[:,3],
                    f=cuts[:,:,4],v=cuts[:,:,3],T=cuts[:,:,5],d=cuts[:,:,8],
                    stored=steps[t.sub-1::t.sub,9],work=steps[:,4].cumsum()[t.sub-1::t.sub])
    for key in ("intact","intact_J","correction","correction_J","s","ds","label_s"):
        assert result[key]<1.e-12,(key,result)
    # Cross-implementation regression checks, in SI units. These apply
    # to this imposed experiment only and do not select an accepted step.
    for key in ("v","dv","T","label_v","label_theta"):
        assert result[key]<1.e-10,(key,result)
    for key in ("d","native_abs","label_d","label_slip","label_travel"):
        assert result[key]<1.e-14,(key,result)
    for key in ("f","df","label_f","label_df"):
        assert result[key]<1.e-3,(key,result)
    assert max(result["work"],result["storage"])<1.e-7
    return result,observed


@lru_cache(maxsize=4)
def passive(band,field,sub,order):
    # A high order over a whole cell can still miss narrow slipping zones.
    # Resolve wide panels separately for the coarse spatial experiment.
    limit = .003 if band.n==16 and sub==1 else 0.
    m = build(band,field,0,order,limit)
    return histories(m,sub)


def errors(t,m,actual):
    fine = passive(t.band,t.field,t.sub,24)
    lower = passive(t.band,t.field,t.sub,16)
    own = histories(m,t.sub) if t.stations else actual
    result = {}
    for key in ("column","load","tangent","work","stored"):
        result[key] = rel(actual[key],fine[key])
        result[key+"_integration"] = rel(own[key],fine[key])
        result[key+"_age"] = norm(actual[key]-own[key])/norm(fine[key])
        result[key+"_ref"] = rel(lower[key],fine[key])
    for key in ("T","f","v","d"):
        result[key+"_age_max"] = peak(actual[key]-own[key])
    delta = actual["load"]-fine["load"]
    step,row = np.unravel_index(np.argmax(abs(delta)),delta.shape)
    i,j = divmod(row//2,2*t.band.n+1)
    result.update(worst_block=step+1,worst_x=j/(2*t.band.n),worst_y=i/(2*t.band.n),
                  component=row%2,max_load=delta[step,row],max_column=peak(actual["column"]-fine["column"]),
                  max_J=peak(actual["tangent"]-fine["tangent"]),ref_max=peak(lower["load"]-fine["load"]))
    return result


def run(root,groups):
    checks,physical,accuracy,paths = [],[],[],[]
    for group in groups:
        directory = root/group
        timing = costs(directory)
        for t in suite(group):
            m = build(t.band,t.field,t.panels,t.order,t.limit)
            cuts,labels,rows,steps = read(directory,t)
            check,actual = verification(t,m,cuts,labels,rows,steps)
            checks.append(check)
            summary = dict(case=t.name,**timing[t.name],labels=labels.shape[1],
                           **describe(steps),peak_V=peak(cuts[:,:,3]),peak_f=peak(cuts[:,:,4]),
                           slip=peak(labels[-1,:,6]),travel=peak(labels[-1,:,7]),
                           native_abs=peak(cuts[-1,:,9]),min_theta=np.min(labels[:,:,4]))
            assert summary["missing_fails"]==summary["steps"] and summary["work_ratio"]<=1
            assert summary["min_theta"]>0 and summary["min_work"]>=0
            for key in ("energy","transpose","inventory","rate","local","V_W","slope","collocated_d"):
                assert summary[key]<1.e-14,(key,summary)
            physical.append(summary)
            result = errors(t,m,actual)
            assert np.isfinite(list(result.values())).all()
            accuracy.append(dict(case=t.name,**result))
            print(t.name,check["f"],check["df"],check["correction_J"],result["load"],result["load_ref"],flush=True)
            if t.field=="front" and t.band==Band(16,30) and t.order in (4,8) and t.rule=="fitted":
                for k in range(12):
                    paths.append(dict(case=t.name,block=k+1,t=(k+1)*.005,
                                      stage=(k+1)*.005-.0025/t.sub,
                                      min_V=cuts[k,:,3].min(),max_V=cuts[k,:,3].max(),
                                      min_f=cuts[k,:,4].min(),max_f=cuts[k,:,4].max(),
                                      min_age=labels[k,:,4].min(),slip=peak(labels[k,:,6]),
                                      travel=peak(labels[k,:,7]),work=actual["work"][k],
                                      storage=actual["stored"][k],load=norm(rows[k,1]),J=norm(rows[k,3])))
    for name,data in [("independent",checks),("physical",physical),("accuracy",accuracy),("path",paths)]:
        if data:
            table(root/"measure"/(name+".csv"),data)


if __name__=="__main__":
    run(Path(sys.argv[1]),sys.argv[2:] or ["spatial","extra","time","labels","bounded","rotation"])
