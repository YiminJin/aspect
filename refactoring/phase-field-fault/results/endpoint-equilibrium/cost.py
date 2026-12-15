"""Matched-error scalar cost and reversible trials, including a sharp common entry."""
from pathlib import Path
import csv
import json
import sys

from evolution import aging, step, State
from endpoint import Slab, loading, save
from line import integrate, section_data, errors


def restart(section, parent, method, h, file):
    """Reject a fully computed step, compare the retry and reloaded continuation."""
    clean = State(*parent)
    def advance(state,dt):
        return step(section,method,state,state.wall,dt)
    rejected = advance(parent,.25)
    assert rejected.negative > 0 or rejected.positive > 0
    assert parent == clean
    retry = advance(parent,h)
    assert retry == advance(clean,h)
    file.write_text(json.dumps(retry.end.state))
    resumed = State(*json.loads(file.read_text()))
    assert advance(resumed,h) == advance(retry.end.state,h)
    assert resumed.age != parent.age
    try:
        advance(State(parent.U,-1.,parent.wall),h)
    except ArithmeticError:
        return dict(method=method,rejected=.25,h=h,age=parent.age,discarded=rejected.end.state.age,
                    accepted=resumed.age,next_age=advance(resumed,h).end.state.age)
    raise AssertionError("invalid age entered stage")


if __name__=="__main__":
    base,out = map(Path,sys.argv[1:3])
    slab = Slab(base,"fine-2048","Q2")
    model,signs = section_data(slab,list(loading(slab,6))[-1][1],"signed")
    with (out/"oracle.csv").open() as stream:
        refs = [{k:float(row[k]) for k in ("U","age","travel","fric","wall")} for row in csv.DictReader(stream)
                if row["profile"]=="compatible" and row["law"]=="signed" and float(row["tol"])==1.e-11]
    wall = refs[0]["wall"]
    start = State(.003,aging(10.,.0006,1.),wall)
    entry = State(refs[0]["U"],refs[0]["age"],wall/2)
    # Positive parent, deliberately overlong trapezoidal predictor. Its
    # explicit contribution to the age numerator would be negative.
    try:
        step(model,"TR",start,wall,10.)
    except ArithmeticError as failure:
        assert "nonpositive" in str(failure)
    else:
        raise AssertionError("inadmissible TR stage was accepted")
    assert start.age == aging(10.,.0006,1.)
    cost, retries, extra = [],[],[]
    for method in ("M","TR"):
        for count in (4096,8192):
            _,actual,peak = integrate(model,method,entry,wall/2,count)
            extra.append(dict(method=method,n=count,**actual,**signs(peak),**errors(actual,refs[1])))
        for budget in (.01,.005,.002,.001,.0005,.0002,.0001):
            matched = (method,budget) in (("M",.001),("TR",.0001))
            for repeat in range(3 if matched else 1):
                state = start
                for part,ref in zip(("unload","hold"),refs):
                    decisions = []
                    state,row,peak = integrate(model,method,state,wall/2,4,budget,decisions)
                    error = errors(row,ref)
                    score = max(error["travel_error"],error["fric_error"],100*error["age_error"])
                    cost.append(dict(method=method,budget=budget,repeat=repeat,part=part,score=score,
                                     **error,**signs(peak),
                                     **{k:row[k] for k in ("accepted","stages","calls","rejected","seconds")}))
                    if matched:
                        assert score<1.e-4
                    if matched and repeat==0 and part=="hold":
                        assert decisions[0][-1]==0
                        dt = next(h/2 for _,h,ratio,accepted in decisions if accepted)
                        retries.append(restart(model,entry,method,dt,out/(method+".json")))
    save(out,"cost",cost)
    save(out,"retry",retries)
    save(out,"sharp",extra)
