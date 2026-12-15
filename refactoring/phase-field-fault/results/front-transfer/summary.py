"""Aggregate comparisons without treating unresolved sites as a success."""
from pathlib import Path
import sys

import numpy as np

from plot import values, array
from reference import save, check


def largest(rows,field):
    return np.max(abs(array(rows,field)))


def summary(root):
    rows = values(root,"translated")
    table = []
    for n in (1,2,4,8,16,32):
        for direction in (1,-1):
            cases = [r for r in rows if float(r["h"])==1/n and int(r["direction"])==direction]
            assert len(cases)==99
            for loc in ("fixed","track"):
                found = array(cases,loc+"_sampled")==1
                wrong = array(cases,loc+"_wrong")==1
                onset = array(cases,loc+"_onset")/1.e6
                table.append(dict(n=n,sign=direction,test=loc,location=largest(cases,"location"),
                                  min_onset=min(onset),max_onset=max(onset),missing=sum(~found),
                                  wrong=sum(wrong),wrong_with_sites=sum(wrong&found),
                                  error=largest(cases,"error")))
    save(root,"resolution",table)
    for label in ("segment_error","by_point_error"):
        print(label,largest(rows,label))
    for label in ("force_error","work_error","left_error"):
        print(label,largest(values(root,"unsplit"),label))
    single = values(root,"inside")
    for order in (4,8,16,32):
        cases = [r for r in single if r["split"]=="0" and int(r["order"])==order]
        wrong = array(cases,"wrong")==1
        sampled = array(cases,"sampled")==1
        print("one element",order,largest(cases,"error"),sum(wrong),sum(~sampled),
              sum(wrong&sampled),largest(cases,"power_error"))
        if order==8:
            assert sum(wrong)==11 and sum(wrong&sampled)==0
    cases = values(root,"operators")
    for k in ("rate_error","force_error","balance","work_error","virtual_error","fd",
              "max_corrections","left_error","fresh_error"):
        print(k,largest(cases,k))
    for case in ("cancel","mirror"):
        tests = [r for r in values(root,"cancellation") if r["field"]==case]
        for a,b in zip(tests[::2],tests[1::2]):
            for k in ("min_f","max_f","row","virtual","mobile_row"):
                check(float(a[k]),float(b[k]))
        print(case,"wrong signs",sum(array(tests,"wrong")),"failed forces",sum(array(tests,"failed")),
              "coupled max",largest(tests,"mobile_max"))
    assert any(int(r["wrong"]) for r in values(root,"ambiguity"))
    print("History parent change",largest(values(root,"history"),"stored_change"))


if __name__=="__main__":
    summary(Path(sys.argv[1]))
