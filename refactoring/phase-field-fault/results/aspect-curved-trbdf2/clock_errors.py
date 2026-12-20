"""Common-clock errors, peak errors and signed substitutions at fixed displacement and damage."""
import csv
import gzip
from functools import lru_cache
from pathlib import Path
import os

import numpy as np

root = Path(os.environ.get("t","."))
archive = Path(__file__).resolve().parent/"data"
tips = (3689,4007,4086,3768)
ids = np.arange(1056,1316)
young = (ids<1154)|(ids>1217)
fields = ("C","D","U","age","travel","f","V")


def read(path):
    with (gzip.open(path,"rt") if path.suffix==".gz" else path.open()) as stream:
        return [{k:v if k in ("run","other","case","label","method","scheme","schedule","source","branch") else float(v) for k,v in row.items() if v}
                for row in csv.DictReader(stream)]


def write(path,rows):
    rows = list(rows)
    with path.open("w") as stream:
        f = csv.DictWriter(stream,sorted(set().union(*rows)),lineterminator="\n")
        f.writeheader()
        f.writerows(rows)


class History:
    def __init__(self,name,folder=None):
        self.name = name
        folder = folder or root/"audit"
        path = folder/(name+".csv")
        self.rows = read(path if path.is_file() else path.with_suffix(".csv.gz"))
        with np.load(folder/(name+".npz")) as data:
            assert np.array_equal(data["keys"],ids)
            self.x = data["trace"]
            self.sens = data["phase"]
        self.t = np.array([r["time"] for r in self.rows])
        assert np.all(np.diff(self.t)>0)
        self.active = self.x[:,3,0]>0
        self.first = np.flatnonzero(self.active)[0]
        self.start = self.t[self.first-1] if self.first else self.t[1]-self.rows[1]["dt"]
        self.end = self.rows[-1]
        self.established = self.end["established"]
        self.from_low = self.established-(self.rows[self.first-1]["established"] if self.first else 0.)
        self.moving = np.array([[row["move%d"%j] for j in tips] for row in self.rows],bool)
        self.margin = np.array([[row["r%d"%j] for j in tips] for row in self.rows])
        self.linear,self.quadratic = [np.array([row[k] for row in self.rows]) for k in ("linear","quadratic")]

    def brackets(self):
        for k,j in enumerate(tips):
            for i in np.flatnonzero(np.diff(self.moving[:,k]))+1:
                if i>self.first:
                    name = "release" if self.moving[i,k] else "stop"
                    # An increment can include a moving part. Include its left
                    # boundary when bounding the last positive motion.
                    lo = i-1 if name=="release" else i-2
                    yield dict(run=self.name,case=name,row=j,start=self.t[lo],end=self.t[i],
                               width=self.t[i]-self.t[lo],stage=i%2,last=self.t[i-1],
                               before=self.margin[i-1,k],after=self.margin[i,k],
                               d0=self.rows[i-1]["d%d"%j],d1=self.rows[i]["d%d"%j])

    def summary(self):
        result = dict(run=self.name,origin=self.start,established=self.established,from_low=self.from_low,
                      steps=len(self.t)//2,peak=max(row["max_rate"] for row in self.rows),
                      dominant=self.end["dominant"],width=self.end["width"])
        for k in ("external","friction","radiation","obstacle","numerical","identity","raw","wall_rule",
                  "section_rule","phase_rule"):
            result[k] = sum(r[k] for r in self.rows[1::2])
        return result

    def peaks(self):
        for stage in (0,1):
            for j,key in enumerate(ids):
                x = self.x[stage::2,:,j]
                m,n = np.argmax(abs(x[:,5])),np.argmax(abs(x[:,6]))
                yield dict(run=self.name,key=key,stage=stage,f=x[m,5],tf=self.t[2*m+stage],
                           V=x[n,6],tv=self.t[2*n+stage],end=x[-1,5],rate=x[-1,6],
                           age=x[-1,3],travel=x[-1,4],U=x[-1,2])


@lru_cache(None)
def history(name):
    return History(name)


def common(a,b,stage):
    p = np.arange(stage,len(a.t),2)
    q = 2*np.abs(a.t[p,None]-b.t[None,1::2]).argmin(axis=1)+1
    keep = abs(a.t[p]-b.t[q])<=4*np.spacing(a.t[p])
    return p[keep],q[keep]


def differences(a,b,stage,p,q):
    output = dict(run=a.name,other=b.name,stage=stage,matched=len(p),unmatched=len(a.t)//2-len(p),
                  formed=sum(a.active[p]),origin=abs(a.start-b.start),
                  established=abs(a.established/b.established-1),from_low=abs(a.from_low/b.from_low-1),
                  status=np.sum(np.any(a.moving[p]!=b.moving[q],axis=1)))
    assert np.array_equal(a.x[p,3]>0,b.x[q,3]>0)
    for label,mask in (("",np.ones(len(ids),bool)),("new_",young)):
        x,y = a.x[:,:,mask],b.x[:,:,mask]
        delta = abs(x[p]-y[q])
        peaks = abs(abs(x[stage::2]).max(axis=0)-abs(y[1::2]).max(axis=0))
        observed = abs(abs(x[p]).max(axis=0)-abs(y[q]).max(axis=0))
        full = abs(abs(x).max(axis=0)-abs(y).max(axis=0))
        for k,key in enumerate(fields):
            i,j = np.unravel_index(delta[:,k].argmax(),delta[:,k].shape)
            output[label+key] = delta[i,k,j]
            output[label+"end_"+key] = delta[-1,k].max()
            output[label+"peaks_"+key] = peaks[k].max()
            if k>=5:
                output[label+"sampled_"+key] = observed[k].max()
                output[label+"both_"+key] = full[k].max()
                output[label+key+"_key"] = ids[mask][j]
                output[label+key+"_time"] = a.t[p[i]]
                output[label+key+"_peak_key"] = ids[mask][peaks[k].argmax()]
    return output


def substitute(a,b,p,q):
    delta = a.x[p,5]-b.x[q,5]
    # The four candidate rows see only the newly activated rays.
    assert not a.sens[p,:2][:,:,:,~young].any()
    effect = (a.sens[p,0]+a.sens[p,1]*delta[:,None])*delta[:,None]
    maximum = np.abs(delta[:,young]).max(axis=1)
    bound = maximum*(a.linear[p]+maximum*a.quadratic[p])
    for k,i in enumerate(p):
        if not a.active[i]:
            continue
        j = q[k]
        for l,row in enumerate(tips):
            margin = a.margin[i,l]
            change = effect[k,l].sum()
            held = not a.moving[i,l]
            yield dict(run=a.name,other=b.name,stage=i%2,other_stage=j%2,time=a.t[i],row=row,
                       held=int(held),other_held=int(not b.moving[j,l]),margin=margin,
                       other_margin=b.margin[j,l],delta=change,after=margin+change,
                       fraction=abs(change/margin) if held else 0.,absolute=abs(effect[k,l]).sum(),
                       neighbor=bound[k],key=ids[abs(effect[k,l]).argmax()])


def pairs():
    for x,y in (("e","s"),("u","v"),("tu","tv")):
        for suffix in ([""] if x=="tu" else ["","-4"]):
            levels = [16,32] if x=="tu" else ([8,16,32] if suffix else [8,16,32,64])
            for i,n in enumerate(levels):
                left,right = [s+str(n)+suffix for s in (x,y)]
                yield left,right,1
                for name in (left,right):
                    if i:
                        yield name.replace(str(n),str(n//2)),name,1
                    if suffix:
                        yield name,name[:-2],1
                        yield name,name[:-2].replace(str(n),str(n*2)),1
    for x,y in (("e","s"),("u","v")):
        yield x+"64-4",y+"64-4",1
        for prefix in (x,y):
            yield prefix+"32-4",prefix+"64-4",1
            yield prefix+"64-4",prefix+"64",1
    for a in ("u64-4","v64-4"):
        yield a,"free64",0
        yield a,"free64",1
    yield "te16","te32",1
    for left,right in (("te32","te32-4"),("te32-4","te32-7"),("tu32-4","tv32-4"),
                       ("tu32","tu32-4"),("tv32","tv32-4")):
        yield left,right,1
    for level in ("32","64"):
        yield "u"+level,"free64",1
        yield "u"+level,"free64",0
    yield "v64","free64",0
    yield "v64","free64",1
    yield "free","free64",1
    for x in ("e","u","tu"):
        for end in ("32","32-4"):
            yield x+end,x+"32-7",1
        if x!="tu":
            yield x+"32-7",x+"64",1
    for x,y in (("u","v"),("e","s")):
        for count in ("32","64"):
            yield y+count,("free" if x=="u" else "fixed"),1
    for a,b in (("u32-4","free"),("e32-4","fixed"),("u32-7","free"),("e32-7","fixed")):
        yield a,b,1
    for x,y in (("e","fixed"),("u","free")):
        for level in (16,32,64):
            yield x+str(level),y,1
        for name in (x+"16",x+"32",("s32" if x=="e" else "v32")):
            yield name,y,0
    for level in ("16","32"):
        yield "u"+level,"tu"+level,1


def local_pairs():
    for x,y,ref in (("e","s","corner"),("u","v","edge")):
        for name in (x+"64-4",y+"64-4",x+"32-4",x+"32-7",y+"32-4",x+"32",y+"32",x+"64",y+"64"):
            for stage in (0,1):
                yield name,ref,stage


    for reference in ("same4","other4","same16","other16"):
        for name in ("e32-7","e32-4","s32-4","e64-4","s64-4","corner"):
            for stage in (0,1):
                yield name,reference,stage
    for n in ("4","16"):
        yield "same"+n,"other"+n,1
    for origin in ("same","other"):
        yield origin+"4",origin+"16",1
    for case,initial,shift in (("c","e","s"),("b","u","v")):
        for ref in ("parent","ref"):
            for name in (initial+"64-4",shift+"64-4"):
                for stage in (0,1):
                    yield name,case+ref,stage
        yield case+"parent",case+"ref",1


def assess(pairs,fetch=history):
    differences_table,swaps = [],[]
    for left,right,stage in pairs:
        a,b = fetch(left),fetch(right)
        p,q = common(a,b,stage)
        if not len(p):
            continue
        result = differences(a,b,stage,p,q)
        if right.startswith(("edge","corner","same","other","bparent","bref","cparent","cref")):
            # Only the shared part of this local reference has meaning.
            result = {k:v for k,v in result.items() if not any(tag in k for tag in
                      ("peaks_","end_","peak_key","both_","origin","established","from_low"))}
        rows = [*substitute(a,b,p,q),*substitute(b,a,q,p)]
        swaps.extend(rows)
        result["margin"] = max(r["fraction"] for r in rows)
        result["neighbor"] = max(r["neighbor"] for r in rows)
        differences_table.append(result)
    return differences_table,swaps


if __name__=="__main__":
    values,swaps = assess([*pairs(),*local_pairs()])
    for label,rows in (("differences",values),("swaps",swaps)):
        write(root/(label+".csv"),rows)
    names = sorted(p.stem for p in (root/"audit").glob("*.npz") if p.stem!="tlow")
    write(root/"intervals.csv",[history(n).summary() for n in names])
    for label in ("brackets","peaks"):
        write(root/(label+".csv"),(r for n in names for r in getattr(history(n),label)()))
