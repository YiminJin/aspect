"""Follow every failed half-margin comparison's worst row through actual later decisions."""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

import numpy as np

from hold_fe import root, read, write, wide
from paths import blocks, schedules, archive


class Decisions:
    """Keep accepted movement, signs and permissions on the original physical times."""
    def __init__(self,name,data,upto=None):
        _,paths = blocks(name,upto,data)
        self.ties = defaultdict(list)
        masks,times = [],[]
        for path in paths:
            with np.load(path/"history.npz") as h:
                times.extend(h["time"])
                masks.append(h["masks"])
            if (path/"events.csv").exists():
                for r in read(path/"events.csv"):
                    for i in map(int,r["ties"].split()):
                        self.ties[i].append(float(r["low"]))
        self.index = {t:j for j,t in enumerate(times)}
        self.times = np.array(times)
        assert min(np.diff(self.times))>0
        self.masks = np.vstack(masks)
        with np.load(paths[-1]/"end.npz") as end:
            self.phase = end["ed"]

    def outcome(self,time,i):
        j = self.index[time]
        bits = self.masks[:,:,i//8] & (128>>(i%8))
        later, = np.nonzero(bits[j+1:,0])
        return dict(moving=int(bits[j,0]!=0),negative=int(bits[j,2]!=0),rebuilt=int(bits[j,3]!=0),
                    next_move=self.times[j+1+later[0]] if later.size else "",
                    first_tie=next((t for t in self.ties[i] if t>=time),""),
                    positive=int(self.phase[i]>0),phase=self.phase[i])


def bracket_changes(data, stop, a, b):
    """Match grants by their entire membership, keeping missing groups and both intervals."""
    def index(name):
        table = {}
        paths = blocks(name,stop,data)[1]
        for path in paths:
            if (path/"events.csv").exists():
                for r in read(path/"events.csv"):
                    keys = tuple(sorted(map(int,r["keys"].split())))
                    assert keys and keys not in table
                    table[keys] = r
        with np.load(paths[-1]/"end.npz") as final:
            return table,float(final["etime"])

    (left,ta),(right,tb) = index(a),index(b)
    for keys in sorted(left.keys() | right.keys()):
        result = dict(a=a,b=b,first_key=keys[0],count=len(keys),matched=int(keys in left and keys in right))
        for label,table in (("left",left),("right",right)):
            if keys not in table:
                continue
            r = table[keys]
            for tag in ("parent","proposal","low","high","ties","low1_solved","low1_rebuilt",
                        "high1_solved","high1_rebuilt","spread"):
                result[label+"_"+tag] = r[tag]
            result[label+"_seconds"] = float(r["high"])-float(r["low"])
            assert 0<=wide(r["spread"])<min(wide(r["low1_solved"]),wide(r["low1_rebuilt"]))
            assert max(wide(r["high1_solved"]),wide(r["high1_rebuilt"]))<0
        result.update(last_left=ta,last_right=tb,
                      censored=int((keys not in left and float(right[keys]["low"])>ta) or
                                   (keys not in right and float(left[keys]["low"])>tb)))
        if keys in left and keys in right:
            x,y = left[keys],right[keys]
            delta = float(y["low"])-float(x["low"])
            lower = float(y["low"])-float(x["high"])
            upper = float(y["high"])-float(x["low"])
            result.update(delta=delta,earliest=lower,latest=upper,overlap=int(lower<=0<=upper),
                          same_time=int(delta==0),same_ties=int(x["ties"].split()==y["ties"].split()))
            # These are minima at each method's own low. Different low times cannot
            # be treated as a common-clock comparison or as a failed acceptance test.
            for key in ("low1_solved","low1_rebuilt"):
                p,q = wide(x[key]),wide(y[key])
                result[key+"_ratio"] = abs(p-q)/min(p,q)
        yield result


def inspect(data,source,stop,a,b):
    if a=="coarse" and b=="fine":
        files = sorted((archive/"comparisons").glob("coarse-*_fine-*.csv.gz"))
    elif a=="mesh48":
        files = sorted((archive/"comparisons").glob("mesh48-*_time48-*.csv.gz"))
        files += sorted((source/"comparisons").glob("mesh48-*.csv.gz"))
    elif b=="native":
        files = sorted((source/"comparisons").glob("native-*.csv.gz"))
    else:
        files = [source/"comparisons"/f"suffix-{b}.csv.gz"]
    if not files or not files[0].is_file():
        return
    x,y = (Decisions(name,data,stop) for name in (a,b))
    for f in files:
        for r in read(f):
            t = float(r["time"])
            for test in ("actual","rebuilt","actual_span","rebuilt_span","left_sub","right_sub"):
                if wide(r[test])<.5:
                    continue
                i = int(r[test.removesuffix("_sub")+"_row"])
                left,right = x.outcome(t,i),y.outcome(t,i)
                if test!="right_sub":
                    assert not left["moving"]
                if test!="left_sub":
                    assert not right["moving"]
                # The scorer gives a count for the whole substituted field.
                # Its maximizing row need not be one of the sign reversals.
                counterfactual = int(r[test[:-4]+"_opposed"]) if test.endswith("_sub") else 0
                row = dict(a=a,b=b,time=t,test=test,row=i,ratio=r[test],support_delta=r["support"],
                           substituted_signs=counterfactual,substituted_reversal=int(counterfactual>0),
                           different_motion=int(left["moving"]!=right["moving"]),
                           held_sign=int(left["negative"]!=right["negative"]),
                           held_rebuilt=int(left["rebuilt"]!=right["rebuilt"]),
                           lost_or_gained=int(left["positive"]!=right["positive"]),
                           shifted=int(left["next_move"]!=right["next_move"]),
                           different_tie=int(bool(left["first_tie"])!=bool(right["first_tie"])),
                           different_later_move=int(bool(left["next_move"])!=bool(right["next_move"])))
                for prefix,vals in (("left",left),("right",right)):
                    row.update({prefix+"_"+k:v for k,v in vals.items()})
                yield row


if __name__=="__main__":
    p = ArgumentParser()
    p.add_argument("--data",type=Path,default=root)
    p.add_argument("--source",type=Path,default=root)
    p.add_argument("--output",type=Path,default=root/"summary")
    p.add_argument("--through",type=int)
    a = p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    alerts,totals,brackets = [],[],[]
    for left,right in [("coarse","fine"),("mesh48","time48"),("coarse","native"),
                       *(("even0",s) for s in schedules[1:])]:
        stop = a.through if left=="mesh48" else None
        records = list(inspect(a.data.resolve(),a.source,stop,left,right))
        brackets.extend(bracket_changes(a.data.resolve(),stop,left,right))
        for tag in sorted({r["test"] for r in records}):
            group = [r for r in records if r["test"]==tag]
            worst = max(group,key=lambda r:wide(r["ratio"]))
            totals.append(dict(a=left,b=right,test=tag,failures=len(group),maximum=worst["ratio"],
                               time=worst["time"],row=worst["row"],
                               **{k:sum(r[k] for r in group) for k in
                                  ("held_sign","held_rebuilt","substituted_signs","substituted_reversal",
                                   "different_motion","lost_or_gained",
                                   "shifted","different_tie","different_later_move")}))
        print(left,right,len(records),"worst rows at failed clocks",flush=True)
        alerts.extend(records)
    write(a.output/"event_intervals.csv",brackets)
    write(a.output/"held_rows.csv.gz",alerts)
    write(a.output/"held_summary.csv",totals)
