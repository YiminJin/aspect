"""Rebuild the complete 20C.10 clock tests from losslessly retained FE fields."""
import argparse
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from hold_fe import ActivationPlane, read, root, restore, recover, trace, write
from fields import states
from comparison import Frame, differences
from clocks import independent_scores, summary
from front import entrance, outside
from paths import schedules


def frames(o, path, common):
    """Use every intervening switch. No point diagnostic is needed by the reaction test."""
    previous = restore(path/"start.npz",o)[0][1]
    changes = 0
    for (s,rows),row in zip(states(o,path,variation=False),read(path/"stages.csv.gz"),strict=True):
        changes += int(row["switches"])
        assert float(row["time"])==s.time
        if s.time in common:
            yield Frame(s,previous,rows,recover(o,s),int(row["stage"])),changes
            changes = 0
        previous = s


def match(o, left, right, dest, reader=frames, verified_prefix=False):
    start = perf_counter()
    before = [restore(path/"start.npz",o)[0][1] for path in (left,right)]
    seed = before[0].birth==0
    assert before[0].time==before[1].time and np.array_equal(seed,before[1].birth==0)
    times = []
    for path in (left,right):
        with np.load(path/"history.npz") as h:
            times.append(h["time"])
    common = set(np.intersect1d(*times))
    assert common
    if verified_prefix:
        assert right.name=="prefix18" and times[1][-1]<times[0][-1]
        assert max(common)==34.5e-6 and max(common)<times[1][-1]
    else:
        assert times[0][-1]==times[1][-1]
    rows = []
    for (x,nx),(y,ny) in zip(reader(o,left,common),reader(o,right,common),strict=True):
        row = differences(o,x,y,before,seed)
        row.update(left_switch=nx,right_switch=ny,smooth=int(nx+ny==0))
        for key in ("actual","rebuilt"):
            i = row[key+"_row"]
            for prefix,f in (("left",x),("right",y)):
                signed = f.rows if key=="actual" else f.fields["phase"]
                row[prefix+"_"+key+"_margin"] = signed[i]/o.mass[i]
                row[prefix+"_"+key+"_d"] = f.state.d[i]
        rows.append(row)
        before = x.state,y.state
    assert len(rows)==len(common)
    x = abs(o.rays.foot)*.0625
    guide = SimpleNamespace(seed=seed,zone=np.where((x>entrance)&(x<outside),"bend","other"))
    if verified_prefix:
        # The archived mask scorer uses reduceat through the end of each input
        # for its last span. End both temporary inputs at the last common time.
        with TemporaryDirectory(dir=root) as tmp:
            aligned = []
            for path in (left,right):
                view = Path(tmp)/path.name
                view.mkdir()
                copyfile(path/"start.npz",view/"start.npz")
                h = trace(path)
                keep = h["time"]<=max(common)
                assert h["time"][keep][-1]==max(common)
                print("Rows moving beyond the last shared time",path.name,
                      np.flatnonzero(np.unpackbits(h["masks"][~keep,0],axis=1).any(axis=0)),flush=True)
                np.savez(view/"history.npz",**{k:x if k=="keys" else x[keep] for k,x in h.items()})
                aligned.append(view)
            independent_scores(rows,*aligned,guide)
    else:
        independent_scores(rows,left,right,guide)
    dest.parent.mkdir(exist_ok=True,parents=True)
    write(dest,rows)
    report = summary(rows)
    print(dest.name,len(rows),"seconds",round(perf_counter()-start,2),
          {k:report[k] for k in ("speed","force","net_n","actual_n","actual_held_signs_n")},flush=True)


def match_restarted(o, left, prefix, resumed, dest):
    """Compare through a cold restart on a shared physical endpoint.

    Stream mixed fields directly from their accepted blocks. The old independent
    mask scorer needs a contiguous history, including all intervening g stages.
    """
    first,second = trace(prefix),trace(resumed)
    assert first.keys()==second.keys() and np.array_equal(first["keys"],second["keys"])
    assert first["time"][-1]<second["time"][0]
    with TemporaryDirectory(dir=root) as directory:
        joined = Path(directory)
        copyfile(prefix/"start.npz",joined/"start.npz")
        history = {k:np.concatenate((first[k],second[k])) for k in first if k!="keys"}
        np.savez(joined/"history.npz",keys=first["keys"],**history)

        def records(plane, path, common):
            # A shared endpoint closes the switch count before the cold restart.
            assert first["time"][-1] in common
            if path==joined:
                yield from frames(plane,prefix,common)
                yield from frames(plane,resumed,common)
            else:
                yield from frames(plane,path,common)

        match(o,left,joined,dest,reader=records)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("family",choices=("48","suffix"))
    p.add_argument("--first",type=int,default=17)
    p.add_argument("--last",type=int,default=32)
    p.add_argument("--data",type=Path,default=root)
    p.add_argument("--output",type=Path,default=root/"comparisons")
    a = p.parse_args()
    if a.family=="48":
        o = ActivationPlane(n=4)
        for j in range(a.first,a.last+1):
            left,right = a.data/"mesh48"/str(j),a.data/"time48"/str(j)
            dest = a.output/f"mesh48-{j}.csv.gz"
            if (right/"failure.txt").is_file():
                match_restarted(o,left,right,right.with_name(right.name+"b"),dest)
            else:
                match(o,left,right,dest)
    else:
        o = ActivationPlane()
        for name in schedules[1:]:
            match(o,a.data/"suffix/even0",a.data/"suffix"/name,a.output/f"suffix-{name}.csv.gz")
