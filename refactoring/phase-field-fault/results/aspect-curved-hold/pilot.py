"""Reproduce both corner fronts, stationary histories and 20C.9 travel observations."""
from hold_fe import root, read, write, data, wide
from measures import Origins, reduce_path
from work_balance import balance
import numpy as np


def summary(path):
    reach = read(path/"reach.csv.gz")
    first = read(path/"curve.csv.gz")[0]
    print("front, width, seed edge in m",first["s200"],first["r200"],first["seed"])
    for row in reach[-10:]:
        print(row["criterion"],row["level"],*(round(float(row[k])*1.e3,6) for k in
                                               ("last_s","next_s","length","bend")))


def pilot(label):
    origin = Origins(root,label)
    path = root/"measure"/label
    blocks = [label+"/01"]
    reduce_path(label,root,blocks,path)
    summary(path)
    front = read(path/"curve.csv.gz")
    for row in front[:2]:
        assert abs(float(row["s200"])-.07651)<5.e-6
        assert abs(float(row["seed"])-1/12)<1.e-14
    older = read(data/"blocks"/label/"45/levels.csv.gz")
    old = [r for r in older if float(r["time"])==8.e-6]
    current = [r for r in read(path/"reach.csv.gz") if float(r["time"])==8.e-6
               and r["criterion"]=="since575"]
    assert len(current)==len(old)==6
    for row in current:
        ref, = [r for r in old if r["sign"]==row["side"] and
                abs(float(r["level"])*1.e-6-float(row["level"]))<1.e-18]
        for key in ("last_key","count","islands"):
            assert row[key]==ref[key],(key,row[key],ref[key])
        for key in ("length","prefix","last_s","bend"):
            assert abs(wide(row[key])-abs(wide(ref[key])))<1.e-14
    state = read(root/label/"corner.csv")[0]
    rows = balance(origin,state,[root/b for b in blocks])
    write(path/"work.csv",rows)
    print("work in J/m",*(float(rows[-1][k]) for k in
                            ("bulk","spring","fracture","friction","radiation","raw","wrong_incoming")))


if __name__=="__main__":
    for name in ("coarse","fine"):
        pilot(name)
