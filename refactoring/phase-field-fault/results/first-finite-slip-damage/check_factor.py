"""Control for reuse of the mixed factor in the independent experiment."""
from pathlib import Path
import sys

from mixed_path import G, Snapshot, peak
from damage_reference import write


def compare(root):
    main = root/"8-weak"
    other = root/"exact/8-weak"
    errors = []
    for path in sorted(other.rglob("*.npz")):
        key = path.relative_to(other)
        a,b = [Snapshot.read(folder/key) for folder in [main,other]]
        assert a.q==b.q
        x,y = a.state,b.state
        errors.append(dict(phase=peak(x.b-y.b),age_s=peak(x.age-y.age),slip_m=peak(x.slip-y.slip),
                           travel_m=peak(x.travel-y.travel),f_Pa=G*peak((x.x-y.x)[-len(x.slip):]),
                           rate_m_s=peak(a.rate-b.rate),variation=peak(x.absolute-y.absolute)))
    worst = {k:max(row[k] for row in errors) for k in errors[0]}
    assert worst["phase"]<1.e-11 and worst["travel_m"]<1.e-17 and worst["f_Pa"]<1.e-4
    print(len(errors),worst)
    records = []
    for folder in [main,other]:
        row = [line.split() for line in (folder/"progress").read_text().splitlines()
               if line.startswith("1-32-locked ")][-1]
        records.append(dict(refresh=folder==other,frames=len(errors),solves=row[4],factors=row[5],
                            wall_s=row[-1],**worst))
    write(root/"data/factors.csv",records)


if __name__=="__main__":
    compare(Path(sys.argv[1]))
