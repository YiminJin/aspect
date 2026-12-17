"""Investigate the isolated .050 sample in the halved grid-3 high-age observer."""
import numpy as np

from experiment import case, root
from birth_observers import shorten, folder
from loading import read, restore, save
from snapshot_fields import topology
from native import table

spec = case("8-3-82-6-2", 10)
o = spec.plane()
src = folder(spec)
markers = {r["tag"]:r for r in table(root/"checks"/spec.name/"markers.csv")}
records = []


def inspect(tag, time, core, phase):
    d = phase.reshape(o.shape)
    # Four traces at s = 2 ell, r = ell/3.
    cell = d[1, 6]
    row = dict(tag=tag, time=time, core=core, SW=d[0,5,2,2], NW=d[1,5,0,2],
               SE=d[0,6,2,0], NE=cell[0,0], **topology(o, phase, 16))
    for label, values in (("s",cell[0,:]), ("r",cell[:,0])):
        p, q, r = map(float, values)
        roots = np.roots([p-2*q+r,2*(q-p),p-.05])
        row[label] = min((v.real/3 for v in roots if v.imag == 0 and 0 <= v.real <= 1), default="")
    # If every other coefficient is below .050, the corner basis
    # (1-x)^2(1-y)^2 alone bounds both dimensions of this patch.
    other = np.max(cell.ravel()[1:])
    row["max_other"] = other
    row["side_bound"] = ""
    if tag == "u70" and other < .05 < row["NE"]:
        width = 1-np.sqrt((.05-other)/(row["NE"]-other))
        row["side_bound"] = width/3
        # Bound each adjacent trace over that short face, by subdividing
        # the neighboring quadratic on [0,width] in unit coordinates.
        for name, line in (("west",d[1,5,:,2]),("south",d[0,6,2,:])):
            p, q, r = line
            row[name] = max(p, p+width*(q-p), (1-width)**2*p+2*width*(1-width)*q+width**2*r)
    records.append(row)


for tag in ("u70", "x70"):
    m = markers[tag]
    for path in reversed(sorted(src.glob("step*.npz"))):
        parent, release, queue = restore(spec, path)
        if parent.time == float(m["left"]):
            break
    assert parent.time == float(m["left"])
    right = read(src/f"step{int(path.stem[4:])+1:04d}.npz")[1]
    assert right.time == float(m["right"])
    weight = np.longdouble(m["alpha"])
    inspect(tag, m["time"], m["core"], (1-weight)*parent.d+weight*right.d)
    if tag == "u70":
        _, endpoint, *_ = shorten(o, spec, parent, release, right.time)
        for key, state in (("parent",parent), ("shortened",endpoint), ("right",right)):
            inspect(key,state.time,state.slip[0],state.d)
for row in records:
    row.setdefault("west", "")
    row.setdefault("south", "")
save(root/"data/corner.csv", records)
