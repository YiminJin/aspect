"""Verify the native reconstruction before allowing any replay."""
import shutil
import sys

import numpy as np

from cases import (ActivationPlane, compact, parent, root, starts, native, G,
                   write, wide, recover, peak)
from plane import read as pair
from check_entry import checks
from precise_rays import Chart


def geometry(o, folder):
    ids = np.loadtxt(folder/"physical.txt", dtype=int)
    assert np.array_equal(np.sort(ids), np.arange(2*o.full_nodes+925+len(o.mass)))
    points = np.fromfile(folder/"points.bin", float).reshape(-1, 14)
    cell, station, normal = points[:, :3].astype(int).T
    order = o.first[station]+normal
    assert np.array_equal(np.sort(order), np.arange(len(o.w)))
    assert np.array_equal(station, o.station[order]) and np.array_equal(o.cell[order], cell)
    assert np.all(points[:, 5:] > 0)
    # Contract all nine actual Bernstein samples. The manufactured
    # 20C.2 perturbation independently exercises the mixed gradient.
    bx = o.N.data.reshape(-1, 9)[order]
    x, y, ds = np.loadtxt(folder/"sections.txt").T
    chart = Chart()
    foot = [s[3] for s in chart.stations]
    line = points[:, 3]*points[:, 4]
    metrics = dict(samples=len(order), sections=len(ds), dofs=len(ids),
                   basis=peak(points[:, 5:]-bx), partition=peak(points[:, 5:].sum(axis=1)-1),
                   foot=peak(x-np.array(foot, float)),
                   height=peak(y-np.array([chart.jet(f)[0] for f in foot], float)),
                   ds=peak(ds-o.ds), line=peak(line-o.rays.line[order]),
                   relative=peak(line/o.rays.line[order]-1), metric=peak(points[:, 4]-o.R[order]))
    print(metrics, flush=True)
    write(root/"geometry.csv", [metrics])
    shutil.copyfile(folder/"sections.txt", root/"sections.txt")
    assert max(metrics[k] for k in ("basis", "partition", "foot", "height", "ds", "line", "metric")) < 1.e-12
    assert len(foot) == 2372 and len(order) == 350904


def check(o, name):
    folder = native/("import-"+name)
    native_pair = pair(folder/"start.bin", o)
    expected, obstacle = parent(o, name)
    assert not len(native_pair.pending) and not len(native_pair.ties)
    errors = []
    native_rows = np.loadtxt(folder/"import.txt", dtype=wide)
    for k, stage in enumerate((native_pair.mid, native_pair.end)):
        s = stage.s
        for field, values in vars(s).items():
            assert np.array_equal(values, getattr(expected[k], field)), (name, k, field)
        assert np.array_equal(stage.lower, s.d == obstacle)
        assert np.array_equal(stage.keys, np.flatnonzero(s.theta))
        assert np.array_equal(stage.keys, np.flatnonzero(o.live(s.d)))
        f = recover(o, s)
        live = s.theta > 0
        C = o.integral(f["F"]*o.R)/G
        D = o.integral(f["F"]*f["Z"])
        denominator = abs(D)+abs(C*s.f)+abs(s.slip)
        used = denominator > 0
        assert np.array_equal(C > 0, live)
        assert all(not a[~live].any() for a in (s.slip, s.travel, s.f, s.V))
        assert min(s.travel-abs(s.slip)) >= -1.e-15
        t, bulk, ratio, margin = native_rows[k]
        assert float(t) == s.time and margin > 0
        record = dict(run=name, stage=k, time=s.time, count=sum(live),
                      exact=1, phase=peak((stage.rows-expected[2+k])/o.mass),
                      native_ratio=ratio, minimum=margin,
                      ratio=o.violation(s.d, obstacle, f["phase"]),
                      gauge=abs(o.mean@o.pressure_nodes(s.u)), momentum=bulk,
                      capacity=peak(stage.C[live]/C[live]-1),
                      transfer=peak(stage.A-f["A"])/max(peak(f["Z"]), 1.e-40),
                      inventory=peak(o.integral(stage.A)-s.slip),
                      equation=peak((D-C*s.f-s.slip)[used]/denominator[used]) if any(used) else 0.,
                      signs=sum((stage.rows < 0) != (expected[k+2] < 0)))
        print(record, flush=True)
        checks(record)
        assert ratio < 1
        errors.append(record)
        obstacle = s.d
    write(starts/(name+"-checked.csv"), errors)


if __name__ == "__main__":
    model = ActivationPlane()
    if not sys.argv[1:]:
        geometry(model, native/"import-alias")
    for key in sys.argv[1:] or compact:
        check(model, key)
