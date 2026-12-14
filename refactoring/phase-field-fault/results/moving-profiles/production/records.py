"""Read the small uniform 64 by 32 run by global cell and native point."""
import numpy as np

from mobile import nodes
from check import MC
from check_finite_slip import reference
from finite_slip import moments
from signed_reference import integrate
from run import G, H, B


def peak(x):
    return float(np.max(abs(x), initial=0.))


def check(actual, reference, atol=1.e-10):
    np.testing.assert_allclose(actual, reference, atol=atol, rtol=1.e-9)


def compliance(d):
    return MC*d*(1+d)/(1-d)**2


def exact(x, y, shift, recovered=False):
    f, _ = integrate(moments(12)[1])
    phi, rate, t, a = reference(x, y, shift, f)
    if recovered:
        t = 5000-t
        a = (2*B-1)*a+2*B*H*rate
    return phi, rate, t, a


def table(folder, pattern):
    def read(file):
        return np.loadtxt(file, delimiter=",", skiprows=1, ndmin=2,
                          converters={0: lambda label: int(label.split("_")[0])})

    files = sorted(folder.glob(pattern))
    data = np.vstack([read(f) for f in files])
    with files[0].open() as stream:
        keys = stream.readline().strip().split(",")
    order = np.lexsort((data[:, 1], data[:, 0]))
    check(36*data[order, 0]+data[order, 1], np.arange(2048*36))
    return dict(zip(keys, data[order].T))


class Pilot:
    """Every flat index is 36*cell + q. Use physical ordering only for the DG replay."""
    def __init__(self, root, ranks):
        self.case = root/f"legs{ranks}"
        self.folder = self.case/"output"
        self.ranks = ranks
        original = root/f"prod/sharp/moving-r{ranks}/output"
        for file in original.glob("*.csv"):
            assert file.read_bytes() == (self.folder/file.name).read_bytes(), file
        self.start = table(self.folder, "points-0000-r*.csv")
        self.trial = table(self.folder, "trial-*.csv")
        self.raw = table(self.folder, "returned-1-*.csv")
        self.end = table(self.folder, "points-0001-r*.csv")
        self.x, self.y, self.area = (self.trial[k] for k in ("x", "y", "area"))
        i = np.floor(32*self.x).astype(int)*6+self.trial["q"].astype(int)//6
        j = np.floor(32*self.y).astype(int)*6+self.trial["q"].astype(int)%6
        self.index = np.lexsort((j, i))
        self.inverse = np.argsort(self.index)
        check(self.grid(self.x)[:, :, 0, 0], (np.arange(64)[:, None]+.5*(nodes+1))/32)
        check(self.grid(self.y)[0, 0], (np.arange(32)[:, None]+.5*(nodes+1))/32)
        self.first, self.owner = self.leg(1)
        self.second, owner = self.leg(2)
        np.testing.assert_array_equal(owner, self.owner)
        for pattern in ("points-0000-r", "trial-", "returned-1-", "points-0001-r"):
            for rank in range(ranks):
                with (self.folder/f"{pattern}{rank}.csv").open() as stream:
                    next(stream)
                    keys = [int(row.split("_")[0])*36+int(row.split(",")[1]) for row in stream]
                np.testing.assert_array_equal(sorted(keys), np.flatnonzero(owner == rank))

    def leg(self, leg):
        files = [np.fromfile(self.case/f"leg-{leg}-{rank}.bin").reshape(-1, 43)
                 for rank in range(self.ranks)]
        data = np.vstack(files)
        owners = np.repeat(np.arange(self.ranks), [len(f) for f in files])
        key = 36*data[:, 0]+data[:, 1]
        order = key.argsort()
        np.testing.assert_array_equal(key[order], np.arange(2048*36))
        columns = "cell q time duration phi0 phi1"
        for field in ("A", "projection", "local", "donor", "change", "arrived", "stress", "dg", "transport"):
            if field == "arrived":
                columns += " low high"
            columns += f" {field}xx {field}yy {field}xy"
            if field in ("local", "donor"):
                columns += f" {field}positive {field}negative"
        columns += " signed0 absolute0 signed1 absolute1"
        assert len(columns.split()) == 43
        return dict(zip(columns.split(), data[order].T)), owners[order]

    def grid(self, flat):
        return flat[self.index].reshape(64, 6, 32, 6)

    def flat(self, grid):
        return grid.ravel()[self.inverse]
