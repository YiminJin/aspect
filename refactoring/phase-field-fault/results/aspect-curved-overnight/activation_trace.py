"""Reconstruct event brackets and physical ledgers from streamed blocks."""
from functools import lru_cache
import numpy as np

from fe_stream import base, edge, read, tips, work
from signals import all_keys, block, ceiling, new, phase_changes


class Trace:
    def __init__(self, name):
        self.name = name
        folder = base/name
        with np.load(folder/"start.npz") as s:
            self.start = float(s["etime"])
            self.initial = s["eslip"][1217]
            self.origin_d = s["ed"]
            self.incoming = s["ed"] > s["md"]
        done, = read(folder/"done.csv")
        self.origin = float(done["birth"])
        self.steps = int(done["step"])
        self.rows, self.changes = [], []
        self.parts = []
        movement = np.packbits(self.incoming)
        previous = None
        for k in range(1, 1+(self.steps+15)//16):
            a = block(name, k, False, previous)
            self.changes.extend(phase_changes(k, movement, a, name))
            movement = a.signs[-1, 0]
            self.parts.append(a)
            self.rows.extend(a.rows)
            previous = a.ledger[-1]
        self.t = np.concatenate([p.t for p in self.parts])
        self.x = np.concatenate([p.x for p in self.parts])
        self.ledger = np.vstack([p.ledger for p in self.parts])
        self.first = np.flatnonzero(self.x[:, 3, 0] > 0)[0]
        assert (self.t[self.first-1] if self.first else self.start) == self.origin
        assert len(self.t) == 2*self.steps and np.all(np.diff(self.t) > 0)
        assert (self.x[:self.first, 3, :][:, new] == 0).all()
        assert (self.x[:, 3, :][:, ~new] > 0).all() and (self.x[self.first:, 3] > 0).all()
        self.zero = self.x[self.first-1, 2, 161] if self.first else self.initial
        self.established = self.x[-1, 2, 161]-self.initial
        self.since = self.x[-1, 2, 161]-self.zero

    def sample(self, i):
        return self.parts[i//32], i%32

    def transitions(self, row):
        return [i for i in range(self.first+1, len(self.t))
                if self.rows[i][f"move{row}"] != self.rows[i-1][f"move{row}"]]

    def events(self):
        for stop, release in zip(tips[::2], tips[1::2]):
            releases, stops = self.transitions(release), self.transitions(stop)
            if not (stops and releases):
                yield dict(run=self.name, stop=stop, release=release, valid=0, low=0, high=0)
                continue
            i, j = releases[0], stops[0]
            r0, r1 = self.t[i-1:i+1]
            s0, s1 = self.t[j-2], self.t[j]
            record = dict(run=self.name, stop=stop, release=release, origin=self.origin,
                          valid=int(len(releases) == len(stops) == 1 and self.rows[i][f"move{release}"]
                                    and not self.rows[j][f"move{stop}"]),
                          r0=r0, r1=r1, s0=s0, s1=s1, low=s0-r1, high=s1-r0,
                          release_delay=r1-self.origin, stop_delay=s1-self.origin, simultaneous=j-i,
                          first=j, last=self.t[j-1], first_R=self.rows[j][f"r{stop}"],
                          last_growth=self.rows[j-1][f"inc{stop}"], final=self.rows[-1][f"d{stop}"])
            yield record

    def summary(self):
        v = abs(self.x[:, -1])
        i, j = np.unravel_index(v.argmax(), v.shape)
        max_rate = v[i, j]
        old = v[:, ~new]
        diff = old[:, 31]-old[:, 32]
        final = self.rows[-1]
        during = [r for r in self.changes if r["time"] < self.origin]
        after = [r for r in self.changes if r["time"] > self.t[self.first]]
        dt = np.array([r["dt"] for r in self.rows[1::2]])
        return dict(run=self.name, start=self.start, end=self.t[-1], steps=self.steps, origin=self.origin,
                    full=self.established, since=self.since, width=final["width"],
                    keys=final["count"], birth=self.rows[self.first]["added"],
                    before=len(during), after=len(after), others=sum(r["row"] not in tips for r in after),
                    max_rate=max_rate, controlling=all_keys[j], peak_time=self.t[i],
                    max_gap=abs(diff).max(), gap_at_peak=diff[i], other_peak=np.delete(old, [31, 32], 1).max(),
                    ceiling=ceiling(max_rate), dt_max=dt.max(), dt_min=dt.min(),
                    new_rate=v[self.first:, new].max(), new_force=abs(self.x[self.first:, 5][:, new]).max(),
                    reversals=(self.x[1:, -1]*self.x[:-1, -1] < 0).sum(),
                    signed=final["signed"], distance=final["distance"], local=final["local"],
                    theta_min=self.x[-1, 3].min(), travel_max=self.x[-1, 4].max(),
                    **dict(zip(work, self.ledger[-1])))


@lru_cache(4)
def trace(name):
    return Trace(name)


def region(tr):
    """First two brackets and following two *whole* pairs plus quiet controls."""
    critical = set(range(max(0, tr.first-5), tr.first+4))
    for r in tr.changes:
        if r["row"] in (*tips, *edge):
            i = np.searchsorted(tr.t, r["time"])
            critical.update(range(max(0, i-6), min(len(tr.t), i+8)))
    critical.update([0, 1, tr.steps//2, tr.steps, len(tr.t)-2, len(tr.t)-1])
    return critical


def boxes(names):
    rows = [r for n in names for r in trace(n).events()]
    assert all(r["valid"] for r in rows)
    return {k:fn(r[k] for r in rows) for fn, names in ((min, ("r0", "s0", "low")), (max, ("r1", "s1", "high")))
            for k in names}
