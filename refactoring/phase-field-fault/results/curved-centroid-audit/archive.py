"""Read-only inputs. Verify retained native paths before observing them."""
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
import numpy as np

here = Path(__file__).resolve().parent
previous = here.parent/"prescribed-curved-growth"
sys.path.insert(0,str(previous))
from chart import State, loading, save, table
import propagate
from wall import Domain
# Experiment.plane resolves Domain in propagate. The same factory is used
# by the driver, restored states and every imported 19B observer.
propagate.Domain = Domain
case = propagate.case
from summary19 import chain
from straight import reflected, quadrant, source
from sections19 import station

base = "6d0726bffb63aa1d67d2a86469381e6e823ba210"
repo = here.parents[3]
archive = repo/"build-19-aa6b59673"
prefix = repo/"build-18f-71d094f04"
fields = here.parent/"directional-seed-growth/data/fields.npz"
original = (previous/"jobs.txt").read_text().splitlines()
archived = original[:9]+[mesh+"_f_0_ref" for mesh in ("3","4","4s","3h")]
jobs = {j:original[j] for j in range(9,24)}
jobs[27] = "3_f_0_split_q"
assert list(jobs.values()) == """
3_f_0_split 3_f_1 3_f_-1 3_p_1 3_m_-1 3_p_-1 3_m_1 3_p_0_q 3_m_0_q
4_f_1 4_f_-1 4_p_1 4_m_-1 4_p_-1 4_m_1 3_f_0_split_q""".split()


def hashes(folder):
    paths = sorted(folder.glob("step*.npz"))
    assert paths == [folder/f"step{i:04d}.npz" for i in range(1,len(paths)+1)]
    state,release,queue = loading.restore(case(folder.name),paths[-1])
    assert not release.any()
    if not folder.name.endswith(("weak","strong")):
        assert not queue and abs(state.time-44.e-6)<1.e-16
    fail = sorted(folder.glob("unconverged*.npz"))
    return dict(steps=str(len(paths)),seed=chain([folder/"seed.npz"]),
                initial=chain([folder/"start.npz"]),native=chain(paths),
                brackets=chain(sorted(folder.glob("high*.npz"))),
                failed=chain(fail) if fail else "")


def verify():
    assert __debug__
    subprocess.run(["sha256sum","--quiet","-c","checksums.sha256"],cwd=previous,check=True)
    for f in (fields,previous/"checksums.sha256",previous/"jobs.txt",
              here.parent/"initial-state-identifiability/data/paths.csv"):
        blob = subprocess.check_output(["git","show",base+":"+str(f.relative_to(repo))],cwd=repo)
        assert blob==f.read_bytes()
        print(f.name,sha256(blob).hexdigest())
    for r in table(previous/"data/native.csv"):
        values = hashes(archive/"work"/r["name"])
        assert all(r[k]==v for k,v in values.items()),r["name"]
        print(r["name"],values["steps"],"ok")
    for r in table(previous/"data/suffix.csv"):
        paths = source(prefix,r["grid"])
        tail = sorted((archive/"old"/r["grid"]).glob("step*.npz"))
        assert len(tail)==int(r["steps"]) and chain(tail)==r["native"]
        assert abs(loading.read(tail[-1])[1].time-44.e-6)<1.e-16
        print(r["grid"],len(paths),len(tail),"ok")


class History:
    """Use physical endpoint times and the 19B positive core slip registration."""
    def __init__(self,root,name):
        self.name = name
        self.spec = case(name.removesuffix("_ref"))
        self.o = self.spec.plane()
        self.q = None
        if name.endswith("_ref"):
            mesh = name.split("_")[0]
            self.q = quadrant(mesh).plane()
            self.paths = [None]+source(prefix,mesh)+sorted((archive/"old"/mesh).glob("step*.npz"))
        else:
            folder = (archive if name in archived else root)/"work"/name
            self.paths = [folder/"start.npz",*sorted(folder.glob("step*.npz"))]
        self.prepared = self.read(0)[1].d
        assert np.max(abs(self.prepared-self.o.base))<1.e-12
        # Binary search the saved physical times. Find the first slip crossing
        # on the actual accepted sequence, including release substeps.
        self.times,self.slips = [],[]
        for path in self.paths:
            if path is None:
                self.times.append(0.)
                self.slips.append(0.)
            else:
                with np.load(path) as data:
                    self.times.append(float(data["etime"])*1.e6)
                    self.slips.append(float(data["eslip"][0 if self.q else self.o.ns//2])*1.e6)
        self.times,self.slips = np.array(self.times),np.array(self.slips)
        assert np.all(np.diff(self.times)>0) and abs(self.times[-1]-44)<1.e-9

    def read(self,i):
        if self.q is None:
            return loading.read(self.paths[i])
        pair = loading.read(self.paths[i]) if i else [State.initial(self.q)]*2
        return tuple(reflected(self.o,self.q,s) for s in pair)

    def sample(self,tag):
        if tag.startswith("t"):
            i, = np.flatnonzero(abs(self.times-int(tag[1:]))<1.e-9)
            return i,0.,self.read(i)[1]
        from types import SimpleNamespace
        target = int(tag[1:])
        i = np.flatnonzero((self.times[:-1]>=8-1.e-10)&(self.slips[:-1]<target)&
                           (self.slips[1:]>=target))[0]
        a,b = self.read(i)[1],self.read(i+1)[1]
        core = station(self.o,1,0.)
        fraction = (target*1.e-6-a.slip[core])/(b.slip[core]-a.slip[core])
        assert 0<fraction<=1
        sample = SimpleNamespace(**{k:getattr(a,k)+fraction*(getattr(b,k)-getattr(a,k))
                                    for k in ("time","d","slip","travel")})
        return i,fraction,sample


if __name__=="__main__":
    verify()
