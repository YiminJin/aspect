"""Common read-only view of new branches and their own archived neutral."""
import json
import numpy as np
from steering import Steering
from parents import source, parent
from evolve import key, manifest
from chart import loading, table


class History:
    def __init__(self,root,name,dose,neutral=True):
        self.root = root
        self.name = name
        self.dose = dose
        self.tag = key(name,dose)
        self.spec,path,(start,release,queue) = parent(root,name,dose)
        self.o = self.spec.plane()
        self.solver = Steering(self.o,self.spec)
        if dose or not neutral:
            folder = root/"work"/self.tag
            self.manifest = root/"manifests"/(self.tag+".json")
            assert json.loads(self.manifest.read_text())==manifest(root,name,self.spec)
            paths = [folder/"start.npz",*sorted(folder.glob("step*.npz"))]
            state,pending,todo = loading.restore(self.spec,paths[0])
            assert loading.same(state,start) and np.array_equal(release,pending) and todo==queue
            assert loading.same(loading.read(path)[0],loading.read(paths[0])[0])
            self.rows = table(folder/"audit.csv")
        else:
            folder = source(root,name)
            paths = sorted(folder.glob("step*.npz"))
            start_index = paths.index(path)
            paths = paths[start_index:]
            self.rows = table(folder/"audit.csv")[2*(start_index+1):]
        self.folder = folder
        self.paths = paths
        assert len(paths)==len(self.rows)//2+1
        self.times = np.array([28.]+[float(r["time"])*1.e6 for r in self.rows[1::2]])
        assert np.all(np.diff(self.times)>0)
        self.start = start
        self.basis = dict(name=self.tag,geometry=name,dose=dose)

    def index(self,us):
        i, = np.flatnonzero(abs(self.times-us)<1.e-9)
        return int(i)

    def read(self,i):
        return loading.read(self.paths[i])

    def end(self,i):
        return self.read(i)[1]

    def sample(self,us):
        return self.end(self.index(us))

    def chain(self):
        for i,path in enumerate(self.paths):
            with np.load(path) as data:
                assert abs(data["etime"]*1.e6-self.times[i])<1.e-9
                yield self.times[i],data["ed"],data["eslip"],data["etravel"]
