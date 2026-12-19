"""One accepted pair, native material IDs, outgoing permissions and target queue."""
from dataclasses import dataclass
import numpy as np
from sections19d import columns, Layout
from chart import State, wide

station_fields = ("f","V","theta","slip","travel","birth")


def freeze(state):
    for a in vars(state).values():
        if isinstance(a,np.ndarray):
            a.setflags(write=False)
    return state


def gather(state,labels,requested):
    """Read material by global Gauss ID into a temporary solver layout.

    Unformed slots have zero numerical data and infinite birth. This is
    also the independent auditor's embedding into the original full grid.
    """
    if np.array_equal(requested,labels):
        return state
    slots = np.searchsorted(requested,labels)
    assert np.all(slots<len(requested)) and np.array_equal(requested[slots],labels)
    fields = {}
    for k in station_fields:
        old = getattr(state,k)
        values = np.full(len(requested),np.inf if k=="birth" else 0,dtype=old.dtype)
        values[slots] = old
        fields[k] = values
    normal = state.local.reshape(-1,len(labels))
    a = np.zeros((len(normal),len(requested)),dtype=normal.dtype)
    a[:,slots] = normal
    return freeze(State(state.time,state.shear,state.u,state.d,local=a.ravel(),**fields))


@dataclass(frozen=True)
class Accepted:
    labels: np.ndarray
    mid: State
    end: State
    pending: np.ndarray
    targets: tuple
    bound_mid: np.ndarray
    bound_end: np.ndarray

    def validate(self,bulk):
        old = columns(self.end.d,bulk)
        assert not (old & self.pending).any()
        ids = np.flatnonzero(old[bulk.x.cell])
        assert np.array_equal(ids,self.labels), "changed material identity"
        for s in (self.mid,self.end):
            assert np.array_equal(old,columns(s.d,bulk))
            assert s.local.size==len(ids)*len(bulk.y.x)
            assert all(len(getattr(s,k))==len(ids) for k in station_fields)
            assert np.all(s.theta>0) and np.all(s.birth<=s.time)
            freeze(s)
        assert np.array_equal(self.mid.birth,self.end.birth)
        assert np.array_equal(self.bound_end,self.mid.d==self.end.d)
        assert np.all(np.diff((self.end.time,*self.targets))>0)
        for v in (self.labels,self.pending,self.bound_mid,self.bound_end):
            v.setflags(write=False)
        return self

    def save(self,path,spec):
        fields = {p+"_"+k:v for p,s in (("mid",self.mid),("end",self.end)) for k,v in vars(s).items()}
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as stream:
            np.savez_compressed(stream,**fields,version="19D.1",case=spec.identity,labels=self.labels,
                                pending=self.pending,targets=self.targets,bound_mid=self.bound_mid,
                                bound_end=self.bound_end)
        tmp.replace(path)


def restore(path,spec,bulk):
    with np.load(path) as data:
        if str(data["version"])!="19D.1" or str(data["case"])!=spec.identity:
            raise ValueError("different online problem")
        def read(p):
            fields = {k:data[p+"_"+k] for k in State.__annotations__}
            return State(**{k:v if v.ndim else v.item() for k,v in fields.items()})
        return Accepted(data["labels"],read("mid"),read("end"),data["pending"],
                        tuple(data["targets"].tolist()),data["bound_mid"],data["bound_end"]).validate(bulk)


def prepare(registry,spec):
    bulk = registry.bulk
    pending = np.zeros(bulk.nx,bool)
    registry.prepare(bulk.initial,pending)
    view = Layout(registry,bulk.initial)
    zero = np.zeros(view.ns,wide)
    initial = State(0.,0.,np.zeros(bulk.K.shape[0]),bulk.base,zero,zero,
                    np.full(view.ns,spec.birth_age),zero,zero,np.zeros(len(view.w),wide),np.zeros(view.ns))
    bounds = np.ones(len(initial.d),bool)
    registry.record("prepared",np.flatnonzero(bulk.initial))
    return Accepted(view.labels,initial,initial,pending,tuple(spec.targets()),bounds,bounds).validate(bulk)


def proposed(bulk,parent,labels,mid,end,pending,targets):
    slots = np.searchsorted(labels,parent.labels)
    assert np.array_equal(labels[slots],parent.labels)
    new = ~np.isin(labels,parent.labels)
    assert np.array_equal(new,parent.pending[bulk.x.cell[labels]])
    assert np.array_equal(mid.birth[slots],parent.end.birth), "restarted old clock"
    assert np.all(mid.birth[new]==parent.end.time), "premature birth"
    assert np.all(parent.end.d<=mid.d) and np.all(mid.d<=end.d)
    return Accepted(labels,mid,end,pending,tuple(targets),mid.d==parent.end.d,end.d==mid.d).validate(bulk)
