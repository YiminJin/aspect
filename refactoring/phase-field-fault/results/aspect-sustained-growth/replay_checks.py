"""Native restores, constitutive and assembly checks and failed-attempt isolation."""
from pathlib import Path
import sys
import numpy as np
from early import match
from check20b import (Review, FullSearch, inputs, read, audit, recover, section, bounds, limits,
                      peak, ledger, save, storage)
from cost import readlog

windows = {"corner":(108,110),"pending":(128,131),"veto":(127,129),"krylov":(206,209),"bridge":(203,206),"tail":(399,401)}


def controls(root,raw):
    A = raw/"A"
    def restore(folder,parent):
        print("Restored",folder,parent,match(raw/folder/"restored.bin",A/f"step{parent:04d}.bin"))
    for name in ("incompatible","wrong-schedule","wrong-law","wrong-wall"):
        log = readlog(root,name)
        assert ("Finite seed walls must prescribe" if name=="wrong-wall" else "signature==expected_signature") in log
        assert not list((raw/name).glob("step*.bin"))
        print("Stopped as expected",name)

    for name,j in (("ending",108),("opening",109),("preentry",77)):
        restore(name,j-1)
        match(raw/name/f"step{j:04d}.bin",A/f"step{j:04d}.bin")
        fields = np.loadtxt(raw/name/"fields.txt")
        assert np.all(fields<[1.e-12,1.e-5,1.e-14])
        fd = np.loadtxt(raw/name/"fd.txt")
        assert fd.shape==(12,7) and (fd[:,5:]>0).all()
        assert fd[1::2,3:5].max()<1.e-8
        if name=="preentry":
            outward = fd[fd[:,1]==2]
            assert outward[1::2,3:5].max()<.02*outward[::2,3:5].max()
        signed = np.loadtxt(raw/name/"signed.txt")
        assert np.array_equal(signed[:,0],signed[:,1]) and (signed[:,3]>0).all()
        assert np.array_equal(signed[:,2],-signed[::-1,2]) and signed[2,2]==0
        print(name,"fields",*fields,"FD coarse / fine",fd[::2,3:5].max(),fd[1::2,3:5].max())

    restore("clean",107)
    restore("cut",108)
    values = match(raw/"clean/step0109.bin",raw/"cut/step0109.bin")
    assert np.array_equal(ledger(raw/"clean")[109],ledger(raw/"cut")[109])
    record = np.loadtxt(raw/"cut/attempts.txt",ndmin=2)
    assert len(record)>1 and (record[:,0]==109).all()
    assert (record[1:,2]==record[:-1,2]*.5).all()
    assert len(record)-1==readlog(root,"cut").count("Failed stationary equilibrium")
    spec = inputs("3_f_0_split")
    full = FullSearch(spec)
    o,solver = full.o,full.solver
    old = read(A/"step0108.bin",o).end.state
    pair = read(raw/"cut/step0109.bin",o)
    rows,work,_ = audit(spec,solver,old,recover(solver,old),pair.mid.state,pair.end.state)
    assert pair.target==106 and work["wall"]==0
    for i,stage in enumerate((pair.mid,pair.end)):
        rows[i].update(work)
        assert all(rows[i][k]<bound for k,bound in bounds.items())
        section(o,solver,old,stage,recover(solver,stage.state),not i)
    print("Failed full solves",len(record)-1,"accepted duration",pair.end.state.time-old.time,
          "identical native values",values)

    for name,parent in (("A",134),("C",58)):
        if not (raw/(name+"0")).exists():
            continue
        segment = name+"1" if (raw/(name+"1")).is_dir() else name
        if (raw/(segment+"-sleep")).is_dir():
            segment += "-sleep"
        restore_path = raw/segment/"restored.bin"
        count = match(restore_path,raw/name/f"step{parent:04d}.bin")
        assert "Retrying stationary correction" in readlog(root,segment)
        print("Pre-failure checkpoint",name,parent,count)
        final = raw/("pivot"+name)
        if final.exists():
            match(final/"restored.bin",restore_path)
            filename = f"step{parent+1:04d}.bin"
            count = match(final/filename,raw/name/filename)
            assert np.array_equal(ledger(final)[parent+1],ledger(raw/name)[parent+1])
            print("Final direct replay",name,parent+1,count,"identical values and work")

    for name,parent in (("A",398),("B",516),("C",224)):
        pilot = raw/(name+"-sleep")
        if pilot.is_dir():
            source = raw/(name+"2") if (raw/(name+"2")).is_dir() else raw/name
            restored = match(source/"restored.bin",pilot/f"step{parent:04d}.bin")
            print("Restored",name,parent,restored)
            key = f"{parent+1:04d}.bin"
            count = sum(match(raw/name/p.name,p) for p in pilot.glob("*"+key))
            assert count and np.array_equal(ledger(pilot)[parent+1],ledger(raw/name)[parent+1])
            print("Repeated after interruption",name,parent+1,count,"identical values and work")

    if (raw/"C2").is_dir():
        restore_count = match(raw/"C3/restored.bin",raw/"C2/step0364.bin")
        step_count = match(raw/"C/step0365.bin",raw/"C2/step0365.bin")
        assert np.array_equal(ledger(raw/"C")[365],ledger(raw/"C2")[365])
        print("Late C restore",restore_count,"repeated",step_count,"identical values and work")
        print("Combined correction parent",match(raw/"C/restored.bin",raw/"C3/step0389.bin"))


def windows_check(root,raw,names):
    A = raw/"A"
    records = []
    for name in names:
        parent,last = windows[name]
        folder = raw/name
        match(folder/"restored.bin",A/f"step{parent:04d}.bin")
        review = Review("A",folder,root/"checks"/name,A)
        try:
            review.run(parent+1,last)
        finally:
            review.write()
        full = review.full
        for j in range(parent+1,last+1):
            key = f"step{j:04d}.bin"
            actual,ref = (read(path/key,full.o) for path in (folder,A))
            assert np.array_equal(actual.ties,ref.ties) and actual.target==ref.target
            if name=="bridge":
                match(folder/key,A/key)
            if name=="veto":
                match(folder/f"{j}-before.bin",folder/f"{j}-after.bin")
                match(folder/f"{j}-before.bin",A/f"step{j-1:04d}.bin")
                match(folder/f"{j}-discarded.bin",A/key)
                match(folder/key,A/key)
            for phase in ("mid","end"):
                first,second = (getattr(p,phase) for p in (actual,ref))
                assert np.array_equal(first.labels,second.labels)
                a,b = first.state,second.state
                differences = {k:peak(getattr(a,k)-getattr(b,k)) for k in
                               ("time","d","theta","V","slip","travel","local","f")}
                differences["displacement"] = peak(a.u[:full.o.nu]-b.u[:full.o.nu])
                differences["birth"] = peak(a.birth[first.labels]-b.birth[first.labels])
                af,bf = (recover(full.solver,s) for s in (a,b))
                for k in ("A","T","tau","pressure",*storage):
                    differences[k] = peak(af[k]-bf[k])
                assert all(v<=limits[k] for k,v in differences.items()),(name,j,phase,differences)
                records.append(dict(run=name,step=j,stage=phase,
                                    mask=int(np.count_nonzero(first.lower!=second.lower)),**differences))
            assert peak(ledger(folder)[j]-ledger(A)[j])<1.e-9
        print("Passed",name,parent,last)
    save(root/"checks"/("direct-"+"-".join(names)+".csv"),records)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    root,raw = map(Path,sys.argv[1:3])
    if sys.argv[3:]:
        windows_check(root,raw,sys.argv[3:])
    else:
        controls(root,raw)
