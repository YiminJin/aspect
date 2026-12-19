"""Check native identities, rejections, line measures and failure detection."""
from pathlib import Path
import argparse
import numpy as np
from check20a import FullSearch, inputs, read, recover, peak, wide, G, save, virgin, audit


def match(first, second):
    a,b = [np.fromfile(path,wide) for path in (first,second)]
    assert np.array_equal(a,b), (first,second,peak(a-b))
    return len(a)


def geometry(folder,o):
    raw = np.vstack([np.loadtxt(file) for file in folder.glob("geometry*.txt")])
    idx,cut,row,x,xi,eta,ds,dr = raw[raw[:,0].argsort()].T
    n = 4*o.ny
    assert np.array_equal(idx,np.arange(n*o.ns))
    assert (cut==idx//n).all() and (row==(idx%n)//4).all()
    assert o.ns==304 and np.array_equal(np.flatnonzero(np.bincount(o.x.cell)==16),[13,22])
    assert set(np.bincount(o.x.cell))=={8,16}
    x0 = o.x.edges[o.x.cell[cut.astype(int)]]
    assert peak(x0+xi*o.x.h-x)<1.e-14
    assert peak(np.tile(o.y.x,o.ns)-(o.y.edges[row.astype(int)]+eta*o.y.h))<1.e-14
    assert peak(x-np.repeat(o.x.x,n))<1.e-14
    assert peak(ds/np.repeat(o.ds,n)-1)<1.e-12
    assert peak(dr/np.tile(o.y.w,o.ns)-1)<1.e-12
    assert abs(ds@dr-.375)<1.e-14
    # Arbitrary signed test with both normal flanks. The transpose uses
    # physical area and the same projected engineering shear on the FE side.
    force = np.cos(7*o.x.x)+np.sin(19*o.x.x)
    displacement = np.cos(np.arange(o.nu))
    shear = o.B[:,:o.nu]@displacement
    volume = np.repeat(force,n)*ds*dr
    first = volume@shear.reshape(n,o.ns).T.ravel()
    second = displacement@(o.B[:,:o.nu].T@(o.w*force[o.station]))
    relative = abs(first-second)/np.linalg.norm(volume)/np.linalg.norm(shear)
    assert relative<1.e-11
    print("Owned samples, ds dr, relative work transpose",len(idx),ds@dr,relative)


def negative_controls(folder,full):
    o = full.o
    current = read(folder/"step0088.bin",o)
    previous = read(folder/"step0087.bin",o)
    following = read(folder/"step0089.bin",o)
    old = current.end.state
    def age():
        from dataclasses import replace
        mid = following.mid.state
        theta = mid.theta.copy()
        theta[following.mid.labels[0]] += mid.time-old.time
        audit(full.solver.spec,full.solver,old,recover(full.solver,old),replace(mid,theta=theta),following.end.state)

    def missing():
        reduced = current.pending[1:]
        _,rows,_ = virgin(o,current.end,recover(full.solver,old)["phase"])
        assert np.array_equal(np.unique(rows//9%o.nx),reduced)

    def face():
        from chart import density,ell
        jump,mean,w,penalty = o.faces[0]
        # Remove the consistency term involving the derivative of the test.
        corrupted = current.end.rows+2*density*ell**2*(mean.T@(w*(jump@old.d)))
        direct = recover(full.solver,old)["phase"]
        assert peak((corrupted-direct)/o.mass)<1.e-12

    for label,inject in (("premature aging",age),("missing grant",missing),("omitted face term",face)):
        try:
            inject()
        except AssertionError as failure:
            print(("Detected "+label+" "+str(failure)[:100]).rstrip())
        else:
            raise ValueError("Undetected "+label)
    assert previous.end.state.time<old.time


def check_limit():
    # Fixed zero inventory and a nonuniform damage ray. Do not evaluate
    # f at zero capacity. The signed finite-duration rest value is zero.
    from chart import magnitude
    z,w = np.polynomial.legendre.leggauss(4)
    v = (1-z)**2
    Z = .002+.001*z
    limit = G*((w*v)@Z)/(w@v)
    errors = []
    for e in (1.e-4,1.e-8,1.e-12):
        d = e*v
        H = magnitude*d*(1+d)/(1-d)**2
        F = H/(1+H)
        errors.append(abs((w*F)@Z/((w@F)/G)/limit-1))
    assert errors[2]<1.e-11 and all(a>b for a,b in zip(errors,errors[1:]))
    print("Prescribed zero-inventory limit Pa, relative errors",limit,errors)


def compare_archive(main, other):
    files = sorted(main.glob("*.bin"))
    assert len(files)==113 and {p.name for p in files}=={p.name for p in other.glob("*.bin")}
    for path in files:
        match(path,other/path.name)
    for name in ("work.txt","sections.txt"):
        assert (main/name).read_bytes()==(other/name).read_bytes()
    print("Identical numeric native records",len(files),"and text budgets and sections")


def check_brackets(folder, oracle, full):
    import csv
    with (oracle/"events.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    for j in (88,105):
        accepted = read(folder/f"step{j:04d}.bin",full.o)
        high = read(folder/f"high{j:04d}.bin",full.o)
        records = [r for r in rows if int(r["step"])==j]
        assert np.array_equal(accepted.ties,[int(r["row"]) for r in records])
        with np.load(oracle/f"high{j}.npz") as reference:
            assert np.array_equal(high.end.labels,reference["labels"])
            assert abs(high.end.state.time-reference["end_time"])<1.e-12
            print("High clocks",j,high.end.state.time,reference["end_time"])
        for trial in (high,read(folder/f"rejected{j:04d}.bin",full.o)):
            for stage in (trial.mid,trial.end):
                fields = recover(full.solver,stage.state)
                assert peak((fields["phase"]-stage.rows)/full.o.mass)<1.e-12
                assert max(fields["momentum"],fields["divergence"])<1.e-13
                assert fields["gauge_Pa"]<1.e-5
                assert np.array_equal(accepted.end.labels,stage.labels)
                assert peak(full.o.integral(fields["A"])-stage.state.slip)<1.e-15


def main(root,oracle,repeat):
    full = FullSearch(inputs("3_f_0_split"))
    reference = root/"direct2"
    geometry(reference,full.o)
    check_brackets(reference,oracle,full)
    if repeat:
        compare_archive(reference,repeat)
    negative_controls(reference,full)
    check_limit()
    fields = np.loadtxt(root/"fd1/fields.txt")
    assert np.all(fields<[1.e-12,1.e-5,1.e-14])
    print("ASPECT velocity, pressure and phase errors",*fields)
    fd = np.loadtxt(root/"fd1/fd.txt")
    assert fd.shape==(12,7) and (fd[:,5:]>0).all()
    assert fd[1::2,3:5].max()<1.e-8
    assert fd[fd[:,1]==2][1::2,3:5].max()<.02*fd[fd[:,1]==2][::2,3:5].max()
    signed = np.loadtxt(root/"fd1/signed.txt")
    assert np.array_equal(signed[:,0],signed[:,1]) and (signed[:,3]>0).all()
    assert np.array_equal(signed[:,2],-signed[::-1,2]) and signed[2,2]==0
    print("FD maximum fine difference",fd[1::2,3:5].max(),"rest slope",signed[2,3])
    for run,source,parent in (("earlympi","direct2",40),("fd1","direct2",76),
                              ("veto","direct2",87),("krylov","direct2",87),
                              ("pending2","direct2",88),("formed1","pending2",89),
                              ("secondK","direct2",104)):
        count = match(root/run/"restored.bin",root/source/f"step{parent:04d}.bin")
        print("Restored",run,parent,count)
    for j in (88,89):
        folder = root/"veto"
        target = reference/f"step{j:04d}.bin"
        match(folder/f"{j}-before.bin",folder/f"{j}-after.bin")
        match(folder/f"{j}-before.bin",reference/f"step{j-1:04d}.bin")
        match(folder/f"{j}-discarded.bin",target)
        match(folder/f"step{j:04d}.bin",target)
        print("Veto and retry identical",j)
    for j in (88,105):
        rejected = read(reference/f"rejected{j:04d}.bin",full.o)
        before = read(reference/f"step{j-1:04d}.bin",full.o)
        low = read(reference/f"step{j:04d}.bin",full.o)
        assert rejected.retry>0 and before.end.state.time+rejected.retry==low.end.state.time
        assert np.array_equal(before.end.labels,rejected.end.labels)
        assert virgin(full.o,rejected.end,recover(full.solver,rejected.end.state)["phase"])[0]<0
        assert not len(rejected.pending) and len(low.pending)==2
        print("Original proposal failed at",rejected.end.state.time,"accepted",low.end.state.time)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("oracle",type=Path)
    parser.add_argument("--repeat",type=Path)
    args = parser.parse_args()
    main(args.root,args.oracle,args.repeat)
