"""Compare unbroken ASPECT histories against native cold replays."""
import numpy as np
from bracket import identical
from check_entry import root, Plane, read, table, recover, compare, checks, peak, ledger

if __name__=="__main__":
    o = Plane(samples=root/"rising/stage/geometry0.txt")
    main = root/"rising/stage"
    results = []
    for case,start in (("serial",102),("mpi",102),("parallel",100),("shorter",102)):
        folder = root/case/"stage"
        restored = identical(folder/"restored.bin",main/f"step{start:04}.bin")
        initial = read(folder/"restored.bin",o)
        assert len(initial.pending)==(196 if start==102 else 0)
        if case=="shorter":
            # The cap discarded the original first outgoing proposal.
            times = np.loadtxt(folder/"attempts.txt")
            assert times[0,0]==times[1,0]==103 and times[0,1]>times[1,1]
            accepted = read(folder/"step0103.bin",o)
            assert len(accepted.mid.keys)==260 and accepted.mid.s.time<times[1,1]
            assert np.all(accepted.mid.s.birth[initial.pending]==initial.end.s.time)
            continue
        for j in range(start+1,105):
            path = f"step{j:04}.bin"
            if case=="serial":
                identical(folder/path,main/path)
            pair,ref = [read(f/path,o) for f in (folder,main)]
            assert pair.target==ref.target and np.array_equal(pair.pending,ref.pending)
            assert np.array_equal(pair.ties,ref.ties)
            for k,(side,base) in enumerate(((pair.mid,ref.mid),(pair.end,ref.end))):
                assert np.array_equal(side.keys,base.keys)
                s,r = side.s,base.s
                assert s.time==r.time and np.array_equal(s.birth,r.birth)
                metrics = compare(o,s,r,recover(o,s),recover(o,r))
                record = dict(run=case,step=j,stage=k,restored=restored,
                              ledger=peak(ledger(folder)[j]-ledger(main)[j]),
                              reactions=peak((side.rows-base.rows)/o.mass),
                              masks=sum(side.lower!=base.lower),**metrics)
                checks(record)
                assert record["reactions"]<1.e-12
                results.append(record)
    table(root/"restart.csv",results)
