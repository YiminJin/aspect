"""Restore the first accepted 0.25 s Stage 12D trial and test all free rows."""
import sys
from pathlib import Path
import numpy as np
from cases import table

here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/"nonuniform-normal-cuts"))
from independent import dofs
from audit import load,scatter

record = here/"data/rectangle.npz"


def archive(case):
    ids,fixed = dofs(16)
    fields = np.loadtxt(case/"fields-1-0.txt")
    cells = (fields[:,0]+16*fields[:,1]).astype(int)
    trial = np.zeros(len(fixed))
    trial[ids[cells]] = fields[:,2:24]
    assert np.array_equal(trial[ids[cells]],fields[:,2:24])
    assert np.all(trial[fixed]==0)
    m = 33*17
    trial = np.r_[trial[:2*m].reshape(2,m).T.ravel(),trial[2*m:]]
    np.savez_compressed(record,trial=trial,cut=np.loadtxt(case/"columns-1-0.txt"),
                        labels=np.loadtxt(case/"stations-1-0.txt"),ages=np.loadtxt(case/"ages-1-0.txt"),
                        step=np.loadtxt(case/"accepted.txt")[0])


def compare(directory):
    reference = np.load(record)
    intact,correction,_,_ = np.loadtxt(directory/"aligned.rows")
    external = load(16,55.e6)
    rhs = np.stack([scatter(a,2) for a in np.moveaxis(external,2,0)],axis=2)
    rhs[[0,-1]] = 0.
    rhs[:,[0,-1]] = 0.
    rhs = np.r_[rhs.ravel(),np.zeros(17*9)]
    cuts = np.loadtxt(directory/"aligned.cuts")
    labels = np.loadtxt(directory/"aligned.labels")
    step = np.loadtxt(directory/"aligned.steps")
    peak = lambda x:np.max(abs(x))
    row = dict(free_norm=np.linalg.norm(intact+correction-rhs),previous_norm=reference["step"][4],
               omitted=np.linalg.norm(intact-rhs),double_intact=np.linalg.norm(2*intact+correction-rhs),
               sign_reversed=np.linalg.norm(intact-correction-rhs),
               V_m_s=peak(cuts[:,3]-reference["cut"][:,5]),
               f_Pa=peak(cuts[:,4]-reference["cut"][:,6]),T_s=peak(cuts[:,5]-reference["cut"][:,2]),
               W_m_s=peak(labels[:,2]-reference["labels"][:,5]),
               age_s=peak(labels[:,4]-reference["ages"]),work_J_m=abs(step[4]-reference["step"][6]))
    print(row)
    table(directory.parent/"measure/aligned.csv",[row])
    assert row["free_norm"]<1.e-13 and min(row["omitted"],row["double_intact"],row["sign_reversed"])>1.e-9


if __name__=="__main__":
    mode,folder = sys.argv[1:]
    if mode=="archive":
        archive(Path(folder))
    elif mode=="prepare":
        np.savetxt(Path(folder)/"trial.txt",np.load(record)["trial"],fmt="%.17g")
    elif mode=="compare":
        compare(Path(folder))
    else:
        raise ValueError(mode)
