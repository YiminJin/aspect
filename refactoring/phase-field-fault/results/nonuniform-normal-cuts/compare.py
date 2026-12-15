"""Keep independently solvable discrete systems distinct from accepted steps."""
from pathlib import Path
import sys

import numpy as np

import independent
import reference as r
from audit import Trial, read, cell_data, moments, peak, table
from damage import metrics, damage


def condensed(case,precision):
    n,e,q,_,_ = np.loadtxt(case/"case.txt",dtype=int)
    a = float((case/"amplitude").read_text())
    panels = int((case/"panels").read_text())
    r.amplitude = a
    answers = {}
    V = F = Z = ratio = np.nan
    try:
        record = []
        vertices,fields,answers = independent.solve(n,e,q,panels,a,record)
        precision.extend(dict(case=case.name,**item) for item in record)
        if (case/"vertices-1-0.txt").exists():
            V,F = np.max(abs(vertices-read(case,"vertices")[:,:2]),axis=0)
            Z = peak(fields[:,:18]-cell_data(case,"fields",n)[:,:,:18].reshape(-1,18))
    except (ArithmeticError,np.linalg.LinAlgError) as exc:
        print(case.name,exc,flush=True)
    if (case/"inner.txt").exists():
        # A failed line search may leave force at its last discarded
        # candidate. Recompute both equations at the logged retained rates.
        last = np.loadtxt(case/"inner.txt",ndmin=2)[-1]
        b,v,_ = last[2:].reshape(-1,3).T
        x,w = independent.stations(e,panels)
        N = moments(x,e)
        s,ds = r.split(.125,.875,np.arange(n+1)/n,q)
        W = moments(s,e)
        M = .75/(6*e)*(np.diag([2]+[4]*(e-1)+[2])+np.diag(np.ones(e),1)+np.diag(np.ones(e),-1))
        f = np.linalg.solve(M,N.T@(w*r.resistance(N@v,r.incoming(x))))
        ratio = peak(M@v+r.C*W.T@(ds*(W@f))-b)/(1.e-12*peak(b))
    row = dict(case=case.name,accepted=int((case/"accepted.txt").exists()),n=n,edges=e,
               stations=e*8*panels,order=q,amp_MPa=a/1.e6,delta_V_m_s=V,delta_f_Pa=F,delta_z_m=Z,
               last_inner_ratio=ratio)
    for key in ("balance","law","iterations","solve_residual","instant_law","rounded_law","instant_m_s",
                "instant_iterations","work_J_m"):
        row[key] = answers.get(key,np.nan)
    # Compare at common physical x even when the Simulator rejected the step.
    if answers:
        s,ds = r.split(.125,.875,np.r_[np.linspace(.125,.875,e+1),np.linspace(.125,.875,101)],20)
        v,f = (moments(s,e)@vertices).T
        v0,f0 = r.physical(s)
        row.update(reference_rate_rms_m_s=np.sqrt(ds@((v-v0)**2)/.75),
                   reference_force_rms_Pa=np.sqrt(ds@((f-f0)**2)/.75))
    else:
        row.update(reference_rate_rms_m_s=np.nan,reference_force_rms_Pa=np.nan)
    return row


def compare(root):
    assembly,errors,actions = [],[],[]
    for file in sorted(root.glob("*/cost")):
        case = file.parent
        if not (case/"fields-1-0.txt").exists() or case.name in ("retry","slow-retry","two"):
            continue
        trial = Trial(case)
        row = trial.equilibrium()
        if trial.returned:
            ledger = np.loadtxt(case/"accepted.txt",ndmin=2)[0]
            row["energy_J_m"] = ledger[9]-ledger[8]-ledger[6]
            assert abs(row["residual"]-ledger[4])<2.e-16
            assert row["accepted_age_s"]<1.e-12
            assert row["end_stress_Pa"]<3.e-6
        else:
            row["energy_J_m"] = np.nan
        assert row["load_m_s"]<1.e-16 and row["phase_J_m"]<1.e-10
        assert row["label_rate_m_s"]<1.e-14 and row["end_inventory"]<1.e-16
        assert row["continuity"]<1.e-15 and row["law"]<1.e-6
        assembly.append(row)
        if trial.scale==1 and case.name not in ("fd","history","mild-fd"):
            errors.append(metrics(trial,row))
            actions.extend(damage(trial))
    out = root/"measure"
    table(out/"equations.csv",assembly)
    table(out/"accuracy.csv",errors)
    table(out/"damage.csv",actions)


if __name__=="__main__":
    root = Path(sys.argv[1])
    if sys.argv[2]=="nodal":
        rows,precision = [],[]
        for f in sorted(root.glob("*/cost")):
            case = f.parent
            if np.loadtxt(case/"case.txt",dtype=int)[3]==0:
                rows.append(condensed(case,precision))
                table(root/"measure/condensed.csv",rows)
                if precision:
                    table(root/"measure/rounding.csv",precision)
    else:
        compare(root)
