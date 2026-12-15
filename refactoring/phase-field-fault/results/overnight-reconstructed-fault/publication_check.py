"""Match native state, weak equilibrium, original physical rows and restart by coordinates."""
from pathlib import Path
import re
import sys
import numpy as np

from endpoint_check import G, save
from publication import phase_test, width, nodes, weights, dy

root = Path(sys.argv[1]).resolve()
results = []


def read(folder, i):
    tables = []
    for file in sorted(folder.glob(f"step-{i}-*.txt")):
        with file.open() as stream:
            clock = np.fromstring(stream.readline(),sep=" ")
            table = np.loadtxt(stream)
        legs = folder/("legs.txt" if file.stem.endswith("-0") else "legs-1.txt")
        records = np.loadtxt(legs).reshape(-1,2,len(table),20)
        # Last two solved attempts are the two accepted steps, except on restart.
        index = -1 if i==2 else -2
        before, after = records[index]
        np.testing.assert_allclose(table[:,2], before[:,2], rtol=1.e-13)
        np.testing.assert_allclose(table[:,3:7],before[:,[16,15,17,18]],atol=1.e-15)
        np.testing.assert_allclose(table[:,11:15],after[:,[16,15,17,18]],atol=1.e-15)
        tables.append(np.column_stack([before,table[:,3:],after]))
    data = np.vstack(tables)
    return clock, data[np.lexsort((data[:,1],np.round(data[:,0],12)))]


def examine(case, folder, reference, has_law):
    state = np.loadtxt(reference/"states").reshape(-1,256,13,3)
    expected = np.loadtxt(reference/"summary")
    trials = np.loadtxt(folder/"trial.txt",ndmin=2) if (folder/"trial.txt").exists() else None
    previous = None
    text=(folder/"run.log").read_text()
    final = [float(x) for x in re.findall(r"mechanics ([^,]+), projected phase",text)]
    work = [int(n) for n in re.findall(r"prescribed_solves=(\d+)",text)]
    # Each solved attempt starts at iteration zero, including the rejected one.
    starts = [i for i,n in enumerate(re.findall(r"Midpoint iteration (\d+)",text)) if n=="0"]
    last = [final[j-1] for j in starts[1:]+[len(final)]]
    costs = np.loadtxt(folder/"cost") if (folder/"cost").exists() else [1,0.,0.]
    rows=[]
    audit=folder.name.startswith("audit-")
    for i in ((2,) if case=="restart" else (1,2)):
        header, data = read(folder, i)
        time, dt, left, right, accepted, slip, f, age = header
        assert len(data)==32768
        leg = data[:, :20]
        before, raw, end = np.split(data[:,20:32],3,axis=1)
        if previous is not None:
            np.testing.assert_array_equal(leg[:,10:14],previous[:,[1,0,2,3]])
        previous=end
        w = leg[:,2]/width
        cell = np.floor(leg[:,1]/dy).astype(int)
        q = np.argmin(abs((leg[:,1]/dy-cell)[:,None]-(nodes+1.)/2),axis=1)
        expected_z, expected_a, expected_t = state[i,cell,q].T
        t,a,signed,absolute = end.T
        mid = phase_test(leg,.5*(raw[:,0]+before[:,0]),f)
        # Test both transverse Q2 stress moments in each horizontal column.
        columns = data[:,0].reshape(-1,256,8)
        assert np.max(np.ptp(columns,axis=(1,2)))<1.e-14
        balance = (t-w@t/.5).reshape(-1,8)
        weak = np.max(abs(balance@np.column_stack([weights,weights*nodes])))
        d=leg[:,7]
        H=24*d*(1+d)/(1-d)**2
        bulk=w@(t*t)/(2*G)
        spring=G/2*(w@np.divide(a*a,H,out=np.zeros_like(a),where=H>0))
        delta=a-before[:,1]
        reference_delta=expected_a-state[i-1,cell,q,1]
        v=(left+right)/2
        reaction=expected[i,7]
        age_error=0.
        if has_law:
            ages=np.loadtxt(folder/f"ages-{i}-0.txt")
            assert len(ages)==32
            age_error=max(abs(ages-expected[i,5]))
            if case=="pair":
                np.testing.assert_array_equal(ages,np.loadtxt(folder/f"ages-{i}-1.txt"))
        observed=trials[i-3] if trials is not None else [float("nan")]*11
        if trials is not None:
            assert abs(observed[0]-dt/2)<1.e-14 and abs(observed[2]-v)<1.e-14
        stress_ratio=max(abs(t-expected_t)/(1.e-10+1.e-9*abs(expected_t)))
        cut_ratio=observed[8]/(1.e-10+1.e-9*abs(f)) if (folder/"stations").exists() else ""
        variation=np.ptp(t.reshape(-1,256,8),axis=0).max()
        row=dict(case=folder.name if audit else case, step=i, time=time, dt=dt, velocity=v, f_mid=f, age=age,
                 signed=w@delta, local=w@abs(delta), inventory=w@a, line_error=w@delta-dt*v,
                 local_error=w@abs(delta-reference_delta), stress_error_Pa=max(abs(t-expected_t)),
                 strain_error=max(abs(a-expected_a)), weak_Pa=weak,
                 compatibility=max(abs(a-H*(t-reaction)/G)),
                 bulk=bulk, spring=spring, work=dt*f*v, max_age_error_s=age_error,
                 mid_row_min=mid["minimum"], free_fails=mid["fails"], projected=mid["kkt"],
                 f_end_error=observed[4]-reaction, instant_error=observed[5]-expected[i,8],
                 station_rate_gap=observed[7], station_force_gap=observed[8],
                 station_work_gap=dt*(observed[9]-f*v) if (folder/"stations").exists() else "",
                 residual_final=last[i-3], solves=work[i-3] if work else 0,
                 attempts=len(last), seconds=costs[1] if costs[1] else "",
                 peak_KiB=costs[3] if len(costs)>3 else "", max_stress_ratio=stress_ratio,
                 cut_ratio=cut_ratio, transverse_column_spread_Pa=variation)
        assert abs(row["line_error"])<1.e-13
        if has_law and case not in ("projection","transfer"):
            np.testing.assert_allclose([v,f,age],[expected[i,1],expected[i,2],expected[i,5]],
                                       atol=1.e-10,rtol=1.e-9)
            if audit:
                assert stress_ratio<1 and (cut_ratio=="" or cut_ratio<1), row
            if (folder/"stations").exists():
                assert abs(row["station_work_gap"])<1.e-10
            assert age_error<1.e-9 and row["local_error"]<1.e-12
        if not has_law:
            assert row["local"]<5.e-13 and mid["kkt"]<5.e-10
        results.append(row)
        rows.append(data)
    return np.array(rows)


def experiment(prefix):
    main=root/"coupled"
    for a,b,steps in [("reject","clean",[1,2]),("both","restart",[2])]:
        for i in steps:
            for field in ["step","ages"]:
                path=f"{field}-{i}-0.txt"
                assert (main/(prefix+a)/path).read_bytes()==(main/(prefix+b)/path).read_bytes()
    trial=np.loadtxt(main/(prefix+"reject")/"trial.txt")
    assert len(trial)==3 and trial[0,1]==trial[1,1] and trial[0,0]==2*trial[1,0]
    for case in ("projection","transfer","storage","recovery","both","pair","restart","clean","reject","reverse"):
        profile={"reverse":"reverse-128","clean":"retry-1","reject":"retry-1"}.get(case,"signed-128")
        data=examine(case,main/(prefix+case),root/profile,True)
        if case=="both":
            serial=data
        if case=="pair":
            print("MPI difference by physical coordinate",abs(serial-data).max(axis=(0,1)))
            np.testing.assert_allclose(serial,data,atol=1.e-10,rtol=1.e-9)


if __name__=="__main__":
    experiment("")
    experiment("audit-")
    for case in ("z","pair"):
        examine("quiet-"+case,root/"sims/compatible"/case,root/"quiet-128",False)
    save(root/"measure/simulator.csv",results)
