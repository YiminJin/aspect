"""Compare the C++ native histories against the independent global FE calculation."""
from pathlib import Path
import sys
import gmpy2 as mp
import numpy as np
from wall_solution import operator, propagate, loads, factors, G, h, precision, target
from phase import save, maximum
import rows


def states(root, name):
    stations = np.loadtxt(root/(name+".stations"), dtype=precision)
    points = np.loadtxt(root/(name+".native"), dtype=precision).reshape(len(stations), -1, 6)
    return stations, points


def reference_state(data, name):
    cut = operator(data)
    t, A, T = data["t"], data["A"], data["T"]
    momentum, reaction = cut.stress_rows(t)
    strain = t/G+A
    affine = maximum(strain-cut.project(strain))
    inventory = cut.w@cut.inventory(t,A)
    wall = cut.w@strain
    variance = cut.w@((t-T)**2/(2*G))
    bulk = cut.w@(t**2/(2*G))
    spring = cut.storage(t,A)-bulk
    assert maximum(momentum)<1.e-13 and abs(reaction-T)<1.e-5 and abs(inventory)<1.e-16
    assert abs(cut.w@A-target)<1.e-16 and abs(wall-target-cut.s.length*T/G)<1.e-16
    assert abs(spring+variance-T*target/2)<1.e-9 and abs(bulk+spring-T*wall/2)<1.e-9
    assert (affine>1.e-13) == (name=="uniform")
    assert cut.upper*7.e11<1 and cut.H.min()==0
    if name != "uniform":
        wall_T, stress, shear = cut.absolute(target)
        assert abs(wall_T-T)<1.e-5 and maximum(t-stress)<1.e-5 and maximum(A-shear)<1.e-15
    else:
        stress, shear = t, A
    return dict(case=name, T_Pa=T, wall_m=wall, intact=sum(cut.H==0),
                slip_m=cut.w@A, c_m_Pa=cut.c, S_m_Pa=cut.S, bound_m_Pa=cut.upper, demand=cut.upper*7.e11,
                bulk_J_m2=bulk, spring_J_m2=spring, variance_J_m2=variance,
                spring_defect=spring+variance-T*target/2, wall_defect=bulk+spring-T*wall/2,
                momentum=maximum(momentum), reaction_Pa=reaction-T, inventory_m=inventory,
                affine=affine, delta_t_Pa=maximum(stress-t), delta_A=maximum(shear-A))


def wide_differences(original, actual, indices):
    """Measure differences after reduction before narrowing to long double."""
    lines = original.read_bytes().splitlines()
    count = len(lines)//10
    compared = actual.read_bytes().splitlines()
    assert len(compared)==count*len(indices)
    peaks = np.zeros(len(lines[0].split()))
    with mp.context(precision=113):
        for k, candidate in enumerate(compared):
            baseline = lines[count*indices[k//count]+k%count]
            if candidate != baseline:
                for j, (a,b) in enumerate(zip(candidate.split(),baseline.split())):
                    if a!=b:
                        peaks[j] = max(peaks[j], float(abs(mp.mpfr(a)-mp.mpfr(b))))
    return peaks


def continuation(runs, name):
    defects = []
    for mode, suffix, indices in (("two","",list(range(10))),("resumed",".resumed",[1,6,8])):
        x,y = [wide_differences(runs/"serial"/(name+ext), runs/"parallel"/(name+suffix+ext), indices)
               for ext in (".stations",".native")]
        assert maximum(x)<1.e-18 and maximum(y)<1.e-18
        assert y[0]==y[1]==0
        defects.append(dict(case=name,mode=mode,steps=len(indices),age_s=x[0],slip_m=x[1],
                            force_Pa=x[4],work_J_m2=x[6],stress_Pa=y[2],
                            shear=y[3],travel_m=x[2],absolute=y[5]))
    return states(runs/"serial",name), defects


def motion(data, name, stations, points, ledger):
    cut = operator(data)
    t, A = data["t"], data["A"]
    e0 = cut.storage(t,A)
    offset = cut.w@(t/G+A)
    assert offset>0 and not np.any(points[:,cut.H==0,3:])
    assert np.all(points[:,:,:2]==points[0,:,:2])
    for actual, expected in zip(points[0].T[2:],(t,A,A,data["absolute"])):
        np.testing.assert_array_equal(actual, expected)
    assert maximum(points[0,:,0]-cut.s.P@data["D"])<1.e-16
    assert maximum(points[0,:,1]-cut.F)<1.e-16
    assert np.array_equal(stations[0,:3],[1,target,data["travel"]]) and not stations[0,3:].any()

    for step, ref in enumerate(propagate(data),1):
        parent = 0 if step==7 else step-1
        old_t, old_A = points[parent,:,2:4].T
        _, F, t, A, signed, absolute = points[step].T
        age, slip, travel, rate, force, middle, work, energy, ee, re, ie, le, wall = stations[step]
        start = stations[parent]
        midpoint, Tm = cut.stress_rows((t+old_t)/2)
        endpoint, T = cut.stress_rows(t)
        inventory = cut.w@cut.inventory(t,A)
        old_f = cut.w@cut.inventory(old_t,old_A)/cut.c
        assert abs(inventory/cut.c-(2*force-old_f))<1.e-5
        assert maximum(midpoint)<1.e-13 and maximum(endpoint)<2.e-12
        assert abs(cut.w@A-slip)<1.e-16 and abs(cut.w@(t/G+A)-offset-wall)<1.e-16
        assert abs(energy+e0-cut.storage(t,A))<1.e-9
        assert maximum(signed-A)<1.e-18
        assert maximum(absolute-points[parent,:,5]-abs(A-old_A))<1.e-17
        assert abs(travel-start[2]-abs(slip-start[1]))<1.e-16
        line = work-start[6]
        area = force*(cut.w@(A-old_A))
        prescribed, storage, dissipation, pairing = ledger[step-1]
        assert abs(dissipation-line)<1.e-15 and abs(prescribed-storage-dissipation)<1.e-9
        assert abs(pairing)<=1.e-11*max(1.e-12,dissipation)
        wall_error = Tm*(wall-start[-1])-(energy-start[7])-line
        assert abs(wall_error)<1.e-9 and abs(ee)<1.e-5
        assert re<1.e-14 and ie<1.e-18 and le<1.e-14
        assert abs(line-area)<1.e-11*max(1.e-12,abs(line))
        assert abs(T-ref["T"])<1.e-5 and abs(slip-ref["slip"])<1.e-16
        assert maximum(t-ref["t"])<1.e-5 and maximum(A-ref["A"])<1.e-15
        assert abs(energy+e0-ref["energy"])<1.e-9
        if step<=len(loads):
            assert abs(wall-start[-1]-2*loads[step-1])<1.e-16
            assert abs(rate-ref["rate"])<1.e-16 and abs(force-ref["force"])<1.e-5
            assert max(abs(age-ref["age"]),abs(middle-ref["midpoint_age"]))<1.e-10
            assert abs(travel-ref["travel"])<1.e-16 and maximum(absolute-ref["absolute"])<1.e-15
            assert abs(line-2*h*rate*force)<1.e-18 and abs(work-ref["work"])<1.e-9
        if step<=4:
            assert abs(age-1-step/4)<1.e-10 and abs(middle-1-(step-.5)/4)<1.e-10
            assert maximum(t-data["t"])<1.e-5 and abs(energy)<1.e-9 and abs(wall)<1.e-16
            assert cut.w@abs(A-data["A"])<1.e-12 and abs(travel-target)<1.e-12
        if step>=7:
            assert abs(slip-factors[step-7]*target)<1.e-16 and force==work==0
        yield dict(case=name,step=step,wall_increment_m=wall,T_Pa=T,age_s=age,mid_age_s=middle,slip_m=slip,
                   travel_m=travel,rate_m_s=rate,f_Pa=force,work_J_m2=work,E_change_J_m2=energy,
                   stress_error_Pa=maximum(t-ref["t"]),shear_error=maximum(A-ref["A"]),
                   force_error_Pa=abs(force-ref.get("force",0)),rate_error=abs(rate-ref.get("rate",0)),
                   wall_error_J_m2=wall_error,area_minus_line_J_m2=area-line,wide_pairing_J_m2=pairing,
                   inventory_m=ie,
                   midpoint=maximum(midpoint),endpoint=maximum(endpoint),stress_change_Pa=maximum(t-data["t"]),
                   local_m=cut.w@abs(A-data["A"]))


def verify(folder, runs, out):
    out.mkdir()
    rows.audit(folder,runs,out)
    startup, evolution, checkpoint, tangent = [], [], [], []
    for path in sorted(folder.glob("*.npz")):
        name = path.stem
        data = np.load(path)
        startup.append(reference_state(data,name))
        if not name.startswith("matched"):
            continue
        serial, defects = continuation(runs,name)
        checkpoint.extend(defects)
        evolution.extend(motion(data,name,*serial,np.loadtxt(runs/"serial"/(name+".balance"))))
        differences = np.loadtxt(runs/"serial"/(name+".fd")).reshape(2,3,4)
        for step, values in enumerate(differences,5):
            assert maximum(values[-1,1:3])<1.e-11 and abs(values[-1,3])>1.e6
            assert np.all(abs(values[1:,1:3]) < .001*abs(values[:-1,1:3]))
            for delta, force, row, wrong in values:
                tangent.append(dict(case=name,step=step,delta_m=delta,relative_force=force,
                                    relative_row=row,sharp_force_error_Pa=wrong))
    for name, table in (("initial",startup),("history",evolution),("restart",checkpoint),("tangent",tangent)):
        save(out,name,table)
    print("Verified",len(startup),"incoming states,",len(evolution),"increments,",len(checkpoint),"MPI comparisons")


if __name__ == "__main__":
    verify(*map(Path,sys.argv[1:]))
