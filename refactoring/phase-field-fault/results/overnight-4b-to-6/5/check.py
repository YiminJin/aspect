"""Verify all accepted station histories and reconstruct the native section equations."""
from pathlib import Path
import csv
import sys

import numpy as np
from scipy.integrate import cumulative_simpson

root, dest = map(Path, sys.argv[1:])
plate, dc, damping, prestress, background = 1.e-9, .008, 4624440., 26546122.365133367, 5.e7
close = np.testing.assert_allclose


def save(file, rows):
    with (dest/file).open("w") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def advanced(age, rate, dt):
    x = dt*rate/dc
    return age*np.exp(-x)-dc/rate*np.expm1(-x)


def density(x, y):
    # AT1 first integral for peak .6. Factor out the removable endpoint zeros.
    theta = np.linspace(0., np.pi/2, 40001)
    phase = .6*np.cos(theta)**2
    dr = 40*(1-phase)/np.sqrt(1.5-phase)
    radius = cumulative_simpson(dr, x=theta, initial=0.)
    compliance = phase*(1+phase)/(1-phase)**2
    integral = 2*cumulative_simpson(dr*compliance, x=theta, initial=0.)[-1]
    distance = abs(np.sqrt(.75)*x+.5*(y-125))
    return np.interp(distance, radius, compliance, right=0.)/integral, integral


def section(name, step, dt, old, stations, first_fixed, native):
    points = np.concatenate([np.fromfile(root/f"{name}-tensor/points-{step}-{rank}.bin").reshape(-1,17)
                             for rank in range(2)])
    x, y, pressure, normal, xx, yy, xy, raw, closure, drive, stiffness, area, chi, index, xi, lift, side = points.T
    j = index.astype(int)
    weights = area*chi
    assert len(x)==101704 and (weights > 0.).all() and np.isfinite(points).all()
    assert (raw > 0.).all() and (closure > 0.).all()
    # Contract the tensor before any slip correction in the physical frame.
    shear_correction = .5*np.sqrt(.75)*(yy-xx)+.5*xy
    close(normal,-.75*xx-.25*yy-np.sqrt(.75)*xy,rtol=0.,atol=1.e-8)
    close(drive,prestress+shear_correction,rtol=0.,atol=2.e-8)
    close(background+pressure+normal, raw, rtol=0., atol=2.e-8)
    q = np.argmin(raw)
    close([x[q], y[q], raw[q]], [native["x_m"],native["y_m"],native["raw_Pa"]], rtol=0., atol=1.e-8)
    close(lift, plate, rtol=0., atol=0.)
    expected, integral = density(x,y)
    density_error = max(abs(chi-expected))
    assert density_error < 2.e-8, density_error
    close(stations[:,10], 120.1429512*integral, rtol=2.e-7)
    h = .5*(dt if step else 100.)
    modulus = 32038120320.
    close(stiffness,h*modulus/(1.+h*modulus/1.e26),rtol=1.e-14)

    def interpolate(values):
        return (1-xi)*values[j]+xi*values[j+1]

    def moments(field):
        return (np.bincount(j,weights*field*(1-xi),minlength=16)
                + np.bincount(j+1,weights*field*xi,minlength=16))

    # Independent Q1 projection and zero-end-flux Helmholtz filter.
    identity = np.eye(16)
    mass = np.column_stack([moments(interpolate(v)) for v in identity])
    project = lambda field: np.linalg.solve(mass,moments(field))
    gradient = np.diff(identity,axis=0)/np.diff(stations[:,1,None],axis=0)
    segment = np.bincount(j,weights*(side == 0),minlength=15)
    for s in (1,2):
        vertex = np.bincount(j+s-1,weights*(side == s),minlength=16)
        segment += .5*(vertex[:-1]+vertex[1:])
    filtered = mass+20.**2*(gradient.T*segment)@gradient
    coeff = np.linalg.solve(filtered,moments(pressure+normal))
    close(closure,background+interpolate(coeff),rtol=0.,atol=1.e-6)
    p, minus_nn = project(pressure), project(normal)
    close(stations[:,8],background+p+minus_nn,rtol=0.,atol=2.e-5)
    close(stations[:,9],background+coeff,rtol=0.,atol=2.e-5)

    rates = stations[:,4]
    rate = interpolate(rates)
    shear = drive-stiffness*chi*(rate-lift)
    close(stations[:,7],project(shear),rtol=0.,atol=2.e-5)
    stage_age = advanced(old,rates,.5*dt)
    age = np.exp(interpolate(np.log(stage_age)))
    friction = .01*closure*np.arcsinh(rate/2.e-6*np.exp((.6+.015*np.log(age/8000.))/.01))
    resistance = friction+damping*rate
    force = moments(shear-resistance)
    scale = moments(np.maximum(abs(drive),abs(resistance)))
    relative = max(abs(force[:first_fixed]/scale[:first_fixed]),default=0.)
    assert relative < 1.e-12, (step,relative)
    if name == "uniform":
        close(rate,plate,rtol=1.e-15)
        close(shear,drive,rtol=0.,atol=1.e-8)
    if step == 0:
        # Compare perturbations without treating a solved correction as zero.
        close(stations[:,7]-prestress,project(shear_correction-stiffness*chi*(rate-lift)),atol=2.e-5,rtol=0.)
        close(rates,plate,rtol=1.e-8)
    mechanical = dt*(weights@(rate*shear))
    dissipated = dt*(weights@(rate*resistance))
    reaction = dt*rates[first_fixed:]@force[first_fixed:]
    close(mechanical,dt*rates@mass@stations[:,7],rtol=1.e-12,atol=1.e-13)
    close(mechanical-dissipated,reaction,rtol=0.,atol=2.e-7)
    if name == "mixed" and step:
        assert abs(reaction) > 1.e-5
    for i in range(16):
        profiles.append(dict(case=name,step=step,time_s=native["time_s"],id=i,x_m=stations[i,2],y_m=stations[i,3],
                             prescribed=int(i>=first_fixed),rate_m_s=rates[i],age_s=stations[i,5],slip_m=stations[i,6],
                             shear_Pa=stations[i,7],raw_Pa=stations[i,8],filtered_Pa=stations[i,9],pressure_Pa=p[i],
                             minus_tau_nn_Pa=minus_nn[i],mid_age_s=stage_age[i],net_force_Pa_m=force[i]))
    return dict(q=len(x),density_error_m_inv=density_error,relative_free_force=relative,
                peak_drive_minus_prestress_Pa=max(abs(drive-prestress)),
                missed_lift_peak_Pa=max(stiffness*chi*lift),work_J_m=mechanical,rsf_and_damping_J_m=dissipated,
                radiation_J_m=dt*damping*(weights@rate**2),fixed_net_work_J_m=reaction,
                work_error_J_m=mechanical-dissipated-reaction)


def history(name):
    case = root/name
    folder = case/"output"
    costs = [f.read_text().split() for f in sorted(case.glob("*.cost"))]
    assert all(int(r[2]) == 0 for r in costs)
    summary = np.loadtxt(folder/"statistics",usecols=(0,1,2,3,7,13))
    assert summary.shape == (5,6)
    assert (summary[:,3] == 2750).all()
    first_fixed = {"uniform":0, "mixed":10}.get(name,16)
    records = np.genfromtxt(folder/"bp3-compression.txt",names=True,dtype=None,encoding="utf-8")
    assert (records["outcome"] == "accepted").all() and (records["cuts"] == 0).all()
    for region in ("band","bottom","surface"):
        data = records[records["region"] == region]
        assert len(data)==5 and min(data["raw_Pa"])>0
        for row in data:
            minima.append(dict(case=name,**dict(zip(records.dtype.names,row))))
    old = np.loadtxt(case/"historical-vertices.txt",skiprows=2)[:,3]
    slip = np.zeros_like(old)
    stations = []
    for step, (number,t,dt,_,corrections,krylov) in enumerate(summary):
        native = records[records["region"] == "band"][step]
        assert number == step == native["step"]
        close([t,dt],[native["time_s"],native["dt_s"]],rtol=1.e-12)
        dt = native["dt_s"]
        path = folder/f"fault-profile-{step:07d}.txt"
        close(float(path.read_text().splitlines()[0].split()[-1]),native["time_s"],rtol=0.,atol=0.)
        if name in ("bp-ref","split"):
            assert path.read_bytes() == (root/"free/output"/path.name).read_bytes()
            assert (folder/"bp3-compression.txt").read_bytes() == (root/"free/output/bp3-compression.txt").read_bytes()
        a = np.loadtxt(path,skiprows=3)
        assert a.shape == (16,11) and np.isfinite(a).all() and (a[:,4:6] > 0.).all() and (a[:,8:10] > 0.).all()
        close(a[:,0], np.arange(16))
        close(a[:,4][first_fixed:],plate,atol=0.,rtol=0.)
        slip += dt*a[:,4]
        close(slip,a[:,6],rtol=2.e-14)
        close(advanced(old,a[:,4],dt),a[:,5],rtol=2.e-14)
        extra = {}
        if name in ("free","uniform","mixed"):
            extra = section(name,step,dt,old,a,first_fixed,native)
        steps.append(dict(case=name,ranks=costs[0][0],wall_total_s=sum(float(r[1]) for r in costs),step=step,
                          time_s=native["time_s"],dt_s=dt,newton=int(corrections),krylov=int(krylov),cuts=native["cuts"],
                          peak_m_s=max(a[:,4]),min_age_s=min(a[:,5]),max_slip_m=max(a[:,6]),min_raw_Pa=min(a[:,8]),**extra))
        old = a[:,5]
        stations.append(a)
    return np.stack(stations)


steps, minima, profiles = [], [], []
states = {name:history(name) for name in ("free","mixed","uniform","bp-ref","split","serial","coarse","half")}
save("steps.csv",steps)
save("stations.csv",profiles)
save("compression.csv",minima)
serial_error = np.max(abs(states["serial"]-states["free"]),axis=(0,1))
print("Serial maxima by profile column",serial_error)
assert (serial_error <= [0,0,0,0,1.e-20,1.e-8,1.e-17,2.e-5,2.e-5,2.e-5,0]).all()
comparison = []
for i in (1,2):
    # Midpoint rate and tractions need the mean of two bracketing midpoints.
    coarse = states["coarse"][i]
    fine = states["half"][2*i]
    midpoint = .5*(states["half"][2*i-1]+fine)
    differences = abs(coarse-midpoint)
    comparison.append(dict(endpoint_s=i*1600,stage_s=i*1600-800,
                           rate_m_s=max(differences[:,4]),shear_Pa=max(differences[:,7]),
                           raw_Pa=max(differences[:,8]),closure_Pa=max(differences[:,9]),
                           age_s=max(abs(coarse[:,5]-fine[:,5])),slip_m=max(abs(coarse[:,6]-fine[:,6]))))
save("refinement.csv",comparison)
