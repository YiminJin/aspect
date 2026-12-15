"""Independent area vs line inventory test on three formed segments."""
from pathlib import Path
import sys
import numpy as np
from endpoint_check import save

root = Path(sys.argv[1])
x, w = np.polynomial.legendre.leggauss(8)
s = (np.arange(3)[:, None] + (1+x)/2).ravel()
basis = np.maximum(0., 1-abs(s[:, None]-np.arange(4)))
ds = np.tile(w/2, 3)
dz = w/4
mass = basis.T @ (ds[:, None]*basis)
area = ds[:, None]*dz
G = (1.e6*(1+.3*s))[:, None]
results = []


def fractions(d):
    h = 24*d*(1+d)
    g = (1-d)**2
    return h/(g+h), g/(g+h)


def test(case, sign):
    force = sign*np.array([1., -3., 7., -8.])
    f = (basis@force)[:, None]
    strength = sign*(10+4*s)[:, None]
    d = (.15+.025*s[:, None])*(1+x)
    if case == "partial":
        d[s < 1] = 0
    elif case == "empty":
        d[:] = 0
    elif case == "contrast":
        d[s < 1] *= 1.e-15
    elif case == "vanish":
        d *= 1.e-21
    elif case == "large":
        strength *= 1.e15
    F, g = fractions(d)
    # Compatible exact columns with constant total shear at fixed s.
    shear = np.broadcast_to(strength+f, d.shape)
    a = F/g*strength/G
    strain = a+shear/G
    restored = F*(strain-f/G)
    recovered = g*G*strain+F*f
    np.testing.assert_allclose(recovered, shear, atol=2.e-14, rtol=1.e-14)
    np.testing.assert_allclose(restored, a, rtol=2.e-14)
    weighted = basis.T @ (np.sum(area*F/G, axis=1)[:, None]*basis)
    moment = lambda y: basis.T @ np.sum(area*y, axis=1)
    U = np.linalg.solve(mass, moment(a))
    right = moment(F*strain)-mass@U
    # These pointwise residuals are available only with a retained native pair.
    shifted = moment(F*shear/G-g*a)
    rank = np.linalg.matrix_rank(weighted)
    cond = np.linalg.cond(weighted)
    values = [np.nan, np.nan]
    if rank == 4:
        values = [max(abs(np.linalg.solve(weighted,rhs)-force)) for rhs in (right,shifted)]
        if case in ("full", "vanish"):
            assert max(values) < 1.e-12
    if case == "partial":
        assert rank == 3 and not np.any(weighted[0])
    # Same Z, phase and total strain, opposite reaction. Check the original
    # inventory, including a left-null perturbation on unobserved vertices.
    delta = F*(strain+f/G)-restored
    mismatch = right-weighted@force
    results.append(dict(case=case, sign=sign, rank=rank, condition=cond,
                        capacity=np.linalg.norm(weighted,np.inf),
                        retained_force_row_m2=max(abs(mismatch)), delta_a=np.max(abs(delta)),
                        direct_Pa=values[0], shifted_Pa=values[1],
                        weak_Pa=np.max(abs((recovered-shear)@np.column_stack([w,w*x]))),
                        inventory_gap_m2=max(abs(moment(delta)))))


def roundtrip(name):
    folder = root/name
    data = np.loadtxt(folder/"states").reshape(-1,256,13,3)
    phase = np.loadtxt(folder/"input",skiprows=1,max_rows=256)
    xi = np.r_[x,-1.,-.51,0.,.39,1.]
    r = (1+xi)/2
    F,g = fractions(phase@np.array([(1-r)**2,2*r*(1-r),r*r]))
    design = np.array([np.ones_like(xi),xi])
    fit = np.linalg.pinv(design[:,:8])@design
    errors = []
    for fields, state in zip(data,np.loadtxt(folder/"summary")):
        z,old_a,old_t = fields.T.swapaxes(1,2)
        f = state[7]
        # Preserve the two independent affine coefficients across writes.
        coefficients = np.linalg.lstsq(design[:,:8].T,z[:,:8].T,rcond=None)[0]
        for _ in range(64):
            coefficients = np.frombuffer(coefficients.tobytes(),float).reshape(2,-1)
            field = coefficients.T@design
            a = F*(field-f/1.e6)
            t = g*1.e6*field+F*f
        np.testing.assert_allclose(field,z[:,:8]@fit,atol=1.e-15)
        errors.append([np.max(abs(a-old_a)),np.max(abs(t[:,:8]-old_t[:,:8])),
                       np.max(abs(t[:,8:]-old_t[:,8:]))])
    e = np.max(errors,axis=0)
    assert e[0]<1.e-14 and max(e[1:])<1.e-10
    print(name, "64 binary reads per endpoint, a, native and off-rule Pa", e)


for case in ("full","partial","empty","contrast","vanish","large"):
    for direction in (1,-1):
        test(case,direction)
save(root/"measure/inventory.csv",results)
for case in ("quiet","signed","reverse"):
    roundtrip(case+"-128")
F,g = fractions(np.array([0.,1.e-30,.5,1.-1.e-12,np.nextafter(1.,0.),1.]))
assert F[0]==0 and g[-1]==0 and F[-1]==1 and g[-2]>0 and F[1]>0
assert (g*1.e6*.2+F*3.)[-1] == 3.
