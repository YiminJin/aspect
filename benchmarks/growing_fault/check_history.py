"""Independent midpoint balance from the onecut mesh, stage velocity and native endpoints."""
import argparse
from pathlib import Path
import math
import json

import numpy as np

from compare import plane_tolerances, rows


def fracture_energy(patches, dx, penalty=10.):
    # Independent scalar energy, integrated once per interior face. Gauss(4)
    # is exact for every polynomial product here. Outward normal points from
    # the current cell to its positive-axis neighbor.
    ell, Kf = .25, 26.6666666667/((8/3)*.25)
    q, w = np.polynomial.legendre.leggauss(4)
    q, w = (q+1)/2, w/2
    def basis(x):
        return np.stack(((1-x)**2, 2*x*(1-x), x*x), axis=-1)
    def derivative(x):
        return np.stack((2*x-2, 2-4*x, 2*x), axis=-1)/dx
    def evaluate(p, x, y):
        return [np.einsum('...i,ij,...j->...', a, p, b) for a,b in
                ((basis(y),basis(x)), (basis(y),derivative(x)), (derivative(y),basis(x)))]
    energy = face_energy = 0.
    for (i,j), p in patches.items():
        phi, gx, gy = evaluate(p, q[None,:], q[:,None])
        energy += dx**2 * (w @ (phi+ell**2*(gx*gx+gy*gy)) @ w)
        for axis, neighbor in enumerate(((i+1,j),(i,j+1))):
            if neighbor not in patches:
                continue
            side = (np.ones_like(q),q) if axis==0 else (q,np.ones_like(q))
            other = (np.zeros_like(q),q) if axis==0 else (q,np.zeros_like(q))
            inside = evaluate(p,*side)
            outside = evaluate(patches[neighbor],*other)
            jump = inside[0]-outside[0]
            normal_sum = inside[1+axis]+outside[1+axis]
            face_energy += dx*ell**2*(w @ (penalty*9/dx*jump*jump-normal_sum*jump))
    return Kf*(energy+face_energy), Kf*face_energy


def check_linear_direction(stress, coordinates, area, phase, magnitude, GBh, length, angle, impedance):
    """Find the first-step maximum by differentiating the pointwise disk work."""
    delta = coordinates-np.array([1.4330127018922194,.75])
    kernel = np.maximum(0.,1-np.sum(delta**2, axis=1)/.5**2)**2
    n, d = magnitude*phase*(1+phase), (1-phase)**2
    fraction = n/(n+d)
    weight = area*kernel*(d/(n+d))**2
    width = length*math.cos(angle)
    U, W = (stress[:,1]-stress[:,0])/2, stress[:,3]

    def score(beta, truncate=False):
        a = 2*(math.pi/6+beta)
        t = U*math.sin(a)+W*math.cos(a)
        derivative = 2*(U*math.cos(a)-W*math.sin(a))
        full = area*fraction*(kernel if truncate else 1.)
        g = GBh*width/math.cos(beta)
        denom = g+impedance*np.sum(full)
        f = impedance*(full@t)/denom
        df = (impedance*(full@derivative)-f*g*math.tan(beta))/denom
        return weight@((t-f)**2), 2*weight@((t-f)*(derivative-df))

    grid = np.linspace(-math.pi/4, math.pi/4, 101)
    j = np.argmax([score(b)[0] for b in grid])
    if j==0 or j==len(grid)-1:
        raise ValueError('Direct pointwise score has no interior maximum')
    left, right = grid[j-1],grid[j+1]
    for _ in range(54):
        mid = (left+right)/2
        if score(mid)[1]>0:
            left = mid
        else:
            right = mid
    exact = (left+right)/2
    if abs(exact-angle)>3e-7:
        raise ValueError(f'Returned plane {angle} differs from independent maximum {exact}')
    print(f'  direct pointwise maximum {exact:.12g}, angle defect {angle-exact:.3g} rad, '
          f'full versus disk-only force score defect {score(angle,True)[0]-score(angle)[0]:.3g} Pa² m²')


def check_active_seed(step, area, strip, dt, plane, deformation, transported_tau,
                      transported_strain, parcel, old_phi, new_phi, parent,
                      sections, accepted_tau, accepted_strain, fields, ledger):
    """Hold the returned velocity, orientation and transported parent fixed.

    Solve the signed nine-strip RSF balance once for the actual midpoint
    phase and once for frozen phase. Only the former reconstructs the
    accepted trajectory. Use the parameters of the public 8 x 4 fixture.
    """
    from scipy.optimize import brentq

    h, G, eta = dt/2, 1e6, 1e8
    B = 1/(1+h*G/eta)
    magnitude = 2*G*(26.6666666667/((8/3)*.25))/1000**2
    weight = np.array([1., 1., 1., 2.])
    old_shear = 2*np.sum(transported_strain*plane*weight, axis=1)
    predictor = B*(transported_tau + 2*G*h*deformation)
    drive = np.sum(predictor*plane*weight, axis=1) + G*B*old_shear
    measure = area/sections['ds'][strip]

    def response(phi):
        c = magnitude*phi*(1+phi)
        fraction = c/(c+(1-phi)**2)
        free = np.bincount(strip, weights=measure*(fraction*drive/(G*B)-old_shear)/h)
        mobility = np.bincount(strip, weights=measure*fraction/(G*B*h))
        rates, forces = [], []
        for free_rate, M, age in zip(free, mobility, parent['age']):
            def traction(v):
                x = h*v/.01
                theta = age*math.exp(-x) + (h*(-math.expm1(-x))/x if x else h)
                return 200*.015*math.asinh(v/(2*.001)*math.exp((.6+.02*math.log(theta*.001/.01))/.015)) + 1000*v
            v = brentq(lambda speed: speed + M*traction(speed) - abs(free_rate),
                       0., abs(free_rate), xtol=1e-30)
            rates.append(math.copysign(v, free_rate))
            forces.append(math.copysign(traction(v), free_rate))
        stage_shear = fraction*(drive-np.array(forces)[strip])/G
        stage_tau = predictor - 2*G*(stage_shear-B*old_shear)[:,None]*plane
        coefficients = parcel.project(2*stage_tau - transported_tau)
        return np.array(rates), np.array(forces), parcel.evaluate(coefficients), stage_tau, coefficients

    v, f, tau, stage_tau, coefficients = response((old_phi+new_phi)/2)
    frozen_v, frozen_f, frozen_tau, _, _ = response(old_phi)
    # The independent cell projection uses y-fast tensor-product ordering.
    # ASPECT's DG field stores xx, yy and xy with x varying fastest.
    dg_error = 0.
    for cell, position in parcel.positions.items():
        published = np.array([[float(fields[cell,c,j]['value']) for c in parcel.stress_components]
                              for j in (0,3,6,1,4,7,2,5,8)])
        expected = coefficients[position][:, [0,1,3]]
        np.testing.assert_allclose(published, expected, rtol=1e-7, atol=1e-6, err_msg=cell)
        dg_error = max(dg_error, np.max(abs(published-expected)))
    raw_tau = 2*stage_tau - transported_tau
    # Elastic energy density is tau:tau/(4 G). Its change uses the full
    # plane-strain contraction, including zz and both symmetric shear entries.
    projection_energy = area @ np.sum((tau-raw_tau)*(tau+raw_tau)*weight, axis=1)/(4*G)
    np.testing.assert_allclose(projection_energy, float(ledger['projection_energy']), rtol=1e-10, atol=1e-15)
    print(f"  DG stress coefficient defect {dg_error:.3g} Pa, "
          f"projection energy {projection_energy:.12g} J/m, defect {projection_energy-float(ledger['projection_energy']):.3g} J/m")
    np.testing.assert_allclose(v, sections['V'], rtol=1e-7, atol=1e-14, equal_nan=False)
    np.testing.assert_allclose(f, sections['force'], rtol=1e-7, atol=1e-6, equal_nan=False)
    np.testing.assert_allclose(tau, accepted_tau, rtol=1e-7, atol=1e-6, equal_nan=False)
    # Accepted storage and work. Count both off-diagonals; divide each
    # strip's resistance work by neither area nor length a second time.
    work = dt*sections['ds']*sections['V']*sections['force']
    if np.min(work) < 0:
        raise ValueError('Negative signed friction work')
    norm2 = G*np.sum(accepted_strain**2*weight, axis=1)
    compliance = magnitude*new_phi*(1+new_phi)
    np.testing.assert_array_equal(norm2[compliance == 0], 0.)
    stored = area*np.divide(norm2*(1-new_phi)**2, compliance,
                            out=np.zeros_like(norm2), where=compliance != 0)
    bulk = area @ np.sum(accepted_tau**2*weight, axis=1)/(4*G)
    for name, value in [('bulk', bulk), ('Df', work.sum()), ('cohesive', stored.sum())]:
        np.testing.assert_allclose(value, float(ledger[name]), rtol=1e-10, atol=1e-15)
    b = {k: float(value) for k,value in ledger.items()}
    defect = (b['energy_change']-b['transport_energy']-b['projection_energy']
              + b['Db']+b['Dc']+b['Df']+b['phase_remainder']-b['phase_work']-b['Wext'])
    # The work of the returned stage stress against the full velocity can
    # differ from its reaction on prescribed DoFs by the free-row residual.
    internal = dt*(area @ np.sum(stage_tau*deformation*weight, axis=1))
    free_row_work = internal - b['Wext']
    np.testing.assert_allclose(defect, free_row_work, rtol=0., atol=1e-11)
    np.testing.assert_allclose(free_row_work, 0., rtol=0., atol=1e-9)
    print(f"  conditional phase: max native increment {max(new_phi-old_phi):.9g}, "
          f"max |active-frozen| V {max(abs(v-frozen_v)):.9g} m/s, "
          f"f {max(abs(f-frozen_f)):.9g} Pa, stress {np.max(abs(tau-frozen_tau)):.9g} Pa; "
          f"active reconstruction errors V {max(abs(v-sections['V'])):.3g} m/s, "
          f"f {max(abs(f-sections['force'])):.3g} Pa, stress {np.max(abs(tau-accepted_tau)):.3g} Pa")
    if step == 2 and (max(abs(v-frozen_v)) < 1e-5 or np.max(abs(tau-frozen_tau)) < .1):
        raise ValueError('The evolving seed did not discriminate the frozen-phase substitution')
    print(f"  interval friction {work.sum():.12g}, strip 8 friction {work[8]:.12g}, "
          f"cohesive {stored.sum():.12g}, strip 8 cohesive {stored[strip==8].sum():.12g}, "
          f"wall-work defect {defect:.3g}, closure against internal work {defect-free_row_work:.3g} J/m")


def check(output, linear_impedance=None, active_phase=False):
    # Velocity components are continuous Q2, ordered vertices, faces, center.
    # Phase is DG tensor Bernstein, with x the fastest coefficient index.
    nodal_order = [(0, 0), (2, 0), (0, 2), (2, 2), (0, 1),
                   (2, 1), (1, 0), (1, 2), (1, 1)]
    dx, dt, modulus, viscosity = .25, .005, 1e6, 1e8
    points = rows(output.glob('points-0000-r*.csv'), ('cell', 'q'))
    coordinates = np.array([[float(points[k][axis]) for axis in ('x', 'y')] for k in sorted(points)])
    cells = np.array([k[0] for k in sorted(points)])
    elements = np.floor(coordinates/dx).astype(int)
    xy = coordinates/dx - elements
    basis = [np.array([2*t*t-3*t+1, 4*t*(1-t), 2*t*t-t]) for t in xy.T]
    derivative = [np.array([4*t-3, 4-8*t, 4*t-1])/dx for t in xy.T]

    # Preserve the native-only reference path for historical output. New ledgers
    # identify the transported-stress representation even if a field is renamed.
    has_transport = 'transport_energy' in rows([output/'balance-0001.csv'], ('step',))[1,]
    phase_component = 7
    if has_transport:
        parameters = json.loads((output/'parameters.json').read_text())
        names = [v.strip() for v in parameters['Compositional fields']['Names of fields']['value'].split(',')]
        stress_components = [4+names.index('stress_'+c) for c in ('xx','yy','xy')]
        phase_component = 4+names.index(parameters['Phase field']['Phase composition']['value'] or 'phase_field')
        boundary = parameters['Boundary composition model']
        if boundary['Fixed composition boundary indicators']['value']:
            sides = {s.strip() for s in boundary['Fixed composition boundary indicators']['value'].split(',')}
            if sides != {'top', 'bottom', 'left', 'right'} or boundary['List of model names']['value'] != 'function':
                raise ValueError('The zero-inlet replay requires the composition function on all four walls')
            expressions = dict(zip(names, boundary['Function']['Function expression']['value'].split(';'), strict=True))
            exterior = [expressions['stress_'+c] for c in ('xx', 'yy', 'xy')]
        else:
            # Historical transport archives specified the tensor directly in the material.
            exterior = parameters['Material model']['Phase field fault']['Exterior parent stress']['Function expression']['value'].split(';')
        if list(map(float, exterior)) != [0., 0., 0.]:
            raise ValueError('This replay requires zero incoming Cartesian stress')

    def read_frame(step):
        tag = f'{step:04}'
        pts = rows(output.glob(f'points-{tag}-r*.csv'), ('cell', 'q'))
        if pts.keys() != points.keys():
            raise ValueError('Native identities changed')
        keys = sorted(pts)
        def array(names):
            return np.array([[float(pts[k][name]) for name in names] for k in keys])
        fields = rows(output.glob(f'fields-{tag}-r*.csv'), ('cell', 'component', 'local'))
        phase = np.array([float(fields[k]['value']) for k in sorted(fields) if k[1] == phase_component])
        sections = rows([output/f'sections-{tag}.csv'], ('section',))
        names = ['beta', 'V', 'slip', 'ds', 'force']
        if linear_impedance is None:
            names.append('age')
        elif any('age' in section for section in sections.values()):
            raise ValueError('State-free material published a constitutive age')
        values = {name: np.array([float(sections[k][name]) for k in sorted(sections)])
                  for name in names}
        return (fields, phase, values, array(['tau'+ij for ij in ('xx','yy','zz','xy')]),
                array(['A'+ij for ij in ('xx','yy','zz','xy')]), array(['signed_shear','absolute_shear']))

    area = np.array([float(points[k]['weight']) for k in sorted(points)])
    strip = np.array([int(points[k]['section']) for k in sorted(points)])
    cell_position = {c: tuple(elements[np.flatnonzero(cells == c)[0]]) for c in set(cells)}
    parcel = None
    if has_transport:
        from transport.onecut import OnecutParcel
        parcel = OnecutParcel(cells, cell_position, xy, area, stress_components)

    def discrete_fracture(fields):
        patches = {pos: np.array([float(fields[c,phase_component,i]['value']) for i in range(9)]).reshape(3,3)
                   for c,pos in cell_position.items()}
        return fracture_energy(patches, dx)
    parent = read_frame(0)
    previous_fracture, _ = discrete_fracture(parent[0])
    if np.min(parent[1]) >= 0:
        raise ValueError('The seed no longer exercises a negative incoming Bernstein coefficient')
    signed_rates = []
    for step in (1, 2, 3):
        current = read_frame(step)
        fields, phase, sections, tau, strain, shear = current
        _, old_phase, old_sections, old_tau, old_strain, old_shear = parent
        if parcel:
            old_points = rows(output.glob(f'points-{step-1:04}-r*.csv'), ('cell','q'))
            old_phi = np.array([float(old_points[k]['phi']) for k in sorted(old_points)])
            seed = rows([output/f'sections-{step-1:04}.csv'], ('section',))
            formed = np.array([int(seed[k]['formed']) for k in sorted(seed)])
            old_tau, old_strain = parcel.transport(parent[0],old_tau,old_strain,
                                                   old_sections['beta'],formed,old_phi,strip,(step-1)*dt,dt)
        if np.min(phase-old_phase) < -2e-15:
            raise ValueError('An endpoint decreased a Bernstein coefficient')
        grad = np.zeros((len(strip), 2, 2))
        for cell in sorted(set(cells)):
            selected = cells == cell
            for component in range(2):
                for i, (a, b) in enumerate(nodal_order):
                    v = float(fields[cell,component,i]['value'])
                    grad[selected,component,0] += v*derivative[0][a,selected]*basis[1][b,selected]
                    grad[selected,component,1] += v*basis[0][a,selected]*derivative[1][b,selected]
        divergence = np.trace(grad, axis1=1, axis2=2)
        D = np.column_stack([grad[:,0,0]-divergence/3, grad[:,1,1]-divergence/3,
                             -divergence/3, (grad[:,0,1]+grad[:,1,0])/2])
        beta = math.pi/6 + sections['beta'][strip]
        C, S = np.cos(beta), np.sin(beta)
        plane = np.column_stack([-C*S, C*S, np.zeros_like(S), (C*C-S*S)/2])
        increment = shear[:,0]-old_shear[:,0]
        slip_rate = increment/dt
        transfer = np.bincount(strip, weights=area*slip_rate)/sections['ds']
        np.testing.assert_allclose(transfer, sections['V'], atol=2e-14, rtol=1e-12)
        np.testing.assert_allclose(shear[:,1]-old_shear[:,1], abs(increment), atol=1e-15, rtol=1e-12)
        np.testing.assert_allclose(sections['slip']-old_sections['slip'], dt*transfer, atol=1e-15)
        if linear_impedance is None:
            rate = abs(transfer)/.01
            source = np.full_like(rate, dt)
            np.divide(-np.expm1(-dt*rate), rate, out=source, where=rate!=0)
            np.testing.assert_allclose(sections['age'], old_sections['age']*np.exp(-dt*rate)+source, atol=1e-13, rtol=0)
        else:
            # Reconstruct the free shear and mobility from physical FE gradients
            # and incoming tensors. Off-diagonal contractions count twice.
            h = dt/2
            B = 1/(1+h*modulus/viscosity)
            tensor_weight = np.array([1., 1., 1., 2.])
            old_e = 2*np.sum(old_strain*plane*tensor_weight, axis=1)
            predictor = B*(old_tau+2*modulus*h*D)
            driving = np.sum(predictor*plane*tensor_weight, axis=1)+modulus*B*old_e
            old_phi = np.array([float(points[k]['phi']) for k in sorted(points)])
            new_points = rows(output.glob(f'points-{step:04}-r*.csv'), ('cell','q'))
            phi = (old_phi+np.array([float(new_points[k]['phi']) for k in sorted(points)]))/2
            points = new_points
            magnitude = 2*modulus*(26.6666666667/((8/3)*.25))/1000**2
            c = magnitude*phi*(1+phi)
            fraction = c/(c+(1-phi)**2)
            measure = area/sections['ds'][strip]
            free = np.bincount(strip, weights=measure*(fraction*driving/(modulus*B)-old_e)/h)
            mobility = np.bincount(strip, weights=measure*fraction/(modulus*B*h))
            exact = free/(1+linear_impedance*mobility)
            np.testing.assert_allclose(sections['V'], exact, rtol=1e-11, atol=1e-14,equal_nan=False)
            np.testing.assert_allclose(sections['force'], linear_impedance*exact, rtol=1e-11, atol=1e-11,equal_nan=False)
            if len(set(sections['ds']))<2 or np.ptp(exact)<1e-5:
                raise ValueError('Expected distinct section measures and resolved nonuniform rates')
            if step==1:
                turned = np.flatnonzero(abs(sections['beta'])>1e-4)
                if not len(turned):
                    raise ValueError('No prospective section selected a new plane')
                for k in turned:
                    selected = strip==k
                    check_linear_direction(predictor[selected], coordinates[selected], area[selected],
                                           phi[selected], magnitude, modulus*B*h, sections['ds'][k],
                                           sections['beta'][k], linear_impedance)
            if step==3:
                slope = linear_impedance/(1+linear_impedance*mobility)
                returned = np.loadtxt(output/'returned-linear-slopes')
                np.testing.assert_allclose(returned, slope, rtol=1e-12, atol=1e-11,equal_nan=False)
                print(f'  returned condensed slope defect {max(abs(returned-slope)):.4g} Pa s/m')
            signed_rates.append(exact)
            print(f"Step {step}: exact linear root defect {max(abs(exact-sections['V'])):.4g} m/s, "
                  f"force defect {max(abs(linear_impedance*exact-sections['force'])):.4g} Pa, "
                  f"native transfer defect {max(abs(transfer-exact)):.4g} m/s")
        bulk = (tau-old_tau)/(2*modulus*dt)+(tau+old_tau)/(4*viscosity)-D
        cohesive = (strain-old_strain)/dt+modulus/viscosity*(strain+old_strain)/2
        fault = plane*slip_rate[:,None]
        bulk_fault = parcel.evaluate(parcel.project(fault)) if parcel else fault
        bulk_error, cohesive_error = np.max(abs(bulk+bulk_fault)), np.max(abs(cohesive-fault))
        np.testing.assert_allclose(bulk, -bulk_fault, atol=2e-13, rtol=0)
        np.testing.assert_allclose(cohesive, fault, atol=2e-13, rtol=0)
        representation = "projected Maxwell and native cohesive" if parcel else "native Maxwell and cohesive"
        print(f'Step {step}: {representation} rate defects {bulk_error:.4g}, '
              f'{cohesive_error:.4g} /s; reversed bulk slip sign {np.max(abs(bulk-fault)):.4g} /s')
        book = rows([output/f'balance-{step:04}.csv'], ('step',))[step,]
        if active_phase:
            if not parcel or linear_impedance is not None:
                raise ValueError('The active phase control requires the transported RSF seed')
            current_flags = rows([output/f'sections-{step:04}.csv'], ('section',))
            np.testing.assert_array_equal(formed, [0 if step == 1 else 1]*9)
            np.testing.assert_array_equal([int(current_flags[i,]['formed']) for i in range(9)], [1]*9)
            if step == 1:
                # In the C1 constant-compression capture, the independent
                # native-point peak for this first strip-8 turn was -0.147868106667 rad.
                atol, rtol = plane_tolerances('beta')
                np.testing.assert_allclose(sections['beta'][8], -.147868106667, rtol=rtol, atol=atol)
                np.testing.assert_allclose(sections['ds'], old_sections['ds']/np.cos(sections['beta']),
                                           atol=1e-15, rtol=0.)
            else:
                np.testing.assert_array_equal(sections['beta'], old_sections['beta'])
            new_points = rows(output.glob(f'points-{step:04}-r*.csv'), ('cell','q'))
            new_phi = np.array([float(new_points[k]['phi']) for k in sorted(points)])
            check_active_seed(step, area, strip, dt, plane, D, old_tau, old_strain, parcel,
                              old_phi, new_phi, old_sections, sections, tau, strain, fields, book)
        fracture, face_energy = discrete_fracture(fields)
        error = fracture-float(book['fracture'])
        np.testing.assert_allclose(error, 0., atol=1e-12)
        if abs(face_energy)<1e-5:
            raise ValueError('Face work is too small to discriminate omission of SIPG')
        print(f'  fracture {fracture:.12g}, added {fracture-previous_fracture:.12g}, '
              f'face contribution {face_energy:.12g}, energy error {error:.3g} J/m')
        previous_fracture = fracture
        parent = current
    return signed_rates


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--linear-impedance', type=float)
    parser.add_argument('--active-phase', action='store_true', help='Compare evolved and frozen phase in the public RSF seed')
    args = parser.parse_args()
    check(args.output,args.linear_impedance,args.active_phase)
