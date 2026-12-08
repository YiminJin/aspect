"""Measure both actions of the frozen transfer and storage on the corresponding formed trajectory."""
import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from benchmarks.fixed_fault.bulk_stokes_patch import check, run
from benchmarks.growing_fault.formed_reduction.run import run_pair


def table(path):
    return np.genfromtxt(path, names=True, delimiter=',', encoding='utf-8', dtype=None, ndmin=1)


def reference(profile, interpolation, band, order):
    """Section powers for v_x=(1+x)[z+4z|z|], z=y-1/2. Units are W/m."""
    result = np.zeros(4 if interpolation == 'Q1' else 3)
    transverse = 0.
    for iy in range(check.N):
        y, wy = check.interval(iy/check.N, (iy+1)/check.N, order)
        transverse += wy @ (check.shear_density(y, band, profile, order)*(1+8*abs(y-.5)))
    for ix in range(check.N):
        left, right = ix/check.N, (ix+1)/check.N
        # The mature section rule visits whole cells. Growing splits at the
        # material strip edges. Use resolved panels for the continuum reference.
        cuts = [left] + [v for v in (1/3, 2/3) if left < v < right and
                         (interpolation == 'strips' or order >= 24)] + [right]
        for lo, hi in zip(cuts, cuts[1:]):
            x, wx = check.interval(lo, hi, order)
            work = check.K*transverse*wx*(1+x)
            if interpolation == 'Q1':
                for j in range(4):
                    result[j] += work @ (np.maximum(0., 1-abs(3*x-j))*check.SPEED*(.5+j/3))
            else:
                k = int(3*(lo+hi)/2)
                result[k] += work.sum()*check.SPEED*(.5+(k+.5)/3)
    return result


def check_patch(directory, profile, route):
    folder = directory/f'{profile}-{route}-1'
    order, interp = (8, 'Q1') if route == 'mature' else (6, 'strips')
    rows = table(folder/'rows-0.csv')
    z = rows['y']-.5
    v = (rows['c']==0)*(1+rows['x'])*(z+4*z*abs(z))
    forward = v @ (rows['bulk']-rows['formed'])
    reverse = table(folder/'reverse-0.csv')
    expected = reference(profile, interp, route, order)
    np.testing.assert_array_equal(reverse['section'], np.arange(len(expected)))
    check.check('physical section action', reverse['power_W_m'], expected)
    check.check('work of FE slip load against physical section action', forward, reverse['power_W_m'].sum())
    native = table(folder/'native-0.csv')
    x = native['x'] if route == 'mature' else (native['strip']+.5)/3
    rate = check.SPEED*(.5+x)*check.shear_density(native['y'], route, profile, order)
    check.check('native engineering shear rate', native['rate'], rate)
    if route == 'growing':
        storage = table(folder/'storage-0.csv')[0]
        active = native['phase']>0.
        phi = native['phase'][active]
        H = 4*phi*(1+phi)/(1-phi)**2
        # Zero cohesive parent in this trial. Endpoint A_xy = B*h*gamma_dot.
        shear_xy = check.B*.5*check.DT*native['rate'][active]
        energy = native['area'][active] @ (2*check.G*shear_xy**2/H)
        check.check('frozen trial cohesive energy', storage['cohesive_J_m'], energy, units='J/m')
        check.check('frozen trial friction work', storage['adjoint_defect_J_m'], 0., atol=3e-12)
    endpoint = table(folder/'endpoint-0.csv')
    check.check('frozen phase', endpoint['phase_new'], endpoint['phase_old'], atol=2e-13)
    continuum = reference(profile, interp, route, 32).sum()
    check.check('quadrature convergence', reference(profile, interp, route, 24).sum(), continuum)
    print(f'{profile} {route}: forward {forward:.14g}, reverse {reverse["power_W_m"].sum():.14g}, '
          f'native minus continuum {forward-continuum:+.8g} W/m')
    return native


def formed_trajectory(args):
    def fault(settings):
        return 'subsection Material model\n subsection Phase field fault\n'+settings+'\n end\nend\n'

    common = fault('set Resistance law = patch kinematics\nset Patch speed = .04\nset Vary patch speed = true')
    common += 'subsection Postprocess\n subsection Formed reduction\n set Record band traction = true\n end\nend\n'
    settings = {'mature': fault('set Slip speed prescription = patch kinematics\n'
                                'set Fault vertices = 0,.5; .3333333333333333,.5; .6666666666666666,.5; 1,.5'),
                'growing': fault('set Target strip width = .34')}
    run_pair(args.aspect, f'{args.formed_plugin}, {args.plugin}', args.work/'formed', 'ridge',
             8, 8, .0125, .025, 'direct', common_settings=common, route_settings=settings)


def check_storage(directory):
    growing, mature = directory/'growing', directory/'mature'
    labels0 = np.loadtxt(mature/'fault-labels-00000.txt')
    phi0 = table(growing/'points-0000-r0.csv')
    for step in (1, 2):
        t = step*.0125
        labels = np.loadtxt(mature/f'fault-labels-{step:05}.txt')
        np.testing.assert_array_equal(labels[:,:3], labels0[:,:3])
        np.testing.assert_allclose(labels[:,4], .04*(.5+labels[:,1]), rtol=0, atol=2e-16)
        np.testing.assert_allclose(labels[:,3], t*labels[:,4], rtol=0, atol=2e-16)
        for route in (mature, growing):
            np.testing.assert_allclose(table(route/f'accepted-{step:04}.csv')['phase'],
                                       table(route/'accepted-0000.csv')['phase'], rtol=0, atol=2e-13)
        band = table(growing/f'band-{step:04}.csv')
        native = table(growing/f'points-{step:04}-r0.csv')
        strips = table(growing/f'sections-{step:04}.csv')
        k = band['section']
        np.testing.assert_array_equal(strips['formed'], 1)
        np.testing.assert_array_equal(strips['beta'], 0.)
        np.testing.assert_allclose(strips['xi'], (np.arange(3)+.5)/3, atol=1e-15, rtol=0)
        np.testing.assert_allclose(strips['V'], .04*(.5+strips['xi']), rtol=0, atol=2e-16)
        np.testing.assert_allclose(strips['slip'], t*strips['V'], rtol=0, atol=2e-16)
        np.testing.assert_allclose(np.bincount(k, weights=band['area']*band['rate_per_s'])/strips['ds'],
                                   strips['V'], rtol=0, atol=2e-12)
        book = table(growing/f'balance-{step:04}.csv')[0]
        np.testing.assert_allclose(book['time'], t, rtol=0, atol=1e-15)
        point_work = .0125 * band['area'] @ (band['rate_per_s']*strips['force'][k])
        line_work = .0125 * strips['ds'] @ (strips['V']*strips['force'])
        np.testing.assert_allclose([point_work, line_work], book['Df'], atol=3e-12, rtol=0)
        np.testing.assert_array_equal(native[['cell','q']], phi0[['cell','q']])
        np.testing.assert_allclose(native['phi'], phi0['phi'], rtol=0, atol=2e-13)
        phi = native['phi']
        active = phi>0.
        H = 4*phi[active]*(1+phi[active])/(1-phi[active])**2
        # The plane is horizontal and A_xy is half the recoverable shear.
        energy = native['weight'][active] @ (2*100*native['Axy'][active]**2/H)
        np.testing.assert_allclose(energy, book['cohesive'], rtol=2e-11, atol=1e-14)
        active = band['phase']>0.
        phi = band['phase'][active]
        spring = 100*band['cohesive_shear'][active]*(1-phi)**2/(4*phi*(1+phi))
        np.testing.assert_allclose((band['traction_Pa']-band['resistance_Pa'])[active], spring,
                                   atol=3e-10, rtol=0)
        if energy <= 0. or (step==2 and table(growing/'incoming-0002.csv')['cohesive_shear_m2'][0] <= 0.):
            raise ValueError('Missing recoverable shear on the frozen formed strip')
        print(f'{t:g} s: growing storage {energy:.12g} J/m, native friction work {point_work:.12g} J/m, '
              f'native minus section {point_work-line_work:+.3g} J/m')


def plot(ridge, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.3), layout='constrained')
    for route, pts in ridge.items():
        x = pts['x'] if route=='mature' else (pts['strip']+.5)/3
        color = 'tab:blue' if route=='mature' else 'tab:orange'
        if route=='mature':
            axes[0].plot([0,1], [.02,.06], label='Mature Q1', color=color)
        else:
            axes[0].stairs(.04*(.5+(np.arange(3)+.5)/3), np.linspace(0,1,4),
                           baseline=None, label='Growing strip mean', color=color)
        y, i = np.unique(pts['y'], return_index=True)
        axes[1].plot(y, pts['rate'][i]/(.04*(.5+x[i])), '.', color=color, label=route.capitalize())
    axes[0].set(xlabel='Along-fault position (m)', ylabel='Prescribed speed (m/s)')
    axes[1].set(xlabel='Across-band position (m)', ylabel='Normalized shear density (1/m)', xlim=(.36,.64))
    for ax in axes:
        ax.legend()
    fig.savefig(path, dpi=180)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('aspect','plugin','formed_plugin','work'):
        parser.add_argument(name, type=lambda arg: Path(arg).resolve())
    parser.add_argument('--inspect', action='store_true')
    args = parser.parse_args()
    if not args.inspect:
        args.backend, args.ridge_speed, args.growing_nonlinear_tolerance = 'direct', 1e-22, 1e-15
        for profile in ('uniform','ridge'):
            for route in ('mature','growing'):
                run.run(args, profile, route, 1, varying=True)
        formed_trajectory(args)
    ridge = {}
    for profile in ('uniform','ridge'):
        for route in ('mature','growing'):
            native = check_patch(args.work, profile, route)
            if profile=='ridge':
                ridge[route] = native
        mature = reference(profile, 'Q1', 'mature', 32).sum()
        strip_with_mature_weight = reference(profile, 'strips', 'mature', 32).sum()
        growing = reference(profile, 'strips', 'growing', 32).sum()
        print(f'{profile} continuum mature minus growing: along-fault {mature-strip_with_mature_weight:+.12g}, '
              f'across-band {strip_with_mature_weight-growing:+.12g} W/m')
    check_storage(args.work/'formed')
    plot(ridge, args.work/'varying-transfer.png')


if __name__ == '__main__':
    main()
