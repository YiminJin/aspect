"""Compare native transfer with independent integrals on a prescribed quarter circle."""
import argparse
import csv
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss

RADIUS = 1.       # m
WIDTH = .04       # m, signed normal support is [-WIDTH, WIDTH]
LENGTH = RADIUS * np.pi / 2


def nodes(n):
    u = np.arange(n + 1) / n
    return np.pi / 2 * (u + .18 * np.sin(2 * np.pi * u) / (2 * np.pi))


def density(r):
    return (15 / (16 * WIDTH)) * np.maximum(0., 1 - (r / WIDTH)**2)**2


def rate(theta):
    return .4 + .13 * RADIUS * theta


def frame_values(tx, ty):
    # Positive slip follows t on the left-normal side. With n=(-ty,tx),
    # p=10 Pa and tau=(3,2;2,-3) Pa, compression = p - n.tau.n.
    return 2 * (tx**2 - ty**2) - 6 * tx * ty, 10 + 3 * (tx**2 - ty**2) + 4 * tx * ty


def wall_points(theta, r):
    return .6 + (RADIUS - r) * np.sin(theta), .5 + RADIUS - (RADIUS - r) * np.cos(theta)


def circle_rows(n, order):
    """Independent tensor Gauss integration of N_i chi t.z.n (1-r/R) ds dr."""
    angles = nodes(n)
    q, w = leggauss(order)
    theta = angles[:-1,None] + np.diff(angles)[:,None] * (q + 1) / 2
    r = WIDTH * q
    x, y = wall_points(theta[:,:,None], r)
    shear, _ = frame_values(np.cos(theta), np.sin(theta))
    measure = RADIUS * np.diff(angles)[:,None,None] / 2 * w[None,:,None] * WIDTH * w * (1 - r/RADIUS)
    integrand = measure * density(r) * (1 + .2*x + .3*y) * shear[:,:,None]
    loads = np.zeros(n + 1)
    for side, shape in enumerate(((1-q)/2, (1+q)/2)):
        loads[side:side+n] += np.sum(integrand * shape[None,:,None], axis=(1,2))
    return loads


def table(path):
    with path.open() as stream:
        header = stream.readline().strip().split(',')
        integers = {'n','id','active','span','repeat','points'}
        strings = {'set': 'U5', 'kind': 'U8'}
        dtype = [(k, strings.get(k, 'i8' if k in integers else 'f8')) for k in header]
        return np.atleast_1d(np.loadtxt(stream, dtype=dtype, delimiter=',', encoding='utf-8'))


def by_id(items, n, kind):
    data = items[(items['n'] == n) & (items['kind'] == kind)]
    return data[np.argsort(data['id'])]


def check(folder, n, kind, native_rows, timings):
    shards = sorted(folder.glob(f'samples-{n}-{kind}-r*.csv'))
    if not shards:
        raise ValueError(f'No samples for {kind} with {n} spans in {folder}')
    pieces = [table(path) for path in shards]
    owners = np.zeros(n+1, dtype=int)
    for part in pieces:
        active = part[(part['set'] == 'quad') & (part['active'] == 1) & (part['chi'] > 0)]
        if not len(active):
            raise ValueError('Rank does not exercise the finite band')
        local_rows = np.r_[active['span'][active['xi'] < 1], active['span'][active['xi'] > 0] + 1]
        owners[np.unique(local_rows)] += 1
    if len(shards) > 1 and np.max(owners) < 2:
        raise ValueError('No material test function crosses the partition')
    samples = np.concatenate(pieces)
    del pieces
    for name in samples.dtype.names:
        if np.issubdtype(samples[name].dtype, np.number):
            if not np.all(np.isfinite(samples[name])):
                raise ValueError(f'Nonfinite {name} in {kind}, {n}')
    probe = samples[samples['set'] == 'probe']
    quad = samples[samples['set'] == 'quad']
    for group in (probe, quad):
        if len(group) == 0 or len(np.unique(group['id'])) != len(group):
            raise ValueError(f'Missing or repeated sample in {kind}, {n}')
    probe = probe[np.argsort(probe['id'])]
    labels = nodes(n)
    np.testing.assert_array_equal(native_rows['id'], np.arange(n+1))
    np.testing.assert_allclose(native_rows['theta'], labels, rtol=0, atol=2e-14)
    np.testing.assert_allclose(native_rows['rate'], rate(labels), rtol=0, atol=2e-14)
    x, y = wall_points(samples['theta'], samples['r'])
    np.testing.assert_allclose(samples['x'], x, rtol=0, atol=4e-14)
    np.testing.assert_allclose(samples['y'], y, rtol=0, atol=4e-14)
    tx, ty = samples['tx'], samples['ty']
    np.testing.assert_allclose(tx*tx + ty*ty, 1., rtol=0, atol=5e-13)
    shear, compression = frame_values(tx, ty)
    np.testing.assert_allclose(samples['shear'], shear, rtol=0, atol=6e-13)
    np.testing.assert_allclose(samples['compression'], compression, rtol=0, atol=6e-13)
    chi = np.where(samples['active'], density(samples['r']), 0.)
    np.testing.assert_allclose(samples['chi'], chi, rtol=1e-12, atol=1e-12)
    index = samples['span']
    fraction = samples['xi']
    np.testing.assert_allclose(samples['V'], (1-fraction)*rate(labels[index]) + fraction*rate(labels[index+1]),
                               rtol=0, atol=2e-13)
    # Reconstruct every weighted test-function integral independently from
    # native geometry, then compare to a separate analytic-circle quadrature.
    q = samples['set'] == 'quad'
    load = samples['dA'][q] * chi[q] * (1+.2*x[q]+.3*y[q]) * shear[q]
    measured = native_rows['row']
    scatter = np.bincount(index[q], load*(1-fraction[q]), minlength=n+1)
    scatter += np.bincount(index[q]+1, load*fraction[q], minlength=n+1)
    np.testing.assert_allclose(measured, scatter, rtol=2e-11, atol=1e-13)
    exact = circle_rows(n, 16)
    np.testing.assert_allclose(circle_rows(n, 24), exact, rtol=0, atol=2e-14)
    exact_power = exact @ rate(labels)
    native_power = measured @ native_rows['rate']
    np.testing.assert_allclose(native_power, np.sum(samples['bulk_power']), atol=1e-11, rtol=2e-11)
    reaction = measured[0] * native_rows['rate'][0]
    if abs(reaction) <= 1e-4:
        raise ValueError('Under-resolved prescribed reaction at first material ID')
    a = probe[probe['active'] == 1]
    if not len(a):
        raise ValueError('No active probes')
    t = a['theta']
    sx, sy = wall_points(t, 0.)
    numerator = a['ty']*np.cos(t) - a['tx']*np.sin(t)
    denominator = a['tx']*np.cos(t) + a['ty']*np.sin(t)
    shear, compression = frame_values(np.cos(t), np.sin(t))
    cost = timings[(timings['n'] == n) & (timings['kind'] == kind)]
    if not len(cost) or any(not np.all(np.isfinite(cost[name]) & (cost[name] > 0))
                            for name in ('points','seconds','sample_seconds')):
        raise ValueError('Missing or invalid timing trials')
    for name in ('checksum', 'sample_checksum'):
        np.testing.assert_allclose(cost[name], np.full(len(cost),cost[name][0]), rtol=0, atol=0)
        if not np.isfinite(cost[name][0]):
            raise ValueError(f'Invalid {name} in warmed timing trials')
    return dict(n=n, kind=kind, h_max_m=np.max(np.diff(labels))*RADIUS,
                foot_m=max(np.hypot(a['fx']-sx, a['fy']-sy)),
                distance_m=max(abs(np.hypot(a['x']-a['fx'],a['y']-a['fy'])-abs(a['r']))),
                station_m=max(abs(a['s']-RADIUS*t)), angle_rad=max(abs(np.arctan2(numerator,denominator))),
                shear_Pa=max(abs(a['shear']-shear)), compression_Pa=max(abs(a['compression']-compression)),
                rate_m_s=max(abs(a['V']-rate(t))), inactive_probes=len(probe)-len(a),
                native_rate_weighted_m_s=float(np.sum(quad['dA']*abs(quad['chi']*quad['V'] - density(quad['r'])*rate(quad['theta'])))/LENGTH),
                missing_chi_m=float(np.sum(quad['dA']*density(quad['r'])*(1-quad['active']))),
                max_row_N_m=max(abs(measured-exact)), work_W_m=native_power, circle_W_m=exact_power,
                work_error_W_m=abs(native_power-exact_power), reaction_W_m=reaction,
                power_defect_W_m=abs(native_power-np.sum(samples['bulk_power'])),
                projection_us=float(np.median(cost['seconds']/cost['points'])*1e6),
                sample_us=float(np.median(cost['sample_seconds']/cost['points'])*1e6)), probe, measured


def read_run(folder):
    variant = table(folder/'negative.csv')[0]
    theta = variant['theta']
    exact_shear, _ = frame_values(np.cos(theta), np.sin(theta))
    if not (abs(variant['shear_cubic']-exact_shear) < 5e-5 < .1 < abs(variant['shear_chord']-exact_shear)):
        raise ValueError('Four-span chord-normal substitution failed to discriminate at its off-centre probe')
    if not (abs(variant['rate_arc_fraction']-rate(theta)) < 1e-7 < abs(variant['rate_raw_u']-rate(theta))):
        raise ValueError('Raw cubic parameter substitution failed to discriminate')
    native, times = table(folder/'rows.csv'), table(folder/'cost.csv')
    results, rows = [], {}
    positions = None
    for n in sorted(map(int, set(native['n']))):
        for kind in ('polyline','cubic'):
            data, probes, rows[n,kind] = check(folder, n, kind, by_id(native,n,kind), times)
            sites = np.column_stack([probes[col] for col in ('id','theta','r','x','y')])
            if positions is None:
                positions = sites
            np.testing.assert_array_equal(sites, positions)
            results.append(data)
    if len(results) < 6:
        raise ValueError('At least three fault spacings required for both geometries')
    return results, rows


def plot(results, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(10.6, 3.5), layout='constrained')
    for kind, marker in (('polyline','o'),('cubic','s')):
        group = [row for row in results if row['kind'] == kind]
        def values(key):
            return [row[key] for row in group]
        for ax, key in zip(axes[:2], ('shear_Pa','max_row_N_m'), strict=True):
            ax.loglog(values('h_max_m'), values(key), marker=marker, label=kind)
        axes[2].loglog(values('sample_us'),values('shear_Pa'),marker=marker, label=kind)
        for row in group:
            axes[2].annotate(str(row['n']), (row['sample_us'],row['shear_Pa']),
                             xytext=(3,3), textcoords='offset points', fontsize=7)
    from matplotlib.ticker import LogLocator, NullFormatter, StrMethodFormatter
    for ax in axes[:2]:
        ax.set_xticks([.03,.06,.12,.24,.48], labels=['.03','.06','.12','.24','.48'])
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel('Largest material interval (m)')
    axes[0].set_ylabel('Peak shear error (Pa)')
    axes[1].set_ylabel('Largest nodal load error (N/m)')
    axes[2].set(xlabel='Median sampling time (µs/query)', ylabel='Peak shear error (Pa)')
    axes[2].xaxis.set_major_locator(LogLocator(base=10, subs=(1,2,5)))
    axes[2].xaxis.set_major_formatter(StrMethodFormatter('{x:g}'))
    axes[2].xaxis.set_minor_formatter(NullFormatter())
    axes[0].legend()
    for ax in axes:
        ax.grid(True, which='major', alpha=.25)
        ax.margins(x=.13, y=.1)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('serial',type=Path)
    p.add_argument('parallel',type=Path)
    p.add_argument('refined',type=Path,help='Higher-order integration on the identical physical fixture')
    p.add_argument('output',type=Path)
    args = p.parse_args()
    results, rows = read_run(args.serial)
    if len(list(args.parallel.glob('samples-4-polyline-r*.csv'))) != 2:
        raise ValueError('Expected two physical rank shards')
    _, parallel = read_run(args.parallel)
    _, refined = read_run(args.refined)
    for row in results:
        key = (row['n'],row['kind'])
        np.testing.assert_allclose(rows[key], parallel[key], atol=2e-13, rtol=2e-11)
        row['quadrature_delta_N_m'] = max(abs(refined[key]-rows[key]))
        if row['quadrature_delta_N_m'] > max(2e-14, .03*row['max_row_N_m']):
            raise ValueError(f'Bulk quadrature cannot separate the geometric row error at {key}')
        # These are declared experiment budgets for a signed shear-rate field
        # and a 3.61 Pa anisotropic stress amplitude, not a growth criterion.
        row['traction_rate_budget'] = (max(row['shear_Pa'], row['compression_Pa']) <= .1
                                       and row['rate_m_s'] <= 1e-4)
        row['transfer_budget'] = (row['native_rate_weighted_m_s'] <= 1e-4
                                  and row['work_error_W_m'] <= .001*abs(row['circle_W_m']))
        print(f"{key}: {row['sample_us']:.3g} us/query, "
              f"peak shear {row['shear_Pa']:.6g} Pa, peak compression {row['compression_Pa']:.6g} Pa, "
              f"section speed {row['rate_m_s']:.6g} m/s, missed normal weight {row['missing_chi_m']:.6g} m, "
              f"paired power defect {row['power_defect_W_m']:.3g} W/m")
    coarse_cubic = next(r for r in results if r['kind'] == 'cubic' and r['n'] == 4)
    if not (coarse_cubic['traction_rate_budget'] and coarse_cubic['transfer_budget']):
        raise ValueError('Prescribed four-span cubic exceeds the declared traction or transfer budget')
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output/'errors.csv').open('w') as stream:
        writer = csv.DictWriter(stream,fieldnames=results[0].keys(),lineterminator='\n')
        writer.writeheader()
        writer.writerows(results)
    with (args.output/'nodal-loads.csv').open('w') as stream:
        writer = csv.writer(stream,lineterminator='\n')
        writer.writerow(['spans','geometry','id','true_station_m','native_N_m','circle_N_m','two_rank_N_m','high_order_N_m'])
        for (n,kind), measured in rows.items():
            exact = circle_rows(n,24)
            for j,station in enumerate(RADIUS*nodes(n)):
                writer.writerow([n,kind,j,station,measured[j],exact[j],parallel[n,kind][j],refined[n,kind][j]])
    plot(results,args.output/'curve-cost.png')


if __name__ == '__main__':
    main()
