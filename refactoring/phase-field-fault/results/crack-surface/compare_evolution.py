"""Compare paired AT1 runs, measure CZM step sensitivity and plot the accepted damage."""
import argparse
import csv
from pathlib import Path
import re
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

bench = Path(__file__).resolve().parents[4] / 'benchmarks'
sys.path.insert(0, str(bench / 'granite_fault_growth'))
from check_surface_evolution import records
from check_linear_backends import compare
from check_fracture_rows import Cell, LAWS, surface_step


def solver_work(folder):
    log = (folder/'run.log').read_text()
    newton = re.findall(r'Growing Newton work: (.+)', log)
    accepted = re.findall(r'Midpoint iteration (\d+), mechanics (\S+), projected phase (\S+)', log)
    solves = log.count('prescribed solves 1,')
    return newton, accepted, solves


def exact_at1(old, new, ranks):
    expected = {f'{kind}-{step:04}-r{r}.csv' for kind in ('fields','points') for r in range(ranks) for step in range(4)}
    expected.update(f'phase-rows-{step:04}-r{r}.csv' for r in range(ranks) for step in range(1,4))
    expected.update(f'sections-{step:04}.csv' for step in range(4))
    expected.update(f'{kind}-{step:04}.csv' for kind in ('balance','friction-pressure') for step in range(1,4))
    for folder in (old,new):
        found = {p.name for kind in ('fields','points','phase-rows','sections','balance','friction-pressure') for p in (folder/'output').glob(kind+'-*.csv')}
        assert found == expected, (folder,expected-found,found-expected)
    for name in sorted(expected):
        assert (old/'output'/name).read_bytes() == (new/'output'/name).read_bytes(), (name,new)
    assert solver_work(old) == solver_work(new)
    print(f'{new}: {len(expected)} physical files and all logged Newton decisions match')


def load(folder,step):
    files = sorted((folder/'output').glob(f'phase-rows-{step:04}-r*.csv'))
    table = records(files)
    assert len(table)==288
    def column(k):
        return np.array([r[k] for r in table],float)
    return column('endpoint'), np.stack([column(k)[::9] for k in ('x0','y0','x1','y1')],axis=1)


def initial_response(coarse, fine, law):
    rows = records((coarse/'output').glob('phase-rows-0001-r*.csv'))
    endpoint, boxes = load(coarse,1)
    parent = np.array([float(r['parent']) for r in rows])
    mass = np.array([float(r['mass_m2']) for r in rows])
    kf = 26.6666666667/(.25*LAWS[law][2])
    cells = [Cell(rows[9*i]['cell'], box[:2], box[2:], np.arange(9*i,9*i+9),0) for i,box in enumerate(boxes)]
    _,_,surface = surface_step(cells,parent,parent,law,.25,10.,kf)
    half,_ = load(fine,1)
    full,_ = load(fine,2)
    print(f'{law} initial minimum surface reaction {np.min(kf*surface/mass):.12g} Pa; '
          f'first accepted endpoints differ by {max(abs(endpoint-half)):.12g} at unequal clocks; '
          f'one full step vs two half steps at 5 ms: {max(abs(endpoint-full)):.12g}')


def draw(folder, dest):
    fig, axes = plt.subplots(1,3,figsize=(12.7,3.8),layout='constrained')
    for resolution,label,style in [('.005','5 ms','o-'),('.0025','2.5 ms','s--')]:
        run = folder/resolution/'direct-1'
        with (run/'surface-evolution.csv').open() as stream:
            data = list(csv.DictReader(stream))
        t = [float(row['time_s'])*1000 for row in data]
        growth = [float(row['max_phase_change']) for row in data]
        axes[0].plot([0,*t],[0,*growth],style,label=label,markersize=4)
        ax = axes[1 if resolution=='.005' else 2]
        last, boxes = load(run,len(data))
        initial = np.array([float(r['parent']) for r in records((run/'output').glob('phase-rows-0001-r*.csv'))])
        # Sample the accepted DG Bernstein polynomial within each cell. Plot
        # each cell separately so that its independent traces are preserved.
        z = (np.arange(20)+.5)/20
        basis = np.array([(1-z)**2,2*z*(1-z),z*z]).T
        for coeff,(xl,yl,xr,yr) in zip((last-initial).reshape(-1,3,3),boxes):
            im = ax.imshow(basis@coeff@basis.T, extent=(xl,xr,yl,yr),origin='lower',
                           cmap='viridis',vmin=0,vmax=.2,interpolation='nearest')
        ax.set(xlim=(0,2),ylim=(0,1),aspect='equal',xlabel='x (m)',ylabel='y (m)',title=f'15 ms endpoint, step {label}')
    axes[0].set(xlabel='Time (ms)',ylabel='Max. coefficient increase',xlim=(0,15.3))
    axes[0].legend(title='Time step',frameon=False)
    fig.colorbar(im,ax=axes[1:],orientation='horizontal',shrink=.8,label='Accepted phase increase (dimensionless)')
    fig.savefig(dest,dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('build',type=Path)
    parser.add_argument('figure',type=Path)
    args = parser.parse_args()
    for solver in ('direct','distributed'):
        for ranks in (1,2):
            name = f'{solver}-{ranks}'
            for revision in ('surface','final-at1'):
                exact_at1(args.build/'old'/name,args.build/revision/name,ranks)
    for suite in ('final-at1','growth/.005','growth/.0025'):
        for first,second in [('direct-1','distributed-1'),('direct-2','distributed-2'),
                             ('direct-1','direct-2'),('distributed-1','distributed-2')]:
            compare(args.build/suite/first/'output', args.build/suite/second/'output')
    root = args.build/'growth'
    coarse, fine = (root/h/'direct-1' for h in ('.005','.0025'))
    initial_response(coarse,fine,'CZM')
    initial_response(args.build/'final-at1/direct-1',args.build/'at1-small','AT1')
    for step in (1,2,3):
        a,boxes = load(coarse,step)
        b,boxes2 = load(fine,step*2)
        assert np.array_equal(boxes,boxes2)
        j = int(np.argmax(abs(a-b)))
        print(f'{step*5} ms, max absolute phase coefficient difference {abs(a[j]-b[j]):.12g}'
              f' (coarse {a[j]:.12g}, fine {b[j]:.12g}, cell {boxes[j//9]}, local {j%9})')
    draw(root,args.figure)


if __name__=='__main__':
    main()
