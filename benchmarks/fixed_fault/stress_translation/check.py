"""Check native translation against physical characteristics and donor PF4's cut jump integral."""
import argparse
import csv
import math
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import Legendre, leggauss


AMPLITUDE = np.array([1000., -400., 700.])
FRONTS = np.array([.25, .5, .75]) + .08


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(folder, name, ranks=1):
    cells = {}
    shards = sorted((folder/'output').glob(f'{name}-*.csv'))
    require(len(shards) == ranks, f'{folder}: expected {ranks} {name} shards')
    for rank, shard in enumerate(shards):
        with shard.open() as f:
            for row in csv.DictReader(f):
                p = tuple(float(row[k]) for k in ('x', 'y', 'xx', 'yy', 'xy'))
                require(np.isfinite(p).all(), f'{shard}: nonfinite node')
                owner, nodes = cells.setdefault(row['cell'], (rank, {}))
                i = int(row['i'])
                require(owner == rank and i not in nodes, f'{shard}: duplicate ownership or node')
                nodes[i] = p
    keys = sorted(cells)
    boxes, values, owners = [], [], []
    for key in keys:
        owner, nodes = cells[key]
        require(nodes.keys() == set(range(9)), f'{key}: missing nodes')
        ordered = np.array(sorted(nodes.values()))
        x, y = np.unique(ordered[:, 0]), np.unique(ordered[:, 1])
        require(len(x) == len(y) == 3, f'{key}: expected Q2 tensor-product rectangle')
        for i, node in nodes.items():
            require(node[:2] == (x[i % 3], y[i // 3]), f'{key}: misplaced local DGQ2 node {i}')
        boxes.append((x[0], y[0], x[-1], y[-1]))
        values.append(ordered[:, 2:].reshape(3,3,3))
        owners.append(owner)
    require(set(owners) == set(range(ranks)), f'{folder}: missing owned cells on a requested rank')
    return keys, np.array(owners), np.array(boxes), np.array(values)


def shapes(x):
    return np.array([2*(x-.5)*(x-1), 4*x*(1-x), 2*x*(x-.5)]).T


def tensor_square(a):
    xx, yy, xy = a[...,0], a[...,1], a[...,2]
    return xx**2+yy**2+2*xy**2+(xx+yy)**2   # plane strain zz = -(xx+yy)


def smooth(x, y):
    return np.stack(np.broadcast_arrays(1000*np.exp(-((x-.35)/.16)**2-((y-.49)/.18)**2),
                                        -400*np.cos(2*np.pi*x)*np.cos(np.pi*y),
                                        700*np.sin(np.pi*(x+y))*np.cos(np.pi*x)), axis=-1)


def smooth_errors(box, v, direction, order):
    q, w = leggauss(order)
    q, w = (q+1)/2, w/2
    hx, hy = box[:,2]-box[:,0], box[:,3]-box[:,1]
    x = box[:,0,None,None] + hx[:,None,None]*q[None,:,None]
    y = box[:,1,None,None] + hy[:,None,None]*q[None,None,:]
    weights = (hx*hy)[:,None,None]*w[None,:,None]*w[None,None,:]
    actual = np.einsum('ai,bj,nijc->nabc', shapes(q), shapes(q), v, optimize=True)
    wanted = smooth(x-direction*.08, y-direction*.04)
    norm = np.sum(weights*tensor_square(wanted))
    def error(ref):
        return math.sqrt(np.sum(weights*tensor_square(actual-ref))/norm)
    return np.array([error(wanted), error(smooth(x,y)), error(smooth(x+direction*.08,y+direction*.04)),
                     error(wanted[...,[2,1,0]])])


def pulse_factor(x):
    return np.where((x>=.25) & (x<.5), 1., np.where((x>=.5) & (x<.75), -1., 0.))


def line_profile(box, values):
    """The pulse is independent of y. Verify this at all 9 nodes before taking one trace."""
    edges = np.unique(box[:, 0]); n = len(edges)
    np.testing.assert_allclose(edges, np.arange(n)/n, rtol=0, atol=2e-15)
    line = []
    for x in edges:
        column = values[box[:,0] == x]
        reference = column[0,:,0,:]
        require(np.max(np.abs(column-reference[None,:,None,:]))<2e-8, 'Unexpected variation along a jump front')
        line.append(reference)
    return np.array(line)


def jump_metrics(line, order=24):
    n = len(line)
    q, w = leggauss(order)
    energy_error = 0.
    for i, values in enumerate(line):
        left, right = i/n,(i+1)/n
        cuts = [left, *(f for f in FRONTS if left < f < right), right]
        for a, b in zip(cuts, cuts[1:]):
            x = .5*(a+b)+.5*(b-a)*q
            measured = shapes(n*x-i) @ values
            ref = pulse_factor(x-.08)[:,None]*AMPLITUDE
            energy_error += .5*(b-a)*(w @ tensor_square(measured-ref))
    lobatto = (np.r_[-1., Legendre.basis(8).deriv().roots().real, 1.] + 1.)/2
    sampled = line[:,:,0] @ shapes(lobatto).T
    unit = (np.arange(1024)+.5)/1024
    profile = (line[:,:,0] @ shapes(unit).T).flatten()
    x = (np.arange(n*1024)+.5)/(n*1024)
    widths = [np.sum((np.abs(x-f)<.115) & (profile>lo) & (profile<hi))/(n*1024)
              for f,lo,hi in zip(FRONTS,[100.,-800.,-900.],[900.,800.,-100.])]
    return np.array([math.sqrt(energy_error/(.5*tensor_square(AMPLITUDE))), sampled.min(), sampled.max(), *widths])


def reference_jump(n, steps):
    """Independent 1-D strong P2 nodal derivative and incoming flux lift on [0,h]."""
    h = 1/n
    derivative = np.array([[-3.,4.,-1.],[-1.,0.,1.],[1.,-4.,3.]])/h
    lift = np.array([9., -1.5, 3.])/h
    def euler(v):
        incoming = np.r_[0., v[:-1,2]]
        return v + (.2/steps)*.4*((incoming-v[:,0])[:,None]*lift - v @ derivative.T)
    v = np.tile(pulse_factor((np.arange(n)+.5)/n)[:,None], (1,3))
    for _ in range(steps):
        a = euler(v)
        b = (.75*v+.25*euler(a))
        v = v/3 + (2/3)*euler(b)
    return v[:,:,None]*AMPLITUDE


def uniform(root):
    finest = None
    previous = None
    for level in range(2,6):
        d = root/f'level-{level}'
        errors = []
        for name, direction in [('forward',1), ('reverse',-1)]:
            _, _, box, values = read(d,name)
            e = smooth_errors(box,values,direction,10)
            np.testing.assert_allclose(e,smooth_errors(box,values,direction,12),rtol=0,atol=1e-10)
            errors.append(float(e[0]))
            if level==5:
                require(e[0]<5e-3 and min(e[1:])>.1, f'{name}: weak sign/component discrimination {e}')
                print(f'{name} relative errors correct, stationary, opposite, swapped {e}')
        _, _, _, constant = read(d,'constant')
        const_error = np.abs(constant-AMPLITUDE).max()
        require(const_error<1e-8, f'Constant tensor error {const_error} Pa')
        print(f'{2**level} by {2**(level+1)}: relative smooth L2 {errors}, constant max {const_error:.8g} Pa')
        if previous is not None and level>=4:
            require(min(np.log2(np.array(previous)/errors))>2.4, 'Smooth polynomial order lost')
        previous = errors
        _, _, box, values = read(d,'pulse')
        line = line_profile(box, values)
        m = jump_metrics(line)
        np.testing.assert_allclose(m,jump_metrics(line,48),rtol=0,atol=2e-11)
        n = len(line)
        steps = math.ceil(.2*.4*n/.1)
        # Enumerate actual steps from this fixture's last operator log entry.
        import re
        timed = re.findall(r'DG physical stress transport: (\d+) SSPRK3 substeps', (d/'run.log').read_text())
        require(len(timed)==4 and int(timed[-1])==steps, f'Unexpected pulse substeps {timed} (expected {steps})')
        np.testing.assert_allclose(line,reference_jump(n,steps),rtol=0,atol=1e-8)
        print(f'{n} by {2*n}, pulse steps {steps}, relative L2, xx range (Pa), widths (m): {m}')
        if level == 5:
            donor = jump_metrics(reference_jump(n,math.ceil(.2*.4*n/.025)))
            archived = np.array([.17755,-1158.22,1165.03,.02353,.02353,.02353])
            require(np.all(abs(donor-archived) <= [5e-6,.005,.005,5e-6,5e-6,5e-6]),
                    f"103-step jump differs from reported donor precision: {donor}")
            _,_,box,v = read(root/'donor-clock','pulse-donor')
            matched = line_profile(box,v)
            np.testing.assert_allclose(matched,reference_jump(n,103),rtol=0,atol=1e-8)
            direct = jump_metrics(matched)
            np.testing.assert_allclose(direct,donor,rtol=0,atol=5e-10)
            print('Production replay on 103 donor intervals',direct)
            finest = line
            print('Independent 103-step donor-schedule jump', donor)
    return finest


def hanging(root):
    for ranks in (1,2):
        d = root/f'hanging-{ranks}'
        incoming = []
        for name in ('to-coarse','to-fine','half-jump','jump'):
            keys, owners, box, v = read(d,name,ranks)
            require(len(keys)==16 and np.sum(box[:,0]==.5)==1, f'{d}: incorrect hanging mesh')
            fine_donors = (box[:,2]==.5)
            coarse = (box[:,0]==.5)
            crossed = np.sum(owners[fine_donors] != owners[coarse][0])
            if ranks==2:
                require(crossed>0, 'No active coarse-fine partition face')
                key1,_,box1,v1 = read(root/'hanging-1',name)
                require(keys==key1, 'MPI CellIds changed')
                np.testing.assert_array_equal(box,box1)
                np.testing.assert_allclose(v,v1,rtol=0,atol=2e-10)
            if name in ('to-fine','to-coarse'):
                xi = np.array([0.,.5,1.])
                x = box[:,0,None,None]+(box[:,2]-box[:,0])[:,None,None]*xi[None,:,None]
                y = box[:,1,None,None]+(box[:,3]-box[:,1])[:,None,None]*xi[None,None,:]
                shift = .08 if name=='to-coarse' else -.08
                exact = (1.+(x-shift)*y+2*y*y)[...,None]*AMPLITUDE
                error = np.abs(v-exact).max()
                require(error<1e-8, f'{name}: hanging characteristic error {error}')
                print(ranks, name, 'maximum error (Pa)', error, 'cross-partition subfaces', crossed)
            else:
                # Coarse receiving cell [1/2,3/4] x [0,1]. Pair the incoming
                # rate with 1 and y to distinguish exchanging the fine children.
                q,w=leggauss(4); q=(q+1)/2; w=w/2
                vals = np.einsum('ai,bj,ijc->abc',shapes(q),shapes(q),v[coarse][0])
                dt=1e-5 if name=='half-jump' else 2e-5
                area = np.prod(box[coarse,2:]-box[coarse,:2])
                incoming.append(np.array([area*np.einsum('a,b,abc->c',w,w*weight,vals)/dt for weight in (1.,q)]))
        limit = 2*incoming[0]-incoming[1]
        ref = np.array([.4*(.3/2+1/2), .4*(.3/8+3/8)])[:,None]*AMPLITUDE
        # At finite dt, test flux through the outgoing face as well. For
        # upstream stress held constant, the nodal incoming lift on [0,h]
        # is (9,-1.5,3)/h. The right-node first and second derivatives
        # per incident stress are 3u/h and -51(u/h)^2 respectively. A
        # single SSPRK3 step integrates the resulting moment cubic exactly.
        width = box[coarse,2][0] - box[coarse,0][0]
        for actual, dt in zip(incoming,(1e-5,2e-5)):
            courant = .4*dt/width
            expected = (1.-1.5*courant+8.5*courant**2)*ref
            np.testing.assert_allclose(actual,expected,atol=2e-10,rtol=0)
        np.testing.assert_allclose(limit,ref,atol=2e-6,rtol=0)
        print(ranks,'coarse receiving xx moments and extrapolation error',limit[:,0],np.max(np.abs(limit-ref)))


def plot(root,line):
    import matplotlib.pyplot as plt
    fig,ax = plt.subplots(figsize=(6.6,3.6),layout='constrained')
    q=np.linspace(0,1,100); x=(np.arange(len(line))[:,None]+q)/len(line)
    pred=line[:,:,0]@shapes(q).T
    ax.plot(x.T,pred.T,color='#1f5387',lw=1.3)
    ax.plot([],[],color='#1f5387',label='Transported DGQ2 stress')
    grid=np.linspace(0,1,4000)
    ax.step(grid,1000*pulse_factor(grid-.08),where='post',color='black',ls='--',lw=1,label='Exact translated jump')
    ax.set(xlabel='x (m)',ylabel='Deviatoric stress xx (Pa)',xlim=(.18,.94))
    ax.legend(loc='lower left',fontsize=8)
    fig.savefig(root,dpi=170)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path); p.add_argument('--figure',type=Path)
    args=p.parse_args()
    finest=uniform(args.root)
    hanging(args.root)
    if args.figure:
        plot(args.figure,finest)
