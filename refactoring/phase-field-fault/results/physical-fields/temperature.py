"""Assert thermal actions in SI units independently of the plotted solution."""
from pathlib import Path
import sys
import numpy as np
from reference import capacity, drift, dt, dx, dy, plate, quadrature, read, reference, strain_xx

root = Path(sys.argv[1])
diameter = np.hypot(dx,dy)


def rows(case, key):
    return np.vstack([np.loadtxt(f,ndmin=2) for f in sorted(case.glob(key+'-*'))])


def close(a,b,tolerance):
    np.testing.assert_allclose(a,b,atol=tolerance,rtol=0.)


def faces(out, n):
    # Row sums correspond to constant test functions on either side.
    faces = rows(out,'jump')
    assert len(faces)==len(np.unique(faces[:,:4],axis=0))==127*4+3*128
    direction = (faces[:,2:4]-faces[:,:2])/[dx,dy]
    z,w = quadrature(3)
    x,y = (.5*(faces[:,:2]+faces[:,2:4])).T
    area = np.where(direction[:,0]!=0,dy,dx)
    velocity = reference(x[:,None]+abs(direction[:,1,None])*dx*(z-.5),
                         y[:,None]+abs(direction[:,0,None])*dy*(z-.5))
    flow = np.sum(velocity*direction[:,None,:],axis=2)
    # Minus the strong jump applied to T_here=300, T_there=310 K.
    close(faces[:,4], -10*area*(np.minimum(flow,0.)@w), 2.e-17)
    close(faces[:,5], -10*area*(np.maximum(flow,0.)@w), 2.e-17)
    # For constant traces the cell volume terms vanish. Each cell's other
    # exterior faces carry the opposite integrated normal flow. The pair's
    # net inflow is thus (300-310)*integral(u.n). Use plateau pairs where
    # Gauss integration of the external faces is exact.
    plateau = (x > 145) | (x < -52)
    external = np.sum(reference(x[plateau],y[plateau])*direction[plateau],axis=1)
    close(faces[plateau,4:6].sum(axis=1), -10*area[plateau]*external, 3.e-17)
    assert np.any(external<0) and np.any(external>0)
    if n==2:
        first = np.loadtxt(out/'jump-0')
        crossing = first[first[:,6]==1]
        assert len(crossing)==4 and np.max(abs(crossing[:,4:6]))>1.e-8
        print('cross-rank rows',crossing[0,:6])


def controls(n):
    def case(name):
        return root/f'{name}-{n}'/'out'

    for name in ('dg','lift','mixed','supg'):
        out = case(name)
        samples = rows(out,'samples')
        x,y = samples[:,1:3].T
        correction = drift if name in ('mixed','supg') else np.zeros(2)
        expected = reference(x,y)+correction
        close(samples[:,3:5],expected,5.e-19)
        close(samples[:,5:7],expected,5.e-19)
        close(samples[:,7],strain_xx(x,y),1.e-19)
        assert np.any((abs(expected[:,0]-correction[0])>1.e-11)&(abs(expected[:,0]-correction[0])<2.e-10))
        data = rows(out,'volume')
        rows1 = data[data[:,0]==1]
        assert len(np.unique(rows1[:,1:3],axis=0))==len(rows1)==512
        # integral of Q2 center test = (2/3)^2 * area
        selected = rows1[rows1[:,1]>140]
        close(selected[:,5],capacity,1.e-7)
        close(selected[:,3], -dx*dy*4/9*(plate+correction)[0],2.e-17)
        if name=='supg':
            speed = np.linalg.norm(drift-plate)
            peclet = diameter*speed*capacity/(4*.02)
            tau = diameter*(1/np.tanh(peclet)-1/peclet)/(4*speed*capacity)
            close(rows1[rows1[:,1]<-55,4],tau,1.e-6)
            print(name,n,'tau',tau)
        else:
            before, after = read(out,0),read(out)
            band = (after['x']>=140)&(after['x']<=175)&(after['y']>30)&(after['y']<100)
            assert band.any()
            close(after['x'],before['x'],0)
            close(after['y'],before['y'],0)
            change = after['T']-before['T']
            close(change[band],-dt*(plate+correction)[0],6.2e-5)
            print(name,n,'center RHS action',selected[0,3],'plateau K',change[band].min(),change[band].max())

    faces(case('dg'),n)
    inlet = rows(case('inflow'),'inlet')
    assert len(inlet)==len(set(inlet[:,1]))==4
    close(inlet[:,2], 3.125e-7/4,2.e-17)
    f = read(case('inflow'))
    close(read(case('inflow'),0)['T'],300.,0.)
    assert np.min(f['T'][f['x']==187.5])>300.05
    # Per-cell Q2 Simpson moments. Each DG cell contributes its own trace.
    assert len(f['x'])==512*9
    wx = np.where((f['x']+62.5)%dx==0,1,4)
    wy = np.where(f['y']%dy==0,1,4)
    change = np.sum(wx*wy*(f['T']-300.))*dx*dy/36
    # The right-wall inflow displaces .0025 m in a cell of width 1.953125 m.
    # Check response scale and sign, without imposing exact first-step equality.
    assert 2.9<change<3.4, change
    print('wall initial source',inlet[:,2].sum(),'integrated finite-step change',change)

    for name,delta in [('mixed',0.),('changing',5.e-11)]:
        hist = rows(case(name),'history')
        expected = reference(*hist[:,:2].T)+drift
        for index,weight in [(2,1),(4,0),(6,.5),(8,2)]:
            close(hist[:,index:index+2],expected+[weight*delta,0.],5.e-19)
        residual = abs(hist[:,10]/dt+np.sum((expected+[delta/2,0.])*hist[:,11:13],axis=1))
        close(hist[:,13],residual,1.e-18)

    # Invert the uncapped alpha=1 viscosity for the global velocity maximum.
    # Use the measured scalar range, allowing for Float32 output roundoff.
    out = case('mixed')
    field_range = np.ptp(2*read(out)['T']-read(out,0)['T'])
    hist = rows(out,'history')
    v = rows(out,'volume')
    speeds = np.linalg.norm(drift-plate)
    estimates = []
    for _,x,y,_,viscosity,_ in v[(v[:,0]==2)&(v[:,1]<-52)&(v[:,2]==46.875)]:
        if viscosity < .99*.052*capacity*speeds*diameter:
            residual = hist[abs(hist[:,0]-x)<dx/2,13]
            assert len(residual)==9
            estimates.append(.11*diameter*np.hypot(250,125)*speeds*max(residual)*capacity/(field_range*viscosity))
    assert len(estimates)>=2
    close(estimates,speeds,1.e-15)
    print('physical maximum m/s',estimates[0],speeds)

    wall = rows(case('wall'),'wall')
    step = wall[wall[:,0]==1]
    assert len(step)==132
    # Top uses the FE correction. Right uses the prescribed physical velocity.
    close(step[(step[:,2]==125)&(step[:,1]>140),3],0,0)
    close(step[(step[:,2]==125)&(step[:,1]<-52),3],1,0)
    close(step[step[:,1]==187.5,3],0,0)


for ranks in (1,2):
    controls(ranks)

# One mid-cell point per column avoids choosing a trace at a DG face.
import matplotlib.pyplot as plt
out = root/'dg-2/out'
f = read(out)
change = f['T'] - read(out,0)['T']
section = np.where((f['y']==46.875)&((f['x']+62.5)%dx==dx/2))[0]
indices = section[np.argsort(f['x'][section])]
x = f['x'][indices]
assert len(np.unique(x))==len(x)==128
fig, ax = plt.subplots(figsize=(7.3,3.15), layout='constrained')
ax.plot(x,-1.e3*dt*reference(x,46.875)[:,0], color='#005c72', lw=2, label='Characteristic')
ax.plot(x,1.e3*change[indices], 'o', ms=3, color='#ad451f', mfc='none', label='DG cell centers')
ax.set(xlabel='Horizontal position (m)', ylabel='Temperature change (mK)', ylim=(-3.1,3.1))
ax.spines[['top','right']].set_visible(False)
ax.legend(loc='upper left',frameon=False)
fig.savefig(root/'temperature.png',dpi=170)
