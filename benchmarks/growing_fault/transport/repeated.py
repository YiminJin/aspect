"""Two Cartesian slabs: independently transport the resolved six-component parcel to another endpoint."""
import math
import numpy as np
from check import table, DT, H, G, B, IMPEDANCE, M


from cartesian import advance, basis


def check_repeated(output,step):
    oldtag = f'{step-1:04d}'
    tag = f'{step:04d}'
    old = table(output,f'points-{oldtag}-r*.csv',('cell','q'))
    new = table(output,f'points-{tag}-r*.csv',('cell','q'))
    flow = table(output,f'parcel-{oldtag}-r*.csv',('cell','q'))
    gradients = table(output,f'parcel-{tag}-r*.csv',('cell','q'))
    section = table(output,f'sections-{tag}.csv',('section',))[('1',)]
    z,w = np.polynomial.legendre.leggauss(8)
    z, w = (1+z)/2, w/2
    x,y = np.meshgrid(z,z,indexing='ij')
    q,dx,dy = basis(x.ravel(), y.ravel())
    area = np.outer(w,w).ravel()
    mass = q.T @ (area[:,None]*q)
    keys = [sorted(k for k in old if old[k]['section']==i) for i in range(2)]

    def get(records, selected, columns):
        return np.array([[records[k][c] for c in columns] for k in selected])
    at_points=[]
    velocity=[]
    tensors=[]
    for i,selected in enumerate(keys):
        xyw = get(old,selected,('x','y','weight'))
        shape = basis(xyw[:,0]-i,xyw[:,1])[0]
        at_points.append(shape)
        def project(values):
            return np.linalg.solve(mass, shape.T @ (xyw[:,2,None]*values))
        velocity.append(project(get(flow,selected,('u','v'))))
        tensors.append(project(get(old,selected,('tauxx','tauyy','tauxy','Axx','Ayy','Axy'))))
    parents = {(i,0): a for i,a in enumerate(tensors)}
    flow = {(i,0): v for i,v in enumerate(velocity)}
    def exterior(time, _points):
        return np.array([15+50000*time,-8.,30+30000*time,0,0,0])
    fields = advance(parents, flow, exterior, 1., (step-1)*DT, DT)
    result = np.array([fields[i,0] for i in range(2)])
    tensors = np.array(tensors)

    i=1
    sel=keys[i]
    shape=at_points[i]
    prev=get(old,sel,('Axx','Ayy','Axy'))
    increment = shape @ (result[i,:,3:] - tensors[i,:,3:])
    beta = section['beta']
    c, s = math.cos(2*beta), math.sin(2*beta)
    # A formed receiver carries the Mode II strain. Orthogonally project the
    # arriving increment on sym(t x n), whose squared tensor norm is 1/2.
    shear_increment = (increment[:,1]-increment[:,0])*s + 2*increment[:,2]*c
    plane = np.array([-.5*s, .5*s, .5*c])
    strains = prev + shear_increment[:,None] * plane

    strain_increment=max(abs(strains-prev).ravel())
    if min(np.max(np.abs(prev)), strain_increment)<1e-10:
        raise ValueError("This interval failed to exercise incoming cohesive strain")
    area=get(old,sel,('weight',)).ravel()
    phi=(get(old,sel,('phi',))+get(new,sel,('phi',))).ravel()/2
    fraction=M*phi*(1+phi)/(M*phi*(1+phi)+(1-phi)**2)
    ux,vx,uy,vy=get(gradients,sel,('ux','vx','uy','vy')).T
    def response(stress,companion):
        xx,yy,xy=stress.T
        ax,ay,axy=companion.T
        parent_shear=(ay-ax)*s+2*axy*c
        resolved=B*(.5*(yy-xx)*s+xy*c+G*H*((vy-ux)*s+(vx+uy)*c))
        scale=area*math.cos(beta)/H
        free=sum(scale*(fraction*(resolved/(G*B)+parent_shear)-parent_shear))
        mobility=sum(scale*fraction/(G*B))
        rate=free/(1+IMPEDANCE*mobility)
        local=fraction*(resolved+G*B*parent_shear-IMPEDANCE*rate)/G
        work=np.dot(area,B*(xy+G*H*(vx+uy))-G*(local-B*parent_shear)*c)
        return np.array([rate,work]), 2*local[:,None]*plane-companion

    arriving=shape@result[i,:,:3]
    expected, endpoint_strain = response(arriving,strains)
    stale, _ = response(arriving,prev)
    physical_strain = get(new,sel,('Axx','Ayy','Axy'))
    np.testing.assert_allclose(endpoint_strain,physical_strain,rtol=1e-7,atol=1e-10,
                               err_msg="Receiving parcel cohesive strain tensor")

    observed=[section['V'],float((output/f'parcel-work-{tag}.txt').read_text())]
    print(f'Step {step}, arriving (rate, work) {expected}, measured {observed}, stationary-strain control {stale}')
    print(f'Step {step}, maximum absolute strain component: incoming {np.max(np.abs(prev)):.12g}, '
          f'DG increment {np.max(np.abs(increment)):.12g}, projected increment {strain_increment:.12g}, '
          f'reconstructed endpoint {np.max(np.abs(endpoint_strain)):.12g}, '
          f'endpoint error {np.max(np.abs(endpoint_strain-physical_strain)):.12g}')
    error=abs(observed-expected)
    if not np.all(np.isfinite(error) & (error<[1e-11,1e-8])):
        raise ValueError(f'Step {step} parcel discrepancy {error}')
    if not all(abs(stale-expected)>[1e-10,1e-7]):
        raise ValueError("Stationary strain passed receiving-slab check")
