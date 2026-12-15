"""Two stationary controls and normal publication. Integrals per metre of trace."""
from pathlib import Path
import sys
import numpy as np
from numpy.polynomial.legendre import leggauss, legvander

from endpoint import check, save, G
from evolution import aging

width, height, dt, ell = .015625,.5,.125,1/32
dx, dy = width/2, height/256
nodes, weights = leggauss(8)
weights /= 2
Q = legvander(nodes,2)
coeff = np.diag([1,3,5])@Q.T*weights
project = Q@coeff
edge = legvander(np.array([-1.,1.]),2)@coeff
extrapolate = legvander(np.array([-1.,1.]),7)@np.linalg.inv(legvander(nodes,7))


def surface(field):
    """DGQ2 volume and symmetric interior faces in both directions."""
    total = field.mean(axis=(0,1))@weights@weights
    for values, h, transverse in ((field,dx,dy),(field.transpose(1,0,3,2),dy,dx)):
        derivative = (np.column_stack((0*nodes,1+0*nodes,3*nodes))@coeff)*(2/h)
        grad = derivative@values
        total += ell**2*((grad**2).mean(axis=(0,1))@weights@weights)
        limits, slope = edge@values, edge@grad
        jump = limits[:-1,:,1]-limits[1:,:,0]
        faces = jump*(90*jump/h-slope[:-1,:,1]-slope[1:,:,0])
        total += ell**2*transverse/(width*height)*np.sum(faces@weights)
    return 12*height*total


def phase_test(leg,mid_stress,f):
    # Reconstruct the original tensor-product Bernstein test at the transported phase.
    from slab import surface as stiffness
    x,y = leg[:,:2].T
    ix,iy = (x/dx).astype(int),(y/dy).astype(int)
    order = np.lexsort((np.round(y/dy-iy,10),np.round(x/dx-ix,10),iy,ix))
    def cells(z):
        return z[order].reshape(2,256,8,8)
    a = (nodes+1)/2
    basis = np.column_stack(((1-a)**2,2*a*(1-a),a*a))
    mass = basis.T@(weights[:,None]*basis)
    dual = np.linalg.solve(mass,basis.T*weights)
    d = cells(leg[:,7])
    D = dual@d@dual.T
    check(basis@D@basis.T,d)
    def indices(field):
        return field.transpose(0,2,1,3).reshape(6,768)
    xrows = stiffness(2,ell/width)@indices(D@mass)*width*dy
    yrows = (stiffness(256,ell/height)@indices(mass@D).T).T*height*dx
    Y = 24*(1+3*d)/(1-d)**3*(cells(mid_stress)-f)**2/(2*G)
    test = basis.T*weights
    residual = 12*(dx*dy/9+xrows+yrows)-dx*dy*indices(test@Y@test.T)
    i,j = np.unravel_index(residual.argmin(),residual.shape)
    minimum = residual[i,j]
    kkt = np.max(np.clip(-residual*9/(dx*dy*12),0.,1-indices(D)))
    return dict(ix=i,iy=j,minimum=minimum,kkt=kkt,fails=int(minimum < -1.e-10 or kkt>=5.e-10))


def quantities(data):
    x,y,w,u,v,div,d,new_d,resolved,remainder,a,t,signed,absolute,B,A,T,S,C,E = data.T
    w = w/width
    # Place samples by physical cell and Gauss coordinates. The projection is tensor product.
    ix,iy = (x/dx).astype(int),(y/dy).astype(int)
    order = np.lexsort((np.round(y/dy-iy,10),np.round(x/dx-ix,10),iy,ix))
    def grid(z):
        return z[order].reshape(2,256,8,8)
    check(grid(x),np.broadcast_to(dx*(np.arange(2)[:,None,None,None]+(.5+.5*nodes[:,None])),(2,256,8,8)))
    def flux(z):
        # Zero inflow. Evaluate outward flux using incoming native traces at each side.
        # The divergence contribution accounts for the advective (nonconservative) form.
        normal = np.stack((-(edge[0]@grid(u)[0]),edge[1]@grid(u)[1]))
        trace = np.stack((extrapolate[0]@grid(z)[0],extrapolate[1]@grid(z)[1]))
        return dt*(w@(div*z)-dy/width*np.sum((np.maximum(normal,0.)*trace)@weights))

    def mobile(phase):
        H = 24*phase*(1+phase)/(1-phase)**2
        return H,H/(1+H)
    H,F = mobile(d)
    new_H,new_F = mobile(new_d)
    def divide(z,m):
        return np.divide(z,m,out=np.zeros_like(z),where=m>0.)
    rescale = divide(a,F)*(new_F-F)
    # The native remainder and DG increment are in engineering mobile strain.
    correction = new_F*(resolved+remainder)
    projected_t = project@grid(t)@project.T
    diff = A-a
    check(w.sum(),height)
    return dict(U=w@a, change=w@diff, local=w@abs(diff), peak=max(abs(diff)),
        left=w@(2*(1-x/width)*diff),right=w@(2*x/width*diff),
        signed=w@(S-signed),absolute=w@(C-absolute), fraction=w@(new_F-F),
        phase=w@(new_d-d), stress=w@(T-t), projected=max(abs(projected_t-grid(T)).ravel()),
        rescale=w@rescale, dg=w@(resolved*new_F), native=w@(remainder*new_F),
        limit=w@(diff-rescale-correction), bulk=w@(E-B),
        spring=G/2*(w@(divide(A*A,new_H)-divide(a*a,H))),
        surface=surface(grid(new_d))-surface(grid(d)), active=w@((d>0).astype(float)),
        area_change=w@((new_d>0).astype(float)-(d>0).astype(float)),
        speed=max(abs(u)), normal=max(abs(v)),divergence=max(abs(div)), volume=dt*(w@div),
        flux=flux(a), phase_flux=flux(d), signed_flux=flux(signed), stress_flux=flux(t),
        flux_gap=w@diff-flux(a))


def analyze(folder, profile, mode):
    raw = np.loadtxt(folder/"legs.txt").reshape(2,2,-1,20)
    prior = None
    for i,(incoming,outgoing) in enumerate(raw,1):
        key = dict(profile=profile,mode=mode,step=i)
        for name,leg in (("incoming",incoming),("outgoing",outgoing)):
            check(leg[:,:3],raw[0,0,:,:3])
            legs.append(dict(**key,leg=name,**quantities(leg)))
        if prior is not None:
            check(prior,incoming[:,10:15])
        prior = outgoing[:,15:]
        with (folder/f"step-{i}-0.txt").open() as stream:
            time,h,left,right,rate,slip,f,age = np.fromstring(stream.readline(),sep=" ")
            points = np.loadtxt(stream)
        w = points[:,2]/width
        before,trial,final = np.split(points[:,3:],3,axis=1)
        for observed, target in ((before,incoming[:,15:]),(trial,outgoing[:,10:15]),(final,prior)):
            check(observed,target[:,[1,0,2,3]])
        signed = w@(trial[:,2]-before[:,2])
        check(h*(left+right)/2,signed,1.e-13)
        if profile == "signed":
            if i==1:
                expected = float((folder.parent/"age.txt").read_text())
            expected = aging(expected,rate,h)
            check(age,expected)
        check(left,right)
        phase = phase_test(incoming,(trial[:,0]+before[:,0])/2,f)
        increment = trial[:,1]-before[:,1]
        arriving = prior-incoming[:,10:15]
        steps.append(dict(**key, **phase, left=left,right=right,slip=slip,age=age,f=f,
            raw=w@increment,local=w@abs(increment),accepted=w@arriving[:,0],
            signed=w@arriving[:,2],absolute=w@arriving[:,3],
            incoming=legs[-2]["change"],outgoing=legs[-1]["change"],
            closure=w@arriving[:,0]-w@increment-legs[-2]["change"]-legs[-1]["change"]))
        assert abs(steps[-1]["closure"])<1.e-16
        if profile=="original" and mode=="twin" and i==2:
            check([steps[-1]["raw"],steps[-1]["accepted"]],[4.45917122e-9,-169.1863755e-9],1.e-15)
        if profile=="compatible" and mode=="stationary":
            assert steps[-1]["local"]<1.e-12 and abs(signed)<1.e-12


if __name__ == "__main__":
    root,out = map(Path,sys.argv[1:3])
    steps,legs = [],[]
    for profile in ("original","compatible","signed"):
        for mode in (("twin",) if profile=="signed" else ("stationary","projection","twin")):
            analyze(root/profile/mode,profile,mode)
            save(out,"publication",steps)
            save(out,"legs",legs)
