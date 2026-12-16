"""Reread accepted physical records, independently of rank and DoF ordering."""
import numpy as np
from mixed import peak


class Records:
    def __init__(self,folder,nx,ny):
        self.folder = folder
        self.nx,self.ny = nx,ny
        out = folder/"out"
        self.log = np.loadtxt(out/"steps.txt",ndmin=2)
        self.cuts = np.fromfile(out/"cuts.bin").reshape(len(self.log),8*nx,12)
        self.cost = np.loadtxt(folder/"cost")
        assert peak(self.cuts[:,:,0]-self.log[:,0,None])==0
        assert peak(np.diff(self.log[:,0])-1)==0
        assert peak(np.diff(self.log[:,1])-self.log[1:,2])<=np.spacing(self.log[-1,1])

        def read(field,size):
            return [np.memmap(p,dtype=float,mode="r").reshape(len(self.log),-1,size)
                    for p in sorted(out.glob(field+"-*.bin"))]
        self.fields = read("fields",35)
        self.points = read("points",10)
        self.u_indices = self.nodes(2)
        self.p_indices = self.nodes(1)

    def nodes(self,degree):
        cell = np.arange(self.nx*self.ny)[:,None]
        local = np.arange((degree+1)**2)
        ix = degree*(cell%self.nx)+local%(degree+1)
        iy = degree*(cell//self.nx)+local//(degree+1)
        return iy*(degree*self.nx+1)+ix

    def frame(self,k):
        fields = np.concatenate([a[k] for a in self.fields])
        points = np.concatenate([a[k] for a in self.points])
        fields = fields[np.lexsort((fields[:,1],fields[:,2]))]
        points = points[np.argsort(points[:,1])]
        nx,ny = self.nx,self.ny
        assert peak(points[:,0]-self.log[k,0])==peak(fields[:,0]-self.log[k,0])==0
        assert peak(points[:,1]-np.arange(32*nx*ny))==0
        assert peak(points[:,2]-points[:,1]//(4*ny))==0
        assert peak(fields[:,1]*nx+fields[:,2]*2*ny*nx-np.arange(nx*ny))==0
        return fields,points.reshape(8*nx,4*ny,-1).transpose(1,0,2)

    def solution(self,fields,free):
        def continuous(mapping,values):
            x = np.empty(mapping.max()+1)
            x[mapping] = values
            assert peak(x[mapping]-values)<1.e-14
            return x
        v = [continuous(self.u_indices,fields[:,j:j+9]) for j in (3,12)]
        for x in v:
            assert peak(np.delete(x,free))==0.
        pressure = continuous(self.p_indices,fields[:,21:25])
        assert pressure[0]==0.
        return np.r_[v[0][free],v[1][free]],pressure[1:]


def compare(root,base,name):
    original,other = [Records(root/key,8,32) for key in (base,name)]
    # A resumed run starts at the first *new* accepted time.
    start = int(other.log[0,0])
    expected = original.log[start:]
    assert np.array_equal(expected[:,:3],other.log[:,:3])
    change = abs(original.cuts[start:]-other.cuts)
    fields = np.zeros(35)
    points = np.zeros(10)
    for k in range(len(expected)):
        u,q = original.frame(start+k)
        v,r = other.frame(k)
        fields = np.maximum(fields,np.max(abs(u-v),axis=0))
        points = np.maximum(points,np.max(abs(q-r),axis=(0,1)))
    assert peak(fields[25:34])==peak(points[:6])==0
    error = np.max(change,axis=(0,1))
    return dict(base=base,name=name,first=start,count=len(expected),phase=peak(fields[25:34]),
                disp_m=peak(fields[3:21]),pressure_G=peak(fields[21:25]),mean_Pa=fields[34],
                age_s=error[3],slip_m=error[4],travel_m=error[5],mid_m_s=error[6],mid_Pa=error[7],
                mid_age_s=error[8],inventory_m=error[10],endpoint_Pa=error[11],
                stress_Pa=points[6],shear=points[7],signed=points[8],absolute=points[9],
                work_J_m=peak(expected[:,13]-other.log[:,13]),
                storage_J_m=peak(expected[:,9]-other.log[:,9]))
