"""An independent action on the manufactured ASPECT pair, in physical row order."""
from pathlib import Path
import os
import csv
import numpy as np
from plane import Plane, wide, read, recover, peak, magnitude, G, Dc, b, balance, compression


def run(name, strike, normal):
    base = Path(os.environ["z"])/name/"stage"
    o = Plane(strike,normal)
    pair = read(base/"fixed.bin",o)
    candidates,seed,donor,formed,total,wall,bulk,spring,fracture = np.loadtxt(base/"fixed.txt",dtype=wide)
    assert candidates>seed+donor and seed==64
    residual = np.fromfile(base/"residual.bin",wide).reshape(2,-1)
    tangent = np.loadtxt(base/"tangent.txt")
    for i,side in enumerate((pair.mid,pair.end)):
        s,keys = side.s,side.keys
        f = recover(o,s)
        C = o.integral(f["F"]*o.R)/G
        drive = o.integral(f["F"]*f["Z"])
        h = pair.mid.s.time
        if not i:
            speed,force,slope = balance(compression,np.ones(len(keys),wide),h,C[keys],drive[keys])
            rate_error = peak(speed-s.V[keys])
            assert min(slope)>0 and rate_error<1.e-6
        else:
            force = (drive[keys]-2*h*pair.mid.s.V[keys])/C[keys]
            rate_error = 0
            expected = s.shear*f["resultant"]/(2*G)
            assert abs(expected-wall)<1.e-9
            assert peak(np.array([bulk-f["bulk"],spring-f["spring"],fracture-f["fracture"]]))<1.e-9

        # Independent Cartesian bulk and face assembly. Retain both force
        # components before eliminating wall rows or the redundant pressure.
        u = s.u[:o.nu]
        x = o.w*f["A"]*o.metric.cos2
        y = o.w*f["A"]*o.metric.sin2
        load = np.r_[o.ay.T@x-o.ax.T@y,o.ax.T@x+o.ay.T@y]
        rm = o.K0@u+o.C.T@(o.pressure_nodes(s.u)/G)-load
        native = residual[i]
        mixed = np.r_[native[:2*o.full_nodes].reshape(2,-1)[:,o.free].ravel(),native[2*o.full_nodes:]]
        residual_error = peak(mixed-np.r_[rm,o.C@u])
        rng = np.random.default_rng(20261219)
        virtual = rng.uniform(-1.e-6,1.e-6,o.nu)
        work_error = abs(G*(virtual@load-o.w@(f["A"]*(o.B[:,:o.nu]@virtual))))
        test = np.sin(np.arange(len(o.w)))*.001
        transpose = abs(o.ds@(s.f*o.integral(test))-o.w@(s.f[o.station]*o.R*test))
        affected = slice(3816,3825)
        assert not s.d[affected].any() and not o.eligible(C>0)[3822]
        support = o.meet[11*36+28].indices
        assert len(support)==total and (C[support]>0).sum()==formed
        assert 0<formed<total and len(keys)==seed+donor
        lower = o.live(o.base)
        assert np.array_equal(o.meet[11*36+27].indices,np.flatnonzero((C>0)&~lower))
        def margin_error(tau):
            intact = f["surface"][affected]-o.N[:,affected].T@(o.w*magnitude*tau*tau/(2*G))
            return peak((intact-side.rows[affected])/o.mass[affected])
        virgin = margin_error(G*f["Z"])
        missing_R = margin_error(G*f["Z"]-s.f[o.station])
        ux,uy = np.split(u,2)
        unrotated = margin_error(s.shear+G*(o.ay@ux+o.ax@uy)-o.R*s.f[o.station])
        flat_wall = abs(G*(o.ds@o.integral(f["A"])-o.w@(f["A"]*o.metric.cos2)))
        force_error = peak(force-s.f[keys])
        transfer = peak(f["A"]-side.A)/peak(f["Z"])
        capacity = peak(C[keys]/side.C[keys]-1)
        weak = max(o.integral(f["H"]*o.R))*compression*b/(G*Dc)
        phase = peak((f["phase"]-side.rows)/o.mass)
        fd = tangent[3*i:3*(i+1),2::2]
        result = dict(case=name,stage=i,candidates=candidates,new=donor,formed=formed,hits=total,
                      peak_Pa=peak(force),force_Pa=force_error,rate=rate_error,capacity=capacity,
                      transfer=transfer,weak=weak,mixed=residual_error,phase=phase,
                      virtual=work_error,transpose=transpose,bulk_fd=fd[-1,0],phase_fd=fd[-1,1],
                      force_fd=fd[-1,2],omit_R=missing_R,virgin=virgin,flat_frame=unrotated,
                      flat_resultant=flat_wall,wall=wall)
        print(result,flush=True)
        assert max(fd[-1])<1.e-8 and fd[1,2]<fd[0,2]/30
        assert min(virgin,missing_R,unrotated)>1.e-9 and flat_wall>1.e-6
        assert transfer<1.e-11 and capacity<1.e-11 and weak<1 and phase<1.e-12 and force_error<1
        assert max(work_error,transpose)<1.e-11 and residual_error<1.e-13
        yield result


if __name__=="__main__":
    with (Path(os.environ["z"])/"fixed.csv").open("w") as stream:
        writer = None
        for args in (("fixed",6,6),("normal",6,8),("strike",8,6)):
            for row in run(*args):
                if writer is None:
                    writer = csv.DictWriter(stream,list(row),lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
