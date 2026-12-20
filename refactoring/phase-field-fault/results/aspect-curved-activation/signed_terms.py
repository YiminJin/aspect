"""Check the oscillating moment identity on actual ASPECT states using 65-digit contractions."""
from mpmath import mp
import numpy as np
from geometry_audit import Oracle, coefficients, exact
from precise_rays import Chart
from windows import root, seed, read
from activation_plane import ActivationPlane
from check_entry import table


def measure(o,oracle,name):
    folder = root/"native"/name/"stage"
    observed = (1067,1304,1303,1315)
    previous = {k:(mp.zero,mp.zero,mp.zero,mp.zero) for k in observed}
    details = []
    for j,path in enumerate(sorted(folder.glob("step*.bin")),1):
        pair = read(path,o)
        if len(pair.mid.keys)==64:
            continue
        terms = []
        for side in (pair.mid,pair.end):
            s = side.s
            field = coefficients(o,s)
            values = {}
            for k in observed:
                C,D = oracle.contract(k,field,exact(np.longdouble(s.shear)))
                assert C>0 and abs(C/exact(side.C[k])-1)<1.e-11
                U = exact(s.slip[k])
                Cf = C*exact(s.f[k])
                assert abs(D-Cf-U)<mp.mpf("1e-11")*(abs(D)+abs(Cf)+abs(U))
                values[k] = C,D,Cf,U
            terms.append(values)
        for k in observed:
            cn,dn,pn,un = previous[k]
            cm,dm,pm,um = terms[0][k]
            ce,de,pe,ue = terms[1][k]
            curvature = de-2*dm+dn
            residual = pe-2*pm+pn-curvature
            normalizer = abs(pe)+abs(pn)+2*abs(pm)+abs(de)+2*abs(dm)+abs(dn)
            assert abs(residual)<mp.mpf("1e-11")*normalizer
            start = dn/cn if cn else dm/cm
            # Product difference of D=C Zbar. At birth set Cn Zbar_n
            # exactly to zero without computing either old force or Dn/Cn.
            reference = dm/cm
            geometry = (ce-2*cm+cn)*reference
            strain = ce*(de/ce-reference)+cn*(start-reference)
            assert abs(geometry+strain-curvature)<normalizer*mp.mpf("1e-56")
            record = dict(run=name,step=j,key=k,Cn=cn,Cm=cm,Ce=ce,Dn=dn,Dm=dm,De=de,
                          minus_old=-pn/ce,mid=2*pm/ce,bend=curvature/ce,
                          capacity_term=geometry/ce,strain_term=strain/ce,force=pe/ce,
                          residual=residual/ce,relative=abs(residual)/normalizer,slip=ue-2*um+un,
                          frozen=int(ce==cm==cn))
            details.append({key:(mp.nstr(value,30) if isinstance(value,mp.mpf) else value)
                            for key,value in record.items()})
        previous = terms[1]
    return details


if __name__=="__main__":
    o,oracle = ActivationPlane(),Oracle(Chart())
    results = []
    for name in ("e1","e8","e16","s16","u8"):
        results.extend(measure(o,oracle,name))
        table(root/"signed.csv",results)
        print(name,len(results),flush=True)
