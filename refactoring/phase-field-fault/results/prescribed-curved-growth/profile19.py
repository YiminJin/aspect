"""Separate symbolic/numeric timing on saved Newton systems with bundled UMFPACK."""
import ctypes as ct
from pathlib import Path
import sys
import time

import numpy as np
from scipy.sparse.linalg import splu

from chart import loading, save, G, columns
from propagate import case
from mechanics import Mechanics
import mechanics


def measure(matrix,lib):
    # deal.II bundled long-index UMFPACK. Use for profiling only.
    def ptr(a):
        return ct.c_void_p(a.ctypes.data)
    matrix.sort_indices()
    args = (matrix.indptr.astype(np.int64),matrix.indices.astype(np.int64),matrix.data)
    pointers = [ptr(a) for a in args]
    control,info = np.empty(20),np.empty(90)
    lib.umfpack_dl_defaults(ptr(control))
    control[5] = 3
    size = ct.c_long(matrix.shape[0])
    symbolic,numeric = ct.c_void_p(),ct.c_void_p()
    t = time.process_time()
    assert lib.umfpack_dl_symbolic(size,size,*pointers,ct.byref(symbolic),ptr(control),ptr(info)) == 0
    s = time.process_time()
    assert lib.umfpack_dl_numeric(*pointers,symbolic,ct.byref(numeric),ptr(control),ptr(info)) == 0
    done = time.process_time()
    lib.umfpack_dl_free_numeric(ct.byref(numeric))
    lib.umfpack_dl_free_symbolic(ct.byref(symbolic))
    out = dict(size=matrix.shape[0],nnz=matrix.nnz,symbolic=s-t,numeric=done-s,umf_fill=info[43]+info[44])
    for name,options in (("original",{}),("symmetric",{"options":dict(SymmetricMode=True)})):
        start = time.process_time()
        factor = splu(matrix,permc_spec="MMD_AT_PLUS_A",diag_pivot_thresh=.001,**options)
        out[name] = time.process_time()-start
        out[name+"_fill"] = factor.nnz
    return out


def run(root,name,lib,steps):
    spec = case(name)
    o = spec.plane()
    solver = Mechanics(o,spec.pressure_MPa*1.e6,1.)
    folder = root/"work"/name
    for step in steps:
        old = loading.read(folder/f"step{step-1:04d}.npz")[1]
        mid,end = loading.read(folder/f"step{step:04d}.npz")
        for label,stage,lower,h in (("m",mid,old,mid.time-old.time),("e",end,mid,0.)):
            rm,rd,_,_,data = solver.evaluate(old,stage.u,stage.d,stage.shear,h,stage.slip)
            free = stage.d > lower.d
            matrices = []
            def capture(matrix,**kwargs):
                matrices.append(matrix.copy())
                return splu(matrix,**kwargs)
            mechanics.splu = capture
            solver.correction(rm,rd,data,free)
            yield dict(name=name,step=step,stage=label,**measure(matrices[0],lib))


if __name__ == "__main__":
    root = Path(sys.argv[1])
    save(root/"data/factors.csv",list(run(root,sys.argv[2],ct.CDLL(sys.argv[3]),map(int,sys.argv[4:]))))
