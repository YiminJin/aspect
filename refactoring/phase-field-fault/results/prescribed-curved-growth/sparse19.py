"""Optional long-index UMFPACK and central-inversion correction subspace."""
import ctypes as ct
import time

import numpy as np
from scipy import sparse as sp


def pointer(array):
    return ct.c_void_p(array.ctypes.data)


class Factor:
    """Use deal.II's bundled UMFPACK dl interface on binary64 CSC arrays."""

    def __init__(self,lib,matrix):
        matrix.sort_indices()
        assert matrix.dtype == np.float64 and matrix.has_canonical_format
        self.lib = lib
        self.arrays = (matrix.indptr.astype(np.int64),matrix.indices.astype(np.int64),matrix.data)
        self.values = tuple(map(pointer,self.arrays))
        parameters = np.empty(20)
        info = np.empty(90)
        lib.umfpack_dl_defaults(pointer(parameters))
        parameters[5] = 3   # symmetric ordering
        parameters[7] = 0   # the caller applies a residual correction
        self.storage = (parameters,info)
        self.options = tuple(map(pointer,self.storage))
        symbolic = ct.c_void_p()
        self.numeric = ct.c_void_p()
        size = ct.c_long(matrix.shape[0])
        start = time.process_time()
        status = lib.umfpack_dl_symbolic(size,size,*self.values,ct.byref(symbolic),*self.options)
        self.analysis = time.process_time()-start
        if status:
            raise ArithmeticError(("symbolic",status))
        try:
            status = lib.umfpack_dl_numeric(*self.values,symbolic,ct.byref(self.numeric),*self.options)
            if status:
                raise ArithmeticError(("numeric",status))
        finally:
            lib.umfpack_dl_free_symbolic(ct.byref(symbolic))
        self.nnz = int(info[43]+info[44])

    def solve(self,rhs):
        assert rhs.flags.c_contiguous and rhs.dtype == np.float64
        solution = np.empty_like(rhs)
        status = self.lib.umfpack_dl_solve(0,*self.values,pointer(solution),pointer(rhs),
                                          self.numeric,*self.options)
        if status:
            raise ArithmeticError(("solve",status))
        return solution

    def __del__(self):
        if getattr(self,"numeric",None):
            self.lib.umfpack_dl_free_numeric(ct.byref(self.numeric))


def parity(n,odd=False):
    """Lift one representative per pair. The odd center is constrained."""
    indices = np.arange(n)
    mask = indices != n-1-indices if odd else np.ones(n,bool)
    i = indices[mask]
    data = np.where(i > n//2,-1.,1.) if odd else np.ones(len(i))
    return sp.csr_matrix((data,(i,np.minimum(i,n-1-i))),shape=(n,(n+int(not odd))//2))


def central(o):
    velocity = parity(o.nu//2,True)
    # The pressure pin is at a corner. Its opposite corner also has zero
    # correction. Keep the single central pressure node.
    p = parity(o.C.shape[0])[1:,1:]
    return sp.block_diag((velocity,velocity,p),format="csr")
