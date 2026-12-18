"""Compare total throughput of the same full mixed sparse factorizations."""
import ctypes
import os
from multiprocessing import get_context
import sys
from pathlib import Path
from time import process_time, perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"curved-centroid-audit"))
from archive import case
from sparse19 import Factor


def measure(n):
    start = process_time()
    for _ in range(n):
        lu = Factor(library,matrix)
    return process_time()-start


if __name__=="__main__":
    library = ctypes.CDLL(os.environ["UMFPACK"])
    matrix = case("3_p_0").plane().K.tocsc()
    matrix.sum_duplicates()
    print("workers,jobs,cpu_s,elapsed_s,per_second",flush=True)
    for jobs in (1,2,4):
        with get_context("fork").Pool(jobs) as pool:
            start = perf_counter()
            cpu = sum(pool.map(measure,[32//jobs]*jobs))
            dt = perf_counter()-start
            print(jobs,32,cpu,dt,32/dt,sep=",",flush=True)
