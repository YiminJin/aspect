"""Eligibility and conservative orientation queries on virgin DG columns."""
from dataclasses import dataclass
from time import process_time
import numpy as np
from sections19d import G
from chart import magnitude, wide

tie = 1.e-12
guard = 5.e-12


def lower_bound(bulk,u,S,P,surface):
    shear,diagonal = bulk.cartesian(u,S,P)
    # H'(0)/(2G) = Kf/c². The tensor components here are strains.
    stress2 = (G*shear)**2+(G*diagonal)**2
    action = bulk.N.T@(bulk.w*magnitude*stress2/(2*G))
    return (surface-action)/bulk.mass


def exact(bulk,g,u,S,P,surface,direct):
    """Virgin f=0. Match the assembly order of the trial or recovered parent."""
    q = g.points
    if direct:
        a,b = np.split(u[:bulk.nu],2)
        shear = bulk.ay[q]@a+bulk.ax[q]@b+S/G+P/G*bulk.b[q]
        ex = bulk.ax[q]@a+P/G*bulk.e[q]
        ey = bulk.ay[q]@b-P/G*bulk.e[q]
        # In recovery the subtraction of A promotes Z before scaling by G.
        stress = G*(g.cos2*shear+g.sin2*(ey-ex)).astype(wide)
        drive = bulk.w[q]*magnitude*stress*stress/(2*G)
    else:
        # The trial scales Z before subtracting the wide f/J².
        stress = (G*(S/G*g.cos2+P/G*g.projected+g.B@u)).astype(wide)
        drive = bulk.w[q]*magnitude*stress**2/(2*G)
    return surface[g.rows]-g.test@drive


@dataclass
class Decision:
    record: dict
    u: np.ndarray
    d: np.ndarray
    S: float
    P: float
    mask: np.ndarray
    bound: np.ndarray
    rows: np.ndarray
    queried: np.ndarray
    direct: bool


def screen(registry,mask,u,d,S,P,time,stage,surface,direct=False):
    """Certify remote coefficients including exterior and the exact allowed minimum.

    A mask here excludes every permitted column, even on a failed search
    before first capacity. Missing rows are explicitly marked +infinity in
    the search only. The physical audit always tests the complete rectangle.
    """
    start = process_time()
    bulk = registry.bulk
    virgin = ~mask[bulk.column_of]
    assert not np.any(d[virgin]) and np.any(virgin)
    L = lower_bound(bulk,u,S,P,surface)
    assert np.isfinite(L[virgin]).all()
    allowed = virgin & bulk.allowed
    threshold = bulk.tol/bulk.mass+guard
    uncertain = virgin & (L<=threshold)
    queried = np.zeros(bulk.nx,bool)
    rows = np.full_like(surface,np.inf)
    def visit(j):
        g = registry.get(j)
        assert not mask[j] and not queried[j]
        rows[g.rows] = exact(bulk,g,u,S,P,surface,direct)
        queried[j] = True

    nearby = registry.neighborhood(mask)
    for j in nearby:
        visit(j)
    limit = np.min((rows/bulk.mass)[allowed])
    # Evaluate possible winners in increasing lower-bound order. A new
    # minimum can only decrease the set still requiring inspection.
    need = np.where(allowed,L,np.inf)
    priority = need[bulk.row_columns].min(axis=1)
    must = uncertain[bulk.row_columns].any(axis=1)
    for j in np.argsort(priority,kind="stable"):
        if mask[j] or queried[j] or (not must[j] and priority[j]>limit+tie+guard):
            continue
        registry.expose([j],"expand")
        visit(j)
        indices = bulk.row_columns[j]
        indices = indices[bulk.allowed[indices]]
        limit = min(limit,min(rows[indices]/bulk.mass[indices]))
    used = queried[bulk.column_of]
    assert np.all(L[allowed & ~used]>limit+tie+guard) and not (uncertain & ~used).any()
    assert np.isfinite(limit)
    ratios = rows/bulk.mass
    ties = np.flatnonzero(allowed & (ratios<=limit+tie))
    losses = np.flatnonzero(allowed & (rows < -bulk.tol))
    exterior = virgin & ~bulk.allowed
    remote = virgin & ~np.isin(bulk.column_of,nearby)
    def ids(index):
        return " ".join(map(str,index))
    details = dict(attempt=registry.attempt,stage=stage,us=time*1.e6,S=S,P=P,
                   virgin=sum(~mask),available=np.count_nonzero(~mask[bulk.x.cell]),
                   inconclusive=np.count_nonzero(uncertain),inconclusive_cols=sum(must),
                   columns=ids(np.flatnonzero(queried)),queries=sum(queried),
                   stations=sum(queried[bulk.x.cell]),expansions=sum(queried)-len(nearby),
                   rows=np.count_nonzero(used),minimum=limit,ties=ids(ties),losses=ids(losses),
                   L=L[allowed].min(),outside=L[remote].min(initial=np.inf),
                   beyond=L[remote & allowed].min(initial=np.inf),
                   exterior=np.where(used,ratios,L)[exterior].min(),cpu=process_time()-start)
    # The decision is frozen here, before any all-at-once check.
    return Decision(details,u,d,S,P,mask.copy(),L,rows,queried,direct)
