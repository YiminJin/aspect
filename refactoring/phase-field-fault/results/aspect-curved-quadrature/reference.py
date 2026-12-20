"""Cartesian reference in SI. No plugin imports or forward quadrature data."""
from functools import lru_cache

import numpy as np
from numpy.polynomial.legendre import leggauss

ELL = .0625
JOINS = np.array([-4, -1.5, 1.5, 4])*ELL
G, KF, S, C = 80e9/3, 60000., 82e6, 85e6
AREA = .375
BOUND = 1-(S/C)**2
FORCE_WORK = AREA*1e6*.001
MECH_WORK = AREA*G*.001


def graph(xi, alpha):
    """Independent expanded quintic and its two derivatives."""
    t = np.clip((abs(xi)/ELL-1.5)/2.5, 0., 1.)
    a = 16*alpha
    height = (2.5*ELL)*a*np.sign(xi)*(t**3/3 - t**4/2 + t**5/5)
    slope = a*(t**2-2*t**3+t**4)
    second = a*np.sign(xi)/(2.5*ELL)*(2*t-6*t**2+4*t**3)
    return height, slope, second


def inverse(x, y, alpha):
    # Vector Newton in physical x. Check the final orthogonality residual.
    xi = x.copy()
    for _ in range(12):
        height, p, second = graph(xi, alpha)
        residual = (xi-x) + (height-y)*p
        if abs(residual).max() < 4e-16:
            break
        xi -= residual/(1+p*p+(height-y)*second)
    else:
        raise ArithmeticError("Cartesian foot iteration failed")
    return xi, p, 1+(height-y)*second/(1+p*p)


def axis(t, h):
    return ([(1-t)*(1-2*t), 4*t*(1-t), t*(2*t-1)],
            [(4*t-3)/h, (4-8*t)/h, (4*t-1)/h],
            [(1-t)**2, 2*t*(1-t), t**2])


def integrate_sections(alpha, order):
    """Separate smooth line integral, without clipping, FE samples or R."""
    q, w = leggauss(order)
    edges = np.r_[-.375, JOINS, .375]
    xi = ((edges[1:]+edges[:-1])[:, None]/2+np.diff(edges)[:, None]*q/2).ravel()
    height, p, dd = graph(xi, alpha)
    g = np.sqrt(1+p*p)
    ws = (np.diff(edges)[:, None]*w/2).ravel()*g
    y = .25*q
    x = xi[:, None]-p[:, None]*(y-height[:, None])
    a = .001*(.13+2*x+4*y+3*x*y)
    jac = 1-(dd/g**2)[:, None]*(y-height[:, None])
    inventory = .25*g*np.sum(w*a/jac, axis=1)
    return ws.sum(), np.dot(ws*1e6*(.25+np.sin(8*xi)), inventory)


def cartesian(nx, alpha, order):
    """Integrate actual test functions cell by cell, then sum shared tests.

    The joins project to vertical lines at all y. The impulse is constant
    on one physical cell. There are no other data breaks inside cells.
    """
    ny, h = 2*nx//3, .75/nx
    n, n2 = nx*ny, (2*nx+1)*(2*ny+1)
    q, w = leggauss(order)
    u, v = ((a.ravel()+1)/2 for a in np.meshgrid(q, q))
    weight = np.outer(w, w).ravel()/4
    edges = np.unique(np.r_[np.arange(nx+1)*h-.375, JOINS])
    starts, widths = edges[:-1], np.diff(edges)
    ix = np.floor((starts+widths/2+.375)/h).astype(int)
    cells = np.zeros((n, 16))
    force = np.zeros(2*n2)
    phase = np.zeros((n, 9))
    bulk = np.zeros(2*n2+(nx+1)*(ny+1))
    work = 0.
    for j in range(ny):
        k = nx*j+ix
        x = starts[:, None]+widths[:, None]*u
        y = -.25+h*(j+v)
        W = widths[:, None]*h*weight
        xi, p, jac = inverse(x, y, alpha)
        cos = (1-p**2)/(1+p**2)
        sin = 2*p/(1+p**2)
        impulse = (k == nx+nx//4)[:, None]
        A = .001*(.45+1.2*x-3.4*y+2*x*y+1.3*impulse)
        variation = .001*(.13+2*x+4*y+3*x*y)
        traction = 1e6*(.25+np.sin(8*xi))/jac**2
        xx, xy = 2*x+y, x+.6
        yx, yy = .7*x*y+.25-.2*y, -1.4*y+.35*x*x-.2*x
        pressure = 1+x-2*y
        div = xx+yy
        work -= G*np.sum(W*A*(cos*(xy+yx)+sin*(yy-xx)))

        def integral(field):
            return np.sum(W*field, axis=1)

        for column, field in enumerate([1, x, y, x*y]):
            np.add.at(cells[:, column], k, integral(field))
        for column, field in enumerate([traction*variation, impulse, A], 13):
            np.add.at(cells[:, column], k, integral(field))

        tx = (starts[:, None]-(ix*h-.375)[:, None]+widths[:, None]*u)/h
        lx, dx, bx = axis(tx, h)
        ly, dy, by = axis(v, h)
        for b in range(3):
            for a in range(3):
                row = 3*b+a
                test = bx[a]*by[b]
                np.add.at(cells[:, 4+row], k, integral(test))
                np.add.at(phase[:, row], k, -KF*integral(test*(S/C*cos)**2))
                node = (2*j+b)*(2*nx+1)+2*ix+a
                gx, gy = dx[a]*ly[b], lx[a]*dy[b]
                np.add.at(force, node, -G*integral(A*(cos*gy-sin*gx)))
                np.add.at(force, node+n2, -G*integral(A*(cos*gx+sin*gy)))
                np.add.at(bulk, node, integral((2*xx-2*div/3-pressure)*gx+(xy+yx)*gy))
                np.add.at(bulk, node+n2, integral((2*yy-2*div/3-pressure)*gy+(xy+yx)*gx))
        for b, fy in enumerate([1-v, v]):
            for a, fx in enumerate([1-tx, tx]):
                np.add.at(bulk, 2*n2+(j+b)*(nx+1)+ix+a, -integral(div*fx*fy))

    arc, line = integrate_sections(alpha, 2*order+4)
    return dict(cells=cells, force=force, margins=1+phase.ravel()/(KF*h*h/9),
                bulk=bulk, mechanical=work, arc=arc, line=line, area=cells[:, 13].sum())


def exact(nx):
    ny, h = 2*nx//3, .75/nx
    x, y = np.meshgrid((np.arange(nx)+.5)*h-.375, (np.arange(ny)+.5)*h-.25)
    return h*h*np.column_stack((np.ones(x.size), x.ravel(), y.ravel(), (x*y).ravel()))


def maximum(a):
    return float(np.max(np.abs(a)))


def cell_scales(nx):
    h2 = (.75/nx)**2
    return h2*np.r_[np.ones(4), np.ones(9)/9, 1e3, 1, .001]


@lru_cache(None)
def reference(nx, alpha):
    low, high = (cartesian(nx, alpha, n) for n in (12, 20))
    h = .75/nx
    diff = {k: maximum(high[k]-low[k]) for k in high}
    diff["cells"] = maximum((high["cells"]-low["cells"])/cell_scales(nx))
    diff["force"] /= G*h*.001
    diff["bulk"] /= h
    diff["arc"] /= .75
    diff["mechanical"] /= MECH_WORK
    diff["area"] /= FORCE_WORK
    diff["line"] /= FORCE_WORK
    diff["line_area"] = abs(high["line"]-high["area"])/FORCE_WORK
    diff["moments"] = maximum(high["cells"][:, :4]-exact(nx))/h**2
    diff["basis"] = maximum(high["cells"][:, 4:13]*9/h**2-1)
    diff["bound"] = max(0., BOUND-high["margins"].min())
    return high, diff
