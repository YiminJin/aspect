"""Stage 8 SI conventions and table writers."""
import csv
import numpy as np

G = eta = 1.e6
kappa = 2.e5
widths = (.25, .125, .0625, .03125, .015625)
modes = (.5, .25, .125, .1, .0625, .03125, .015625, .005, .001)


def density(x):
    return 15/16*np.maximum(1-x*x, 0.)**2


def phase(H, ell):
    y = H*ell/24
    return 2*y/(1+2*y+np.sqrt(1+8*y))


def compliance(d, ell):
    return 24/ell*d*(1+d)/(1-d)**2


def save(folder, name, rows):
    with (folder/(name+".csv")).open("w") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def check(actual, target, atol=1.e-10, rtol=1.e-9):
    np.testing.assert_allclose(actual, target, atol=atol, rtol=rtol)
