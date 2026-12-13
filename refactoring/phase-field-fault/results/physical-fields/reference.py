"""Independent quadrature and MPI readers for the small balanced-loading patch."""
from pathlib import Path
import numpy as np
from vtkmodules.vtkIOXML import vtkXMLUnstructuredGridReader
from vtkmodules.util.numpy_support import vtk_to_numpy

dx, dy = 250/128, 125/4
dt = 1.e7
drift = np.array([3.5e-10, -1.e-10])
plate = np.array([-.25, np.sqrt(3)/4])*1.e-9
capacity = 3300*1250


def read(out, step=1, surface=False):
    """Keep cell-local data, including both DG traces. Do not merge equal coordinates."""
    name = 'solution_surface' if surface else 'solution'
    folder = Path(out)/'solution'
    parts = sorted(folder.glob(f'{name}-{step:05d}.*.vtu'))
    assert len(parts) == (folder/f'{name}-{step:05d}.pvtu').read_text().count('<Piece ')
    fields = []
    for file in parts:
        reader = vtkXMLUnstructuredGridReader()
        reader.SetFileName(str(file))
        reader.Update()
        mesh = reader.GetOutput()
        data = mesh.GetPointData()
        piece = {key: vtk_to_numpy(data.GetArray(key)).astype(float) for key in data.keys()}
        piece['x'], piece['y'], _ = vtk_to_numpy(mesh.GetPoints().GetData()).astype(float).T
        fields.append(piece)
    return {key: np.concatenate([p[key] for p in fields]) for key in fields[0]}


def compliance(d):
    return d*(1+d)/(1-d)**2


def quadrature(n):
    x,w = np.polynomial.legendre.leggauss(n)
    return (1+x)/2,w/2


# The prescribed wall law tabulates the AT1 profile at these radii.
# Integrate the specified piecewise linear phase using a separate Gauss rule.
theta = np.linspace(0,np.pi/2,5000)
phase = .6*np.cos(theta)**2
h = compliance(.6)
slope = np.empty_like(theta)
v = phase[1:-1]
slope[1:-1] = 40*np.sqrt(v*(.6-v)*h/(h*v-.6*compliance(v)))
slope[0] = 40*np.sqrt(.6*h/(.6*2.8/.4**3-h))
slope[-1] = 40*np.sqrt(.6*h/(h-.6))
radius = np.r_[0,np.cumsum(.5*np.diff(theta)*(slope[:-1]+slope[1:]))]
z,w = quadrature(5)
integral = np.r_[0,np.cumsum(np.diff(radius)*(compliance(phase[:-1,None]+np.diff(phase)[:,None]*z)@w))]


def reference(x,y):
    distance = np.sqrt(.75)*np.asarray(x) + .5*(np.asarray(y)-125.)
    r = np.minimum(abs(distance),radius[-1])
    i = np.maximum(0, np.searchsorted(radius,r)-1)
    d = np.interp(r,radius,phase)
    partial = compliance(phase[i,None]+(d-phase[i])[...,None]*z)@w
    fraction = np.sign(distance)*(integral[i]+(r-radius[i])*partial)/integral[-1]
    return fraction[...,None]*plate


def strain_xx(x,y):
    d = np.interp(abs(np.sqrt(.75)*x+.5*(y-125.)),radius,phase)
    return np.sqrt(.75)*plate[0]*compliance(d)/integral[-1]
