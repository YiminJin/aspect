"""Read the existing VTU output and report known mismatches without modifying ASPECT."""
from pathlib import Path
import sys

import numpy as np
from vtkmodules.vtkIOXML import vtkXMLUnstructuredGridReader
from vtkmodules.util.numpy_support import vtk_to_numpy
import matplotlib.pyplot as plt

root = Path(sys.argv[1])


def read(case, step=0, surface=False):
    reader = vtkXMLUnstructuredGridReader()
    name = 'solution_surface' if surface else 'solution'
    reader.SetFileName(str(root/case/'solution'/f'{name}-{step:05d}.0000.vtu'))
    reader.Update()
    mesh = reader.GetOutput()
    data = mesh.GetPointData()
    fields = {key: vtk_to_numpy(data.GetArray(key)).astype(float) for key in data.keys()}
    fields['x'], fields['y'], _ = vtk_to_numpy(mesh.GetPoints().GetData()).astype(float).T
    return fields


prestress = read('stress')
for key, expected in [('velocity',0), ('p',2), ('stress_xy',8), ('fault_tau_xy',8)]:
    np.testing.assert_allclose(prestress[key],expected,rtol=0,atol=1.e-6)
for key in ['stress','shear_stress']:
    print(key, 'xy (Pa), observed / compression-positive physical', prestress[key][0,1], -8.)
print('invariant (Pa), observed / physical', prestress['stress_second_invariant'][0], 8.)

reference = np.array([-.25,np.sqrt(3.)/4,0])*1.e-9
for case in ['lift','dg']:
    before, after, surface = read(case), read(case,1), read(case,1,True)
    plateau = (after['x']>=140) & (after['x']<175)
    np.testing.assert_allclose(before['T'],300+before['x'],atol=3.e-5,rtol=0)
    np.testing.assert_allclose(after['velocity'][plateau]-reference,0.,atol=1.e-16,rtol=0)
    assert np.max(after['strain_rate']) > 0.
    match = (surface['x']>=140) & (surface['y']==125)
    assert np.any(match)
    print(case,'matched boundary residual (m/s), observed / physical',
          np.linalg.norm(surface['boundary_velocity_residual'][match],axis=1).max(),0.)
    interior = plateau & (after['y']>30) & (after['y']<100)
    change = after['T']-before['T']
    print(case,'plateau temperature change (K), observed / physical',
          np.max(np.abs(change[interior])), -1.e7*reference[0])

# A simple shear has constant velocity along a trajectory. Check the physical
# plateau above, then use the exported physical velocity for the whole slice.
line = (after['y']==62.5) & (after['x']>-60) & (after['x']<185)
x, index = np.unique(after['x'][line],return_index=True)
fig, ax = plt.subplots(figsize=(6.5,2.9), layout='constrained')
ax.plot(x, -1.e10*before['velocity'][line,0][index], label='Physical shear', color='#015679', lw=2.2)
ax.plot(x, 1000*change[line][index], '--', label='ASPECT temperature field (DG)', color='#b34416', lw=2.)
ax.set(xlabel='Horizontal position (m)', ylabel='Temperature change (mK)', ylim=(-3.2,4.7))
ax.spines[['right','top']].set_visible(False)
ax.legend(loc='upper left', frameon=False, ncols=2, fontsize=9)
fig.savefig(root/'temperature.png', dpi=170)

# At t=0 the interior traces agree everywhere. Integrate the single nonzero
# boundary jump along the 125 m right wall, per unit out-of-plane thickness.
initial, final = read('inflow'), read('inflow',1)
np.testing.assert_allclose(initial['T'], 300., rtol=0, atol=1.e-6)
wall = initial['x'] == 187.5
assert np.any(wall)
np.testing.assert_allclose(initial['velocity'][wall,0], reference[0], rtol=0, atol=1.e-16)
print('DG maximum temperature change (K)', np.max(abs(final['T']-initial['T'])),
      'initial physical boundary source (K m^2/s)', -125.*reference[0]*(310.-300.))
