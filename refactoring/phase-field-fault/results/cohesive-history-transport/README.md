# Growing cohesive parcel transport

Reference executable at 19fa230769ba0fa00937293ad2962f812ab53442, SHA256
762867a8d9d1ed668d067854a585b1a8adf92ddcc5f1c5f96306d0b653f12f40.
The probe samples the native parent before publication. An independent Python
mass projection, face flux decomposition and SSPRK3 integration use accepted
velocity and tensor exports. The endpoint and signed slip give a second
recovery of the incoming engineering shear.

At 3.75 ms, cell 10_0:, point 5, old phase 3.84353987452e-25 and
excess compliance 5.21999675735e-23, the incoming engineering shear was
8.92671434592e-14. Its quadrature-weighted stored energy was
0.000639562497827 J/m. The lower interior face supplied +8.92749937e-14,
the volume +1.67526815e-17, the boundary's inside trace -2.46029406e-17
and the prescribed exterior strain zero. The physical characteristic stayed
in the cell. Final 15 ms cohesive energies for the original, cleaned and
100-fold tail were 10940.5322, 0.00227208 and 109.40757 J/m.

The independent plateau input avoids seed optimization. At the interior point
18_0:, q14 at 2.5 ms, reducing the plateau from 1e-12 to 1e-16 changes
the weighted energy from 0.000216891 to 2.16889 J/m. Exactly zero gives zero.
A transverse cap supplies the initial plane on each strip for this last control.

From the repository root, with the single-thread ASPECT build environment loaded:

```sh
r=refactoring/phase-field-fault/results/cohesive-history-transport
w=build-cohesive-history
cmake -S "$r" -B "$w/plugin" -DAspect_DIR="$PWD/build-maxwell-curve/release" -DCMAKE_CXX_COMPILER=/opt/gcc/12.4.0/bin/g++ -DCMAKE_BUILD_TYPE=Release
cmake --build "$w/plugin" -j2
python3 -B "$r/receiver.py" "$w/prepared-constant/output"
python3 -B "$r/tail.py" "$w/baseline/aspect-release" build-crack-czm/growing/libgrowing_fault_checks.release.so "$w/plugin/libcohesive_parent_probe.release.so" /tmp/cohesive-plateau-baseline
for d in /tmp/cohesive-plateau-baseline/*/output; do python3 -B "$r/receiver.py" --plateau "$d"; done
python3 -B "$r/parcel_balance.py"
```

For constant modulus, pure material motion gives material derivatives of
damage, recoverable strain, excess compliance and stored energy equal to zero.
For engineering shear on a single plane the density is G a²/(2C) and the shear
traction is G a/C. Energy carried through the boundary is the space-time
integral of minus the outward normal velocity times this density for rigid
translation. During local mechanics the incoming tensors are held fixed and
phase changes through production. At finite C the compliance contribution to
the density derivative is -psi times the material log-compliance derivative.
At complete damage finite strain has zero storage and traction. An intact
parcel admits zero recoverable strain.

In the translating reference, G=1 MPa, u=6 m/s, dt=0.01 s. At x=1.5 m
the departure is 1.44 m. With C(x)=1e-6+(x-1.5)², a(x)=0.01 C(x),
the incoming C=0.003601, a=0.00003601, traction=10 kPa, density=0.18005 Pa,
and integrated storage gain equals net inflow of 6.0864 J/m. Inflow continues
the initial boundary parcel. A spatially fixed C with transported traction
also gives 10 kPa but a=1e-8, density=0.00005 Pa and zero total storage gain.
