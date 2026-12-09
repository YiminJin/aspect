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

## Candidate results and disposition

**The spatial fields and material lower bound pass. Moving material sections fail.**
The mechanical strip rows still use their original spatial cut and the reconstructed
graph still uses the seed position. The candidate is a local draft. Interpretation
of turning-fault growth and release of the moving cohesive model remain pending.
All tables below use one thread per rank.

### State and stage

The Simulator calls the material at the first owned stress composition in each
attempt. The immutable accepted FE and native histories supply the velocity,
phase, Cartesian stress, recoverable strain and accumulated positive/negative
shear. The material transports phase in the ordinary bounded Bernstein DG solver.
It carries stress and the DG part of the dimensionless tensor U=A/F through the
existing signed transport operator, with F=C/(1+C). For a material phase,
D_t F=0 in pure transport, hence D_t U=0 wherever F>0. The native part of U
omitted by the DG projection and the shear inventories are evaluated on the
upstream cut quadrature with a backward midpoint characteristic and remote MPI
point lookup. On the manufactured inflow, the phase and Cartesian strain match
the entering parcel, and it has zero prior slip and zero unresolved mode.
The material reconstructs A=F U on the incoming phase and projects the
increment onto the receiving formed shear plane. At F=0 the admissible strain
is zero. At full damage F=1 preserves finite strain. The energy and traction
are zero there. Across a changing plane, this projection still depends on the
material identity defect below.

Independent transport of phase and U generated a spurious strip speed of
1.57e-5 m/s in the constant-traction test. The candidate limits newly created
extrema of the transported engineering ratio a/C using accepted material
and incident inflow extrema. This acts on mechanical strain before the solve.
For spatially varying traction it bounds a global interval and is only an
approximation to the local upstream value. With a 1000 Pa/m initial traction
gradient the 16-cell profile's peak traction error is 4.16 Pa. Storage
increases 5.80056 J/m against an independently integrated 5.79898 J/m.
A nonuniform initial stress in this separate control drives subsequent mechanics.

For half-duration h, the coupled unknown is midpoint damage d and the bound
is phi_in <= d <= (1+phi_in)/2 on each Bernstein coefficient. Endpoint
damage is phi_in + 2(d-phi_in). A frozen fault sets both bounds to phi_in.
Stress, strain and slip are advanced from the transported parent and the
confirmed endpoint is published once on acceptance. Native tensors retain
their checkpoint units and representation. Storage change in transport
compares each state at its own phase. For fixed G, the mechanical material
derivative of cohesive energy is (2GA/C):D_t A - psi_c D_t ln C. Sampled
cohesive storage below is calculated independently of the solver ledger.
The ledger's total transport energy also includes bulk and fracture transfers.

### Rigid translation

Domain 2 by 1 m, displacement 0.06 m, consistent left inflow. The analytical
reference uses upstream damage and recoverable strain separately at every point.
The storage reference integrates initial and final native densities with the
cut-cell areas, then compares their difference to the independent space-time
boundary flux. In each run the incoming and accepted native damage agree exactly.

| x cells, linear backend | max damage error | max strain error | max traction error (Pa) | storage gain (J/m) | max strip speed (m/s) |
|---|---:|---:|---:|---:|---:|
| 8, direct | 2.64747e-4 | 3.95336e-4 | 5.46e-12 | 6.08642023 | 1.46e-14 |
| 16, distributed Krylov | 8.04710e-5 | 1.19482e-4 | 3.64e-12 | 6.08637980 | 1.05e-15 |
| Exact | 0 | 0 | 0 | 6.08640000 | 0 |

At x=1.5 m the exact incoming damage is 2.65124423e-5. The 16-cell inside
traces from the left and right are 2.65105479e-5 and 2.60199816e-5.
Engineering strain is 3.60074267e-5 and 3.53410727e-5, against 3.601e-5.
Both traces give 10 kPa. The energy-density traces are 0.180037 and
0.176705 Pa, against 0.18005 Pa. The face traces interpolate the surrounding
native values independently on each side of the DG jump.

On the finer grid the largest Eulerian damage decrease is 4.07630e-4.
The prior accumulated shear marker arrives with maximum error 2.22e-16.
The largest increase in accumulated shear after transport is 1.11e-16,
phase work is zero, and frictional work is 6.83e-30 J/m.
With growth enabled in the separate translating compact-band control,
the minimum Eulerian coefficient change is -0.0524184. Relative to the
identical frozen control, coefficient production ranges from 0 to
0.0141853. The mechanical and projected phase residuals are 1.09e-16
and 2.75e-14. This initial compact profile can relax when growth is allowed.

At uniform phase 0.2 the arriving engineering strain is 0.509295818 and
storage is 5092.95818 J/m. Exact full damage preserves a=0.037 with exactly
zero storage. All 1152 exactly intact samples in the transverse-band test have
zero strain. The DG projection does diffuse the edge of compact support. For
initial plateaus 0 and 1e-16 the arriving damage at the specific interior
receiver is about 3.485e-11 in both cases, while its physical characteristic
stays on the plateau. Its weighted energies are 7.21e-18 and 2.12e-13 J/m.
The deterministic sequence checks the incoming shear against the local
endpoint equation as well as the storage for the smallest tails.

![Native damage, recoverable strain, elastic traction and mechanical section identity versus receiver position](translation.png)

Figure. Black curves are the upstream parcel after 0.06 m of translation.
Points are the eight-cell production quadrature. Both mechanical traction
rules can give the same horizontal 10 kPa line. The last panel shows the
spatial offset of every internal strip boundary. The analytic flux distinguishes
the physical state even where the pointwise traction agrees.

### First failing material identity

In cell `1_0:`, q0, at (0.258441310725, 0.0168826214492) m, rock from
x=0.198441310725 m belongs to material strip 0. The mechanical quadrature
assigns it to strip 1. A whole old spatial strip contains two incident material
identities. Its first face's exact swept area is 0.0600000 m². Simply changing
the indices of existing Gauss points would assign 0.0665108 m² (10.85% high).
Consequently even renaming the quadrature records would integrate the wrong
rate and mobility for those two nonlocal friction rows.

In an independent normal translation, the damage centroid moves from 1 m
to 1.05968161 m (expected 1.06 m). Every one of the eight reconstructed
pressure stations stays at x=1 m. The graph constructor uses the initial
seed tip. Material sections define their intervals by the initial tangent
projection. This demonstrates two distinct failures even with zero production.

Proposed correction: carry graph positions and material-section identities
from the accepted parent, intersect advected sections with Eulerian cells,
and use the same cuts in slip integration, its adjoint, the resistance
derivative and native history publication. Include this geometry in rollback,
restart and remeshing. For a moving strip crossing an open boundary the
normalization of the friction row needs a physical closure. For instance a
0.25 m material strip retaining 0.19 m at a uniform in-domain rate of 1 mm/s
has rate 1 mm/s with in-domain normalization or 0.76 mm/s using the original
length and zero exterior production. Full-length normalization would require
the exterior contribution for a nonzero exterior rate. The rigid control has
zero production and cannot select this closure. The draft leaves that choice
open. A separately prescribed spatial interface would need its own geometry
contract.

### Loaded patch, continuation and cost

At 3.75 ms in the prepared CZM receiver, candidate incoming phi is
2.76565432e-12. The former bare-strain transfer on this state's data would
give a DG xy increment +2.23087450e-14. The candidate's reconstructed
incoming xy is -2.24221100e-18. Contracting with the measured plane gives
a=-8.96884399358e-18, and solving the local midpoint equation backwards
from the endpoint and *incoming* signed slip gives the same value (error
below 1e-32). Weighted incoming storage is 8.97235e-25 J/m. On the first
accepted step at 1.25 ms total cohesive storage is 5.16e-34 J/m on direct/1,
mechanical residual 9.92e-20 and projected phase residual zero.

At 15 ms all three immediate-load tails give 0.00227189705501 J/m.
The hold/ramp gives 0.0000172924047205 J/m. The independent native integral
agrees with each ledger. Across the 12 immediate-load endpoints, direct/1
and Krylov/2 differ by at most 1.20e-9 Pa in physical stress, 8.33e-17 in
damage, 1.17e-14 m/s in strip speed and 3.19e-17 m in strip slip. Raw data
were compared by cell and q or section identity. The existing unloaded seed
relaxation and common-parent controls retain their original budgets of 0.01
maximum phase difference and 0.005 RMS.

| history/backend, ranks | ASPECT wall time old / draft (s) | backend solves old / draft | factorizations or Krylov iterations old / draft |
|---|---:|---:|---:|
| immediate direct, 1 | 2.46 / 2.52 | 25 / 25 | 25 / 25 factorizations |
| immediate Krylov, 2 | 1.21 / 1.27 | 16 / 16 | 1459 / 1459 iterations |
| hold/ramp direct, 1 | 2.13 / 2.17 | 21 / 21 | 21 / 21 factorizations |
| hold/ramp Krylov, 2 | 1.13 / 1.18 | 15 / 15 | 1376 / 1376 iterations |

These are single short runs at fixed 1.25 ms for 15 ms. There were zero
rejected steps in the four runs on either build. Counts include continuity
solves. The native characteristic search has MPI and mesh costs that this
small problem cannot qualify at application scale.

* Unit suite passed 3525 assertions in 86 cases.
* Two-slab receiving tests on one and two ranks agree with the independent
  step-three rate 0.00133416711 m/s and work 34.832772 J/m. Maximum absolute
  endpoint strain error is below 8e-19. The frozen prescribed-rate CZM
  control on both layouts retains 0.000137876442 J/m at 75 ms.
* The loaded positive and AMR controls each use three clean transports,
  five for the forced-retry sequence (two discarded), and two from restart.
  All same-layout continuation comparisons pass at their original tolerances.
* The genuine v3 parent is readable on either rank layout and gives matching
  10 ms fields. On a two-to-one rank restart 37 cells change owner. The v4
  native histories and ledger are bitwise equal on restore. The resumed
  endpoints pass the physical cross-layout comparison. Applying the tighter
  same-layout threshold across partitions first fails pressure in cell
  `0_1:0`, component 2, local index 3, by 2.46e-12 Pa against 1.18e-12 Pa.
* For the fine rigid control the direct auxiliary continuity solve on a
  roundoff-sized load can miss its relative budget. The fine results use
  distributed Krylov. The coarser direct control exercises the same transfer.
  Existing linear and pressure tolerances were retained.

### Reproduction

The source is based on 19fa23076. Baseline reproducer commit 728ae2676.
The checked draft executable has SHA256
f1d7aa63094874fb2b73c1da587ca12cadb48822143b0ae15b7b77842f651b7d.
The baseline and candidate plugins must each be built against matching
headers. Use the existing prepared seeds, v3 archive and frozen-CZM control
from Job 1 and the crack-surface study. The replay creates a fresh directory.
It runs the controls before returning a failure status for the two geometry
assertions. The source uses no environment selector for the manufactured data.

```sh
source build-pressure-velocity/env-bulk.sh
r=refactoring/phase-field-fault/results/cohesive-history-transport
b="$PWD/build-maxwell-curve/release"
w=/tmp/cohesive-candidate
cmake --build "$b" -j3
for pair in "$r:translation-plugin" benchmarks/growing_fault:checks benchmarks/growing_fault/transport:slab-plugin benchmarks/fixed_fault/bulk_stokes_patch:bulk-plugin; do
  dir=${pair%:*}; name=${pair##*:}
  cmake -S "$dir" -B "$w/$name" -DAspect_DIR="$b" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=/opt/gcc/12.4.0/bin/g++
  cmake --build "$w/$name" -j2
done
bash "$r/replay.sh" "$b/aspect-release" "$w/checks/libgrowing_fault_checks.release.so" "$w/slab-plugin/libparcel_probe.release.so" "$w/bulk-plugin/libbulk_stokes_patch.release.so" "$w/translation-plugin" "$w/combined" "$mpi"
python3 -B "$r/labels.py" "$w/combined/rigid-8/output" "$w/combined/translation.png"
```
