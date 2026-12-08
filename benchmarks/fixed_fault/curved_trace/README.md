# Prescribed quarter circle

Build this verification plugin against the matching ASPECT build. Run separate,
fresh output directories for the ordinary, partitioned, and higher-order runs.
The supplied input uses a Cartesian 2 m square. The postprocessor runs once,
after the initial Stokes solve. It partitions the same bulk points by locally
owned cells and reduces the material rows over the simulator communicator.

```sh
pilot=benchmarks/fixed_fault/curved_trace
sdk=/path/to/aspect-build
out=/path/to/fresh-output
cmake -S "$pilot" -B "$out/plugin" -DAspect_DIR="$sdk"
cmake --build "$out/plugin" -j1
lib="$out/plugin/libcurved_trace.release.so"
exe="$sdk/aspect-release"
python3 "$pilot/run.py" "$exe" "$lib" "$out/serial"
python3 "$pilot/run.py" "$exe" "$lib" "$out/parallel" --ranks 2
python3 "$pilot/run.py" "$exe" "$lib" "$out/refined" --quadrature 16 --repeats 1
python3 "$pilot/run.py" "$exe" "$lib" "$out/finite" --finite-profile
python3 "$pilot/check.py" "$out/serial" "$out/parallel" "$out/refined" "$out/report"
```

Use `--mpiexec /path/to/launcher` for a site-specific local MPI launcher. The
runner sets one deal.II and BLAS thread per process. Pin the serial invocation to
an available physical core when comparing costs. The analytic comparison uses
NumPy and Matplotlib.

## Geometry and loads

With metre coordinates, the circle has centre (0.6, 1.5), radius 1 and angles
from 0 to π/2. At material ID j of N intervals, u=j/N and
θ=(π/2)(u+0.18 sin(2πu)/(2π)). The Bézier handles point along the prescribed
endpoint tangents and have length (4/3) tan(Δθ/4) m. Each span contributes its
endpoints and the stationary points of the squared distance. The pilot bounds
the fifth-degree distance derivative in Bernstein form, subdivides when it can
contain multiple interior roots and refines a bracket with safeguarded Newton.
The true cubic derivative gives the oriented frame. Eight-point Gauss
integration of its speed gives the local arclength and label fraction.
Equal-distance admitted endpoints belong to the earlier span. Both
representations use terminal normal caps.

The prescribed label values are V=0.4+0.13θ m/s. Tangents point along increasing
ID and the normal points left. The positive slip direction gives shear t·τn
with deviatoric stress τ=(3,2;2,−3) Pa and compression 10 Pa−n·τn. The virtual
stress z=(1+0.2x+0.3y)τ varies over the band. The prescribed half-width H is
0.04 m. Its weight is χ=(15/16H)(1−(r/H)²)² for |r|<H, in inverse metres.
The input to the actual profile is the inverse of its m=1 compliance law,
with the known normal integral 16H/15. Physical dA=(1−r/R) ds dr. Integration
splits at polyline support and ownership transitions for each radial abscissa.
The default order uses 8 Gauss points per angular panel and 16 per normal
half-interval. The order-16 run estimates the remaining area integration error.
Every refinement uses the same 772 off-centre probes. Additional quadrature points resolve support and ownership boundaries at each spacing.

## Production consumers and prototype coverage

| Owner | Use of geometry |
|---|---|
| `MaterialFaultTrace` | `rebuild_segments` retains chord length, tangent, normal and dyad. The interior/end contact test, ridge fit, candidate search, nearest projection and cut quadrature use this frame or its coordinate bounds. |
| `FaultPhaseProfile` | `initialize` integrates normal rays from chord stations, optionally extends contact rays, and projects the normal integrals with the consistent Q1 mass on chord arclength. Native `sample(x,phase)` consults the finite projection and optionally extends terminal contacts before passing the chosen foot to the shared sampler. `slip_dyad`, `slip_plane` and `slip_gradient` build the signed frame from the selected segment. |
| `FaultStokesCoupling` | `prepare_parent` consumes the slip gradient in stress rotation. `sample_bulk` and `linearize_section_balance` consume a segment frame for shear, normal stress, projected locations, gradient-load support and velocity/rate derivatives. `project_interior_response` resolves its stage slip term on the segment plane. `slip_stress` passes its plane and physical stress coefficient to the shared forward operation. |
| `pilot.cc` | A prescribed polyline or cubic supplies a foot to the **same** profile sampler. `Sample::rate` interpolates the Q1 speed. `FaultStokesCoupling::projected_slip_stress` returns the forward bulk stress on the supplied plane. Independently, the mature `BulkPoint::add_balance` calls `Sample::add_load` to distribute the nonconstant virtual shear to both material IDs. |

The forward comparison contracts −2KχVP with z and divides by −2K. Each
reverse row accumulates ∫Nᵢχ(t·zn)dA. Their paired work includes row 0, whose
rate is prescribed. The circle reference evaluates the analytic frame and
fraction and integrates each row independently. A separate reconstruction of
the rows from the emitted native samples checks integration and ownership.
`rows.csv` reports loads in N/m and the work is in W/m, per out-of-plane length.
The manufactured normal weights pass through the checkpoint reader. The pilot
supplies the finite foot explicitly, bypassing that reader's restored
completed-contact setting. The `--finite-profile` case uses the ordinary
initializer on a positive DG0 phase band and reads `sample(x,phase)` directly.

The prototype supplies its frame only in the paired experiment. Production
curved normal-ray normalization, FE cut quadrature for the cubic, stress
rotation, coupled derivatives, and inferred tip directions would each need
qualification before use in mechanical growth. `controls.csv` checks rigid
translations/rotations, both shear signs, finite caps, shared ownership, and
old label, station, slip, age, interior geometry and frame after discarding
and accepting a trial extension.

## First missing polyline contribution

Before the cubic was implemented, the eight-span finite polyline was replayed
through the existing slip gradient and mature balance row with 2,000 midpoint
angles and 16 radial Gauss points. The initial scan used the raw finite
projection's active bit before sampling to exclude restored exterior contact
completion. The native forward/reverse work was −2.63682775113533 /
−2.63682775113532 W/m despite lost normalized weight 0.01247779165 m.
The first sample, (0.600408240545,0.460424042758) m, projected to span 0,
ξ=0, inactive. Analytic χ=0.01042055937 m⁻¹. The arc contributes
0.02614650159 and 0.00004507796257 Pa/m to load densities on rows 0 and 1.
Both polyline densities vanish. At θ=π/4 and r=−0.02 m, span 3 owns the tied
vertex with ξ=1 and zero weight. Analytic χ=13.18359375 m⁻¹, giving a row-4
density of −59.24213075 Pa/m. Changing only the tie owner would still lose
this load. `ownership.csv` replays both samples through each geometry.

The ordinary finite-profile test uses a narrower DG0 phase strip than the
analytic band so its full phase support fits within the prescribed ray
cutoff. It tests the same terminal and interior loss at r=−0.006 m with
positive phase 0.25. Two additional points with positive loads check both
paths through the sampler on the initialized FE data. The external-contact
completion used by a boundary-spanning trace has a different physical domain.

The two deliberate substitutions in `negative.csv` retain the chord normal or
use the raw cubic parameter for interpolation. The Python check compares both
to the analytic arc at the first off-centre test site. In `cost.csv`, each
timed batch visits all 772 fixed sites three times after warmup. Projection
alone and full in-memory transfer each produce a consumed checksum. The full
timing includes the manufactured phase evaluation, local frame, signed shear
and compression, forward stress, rate interpolation, and reverse nodal load.
Output, vector initialization, MPI reduction and sample construction are outside
both timed intervals.
