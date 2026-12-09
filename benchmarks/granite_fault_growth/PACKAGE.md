# Example 2 on a locally refined granite specimen

Use a pf-rsf Release build with the growing midpoint continuity predictor repair, based on `2daa2df67`. Earlier builds can exhaust retries at 44.325 µs on the survey schedule. Each input starts from the branch's own initial conditions and has a separate output directory.

| Input | Target | Accepted output |
|---|---:|---|
| `granite_startup.prm` | 7.5 µs | Native stress and recoverable strain, strip rates and angles, work ledger and FE coefficients |
| `granite_growth.prm` | 25 ms | Visualization every 0.25 ms and periodic checkpoints |
| `granite_observed.prm` | 25 ms | Survey output plus per-step strip rates, signed slip, formation flags and nonzero phase patches from the included observer |

The granite has 70 MPa prescribed normal compression. The initial shear stress is 52,500,004.2031734 Pa. The initial composition function supplies xx, yy and xy in Pa followed by the seed phase. The native midpoint points sample the resulting DG polynomials on the initially refined mesh. The top and bottom walls move at +0.5 and −0.5 mm/s. Where the side-wall velocity brings rock into the model, the boundary composition function supplies that same initial shear stress and zero in-plane normal stresses. The imposed inlet stays at that value as interior rock deforms. The normal flow changes sign at midheight.

The AT1 seed ends at (1.125, 0.375) m. The protected cell edge and strip width are each 31.25 mm. Startup uses 738 active cells and 48 strips. The three DGQ2 stress fields store Cartesian history in Pa, with inferred out-of-plane stress `zz = -(xx + yy)`. Velocity, pressure, phase and strip resistance give 13,800 midpoint unknowns. Automatic selection uses the distributed Krylov solver on this mesh.

## Build and run

Build from this branch using the compiler and MPI environment of your deal.II installation. Set `ASPECT_SOURCE`, `CORE_BUILD`, `DEAL_II_DIR` and `ASPECT_PREFIX` to the source, dedicated build, SDK and installation paths.

```sh
cmake -S "$ASPECT_SOURCE" -B "$CORE_BUILD" -DCMAKE_BUILD_TYPE=Release \
  -DUSE_MPI=ON -DDEAL_II_DIR="$DEAL_II_DIR" -DCMAKE_INSTALL_PREFIX="$ASPECT_PREFIX"
cmake --build "$CORE_BUILD" --target install -j4
```

In a fresh directory extract the ZIP and enter `example2_granite`. Use two MPI ranks and one thread per rank for the qualification layout. Build the observer against the same ASPECT installation whose Release binary runs the input.

```sh
cd example2_granite
: "${ASPECT_PREFIX:?Set to the absolute Release installation prefix}"
ASPECT="$ASPECT_PREFIX/bin/aspect-release"
export OMP_NUM_THREADS=1 DEAL_II_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cmake -S plugins/compact_history -B plugins/build \
  -DAspect_DIR="$ASPECT_PREFIX/lib/cmake/Aspect" -DCMAKE_BUILD_TYPE=Release
cmake --build plugins/build -j2
for file in granite_startup.prm granite_growth.prm granite_observed.prm; do
  "$ASPECT" --validate "$file" || exit 1
done
mpiexec -n 2 "$ASPECT" granite_startup.prm
```

In a two-task Stampede3 allocation use `ibrun "$ASPECT" granite_startup.prm` for the last command. Read the startup clock from `output-granite-startup/balance-0001.csv` and its 48 signed midpoint rates from `sections-0001.csv` in that directory. On the 738-cell, 48-strip survey the first four steps are 7.5 µs. After startup the ceiling is 1.25 ms, with the fault slip, state and refinement limits active. Both friction methods reached 25 ms in 31 accepted steps, including 18 full 1.25 ms intervals. The maximum near-tip speed-increase error against the fine reference was 0.3061% with the startup absolute floor. This qualification covers the first 25 ms of steady loading.

For a survey use either `granite_growth.prm` or `granite_observed.prm` in the same launch command. The surveys retain three checkpoint generations, write a checkpoint every 250 steps and request additional checkpoints at 2 and 10 ms. Continue a same-version survey from its own output directory and solver installation. Copy its input to a new parameter file, append `set Resume computation = true` and set the desired end time. Start fresh when migrating a native-only growing checkpoint.

To select the CZM crack density with the same cohesive degradation and strip resistance,
set `Crack geometry = CZM` under `Phase field` in a fresh input.
`Cohesion` remains the effective shear strength at homogeneous intact onset.
The CZM compact profile has half-width πℓ/2. The initial seed profile is supplied by
the input and the direction-selection disk still has radius 2ℓ. The trajectory
measurements above use the supplied AT1 seed and AT1 crack law.

## Interpreting output

Compare the signed rate at strip 35, centered at x = 1.109375 m, with the largest signed-rate magnitude across all strips. Each rate samples the midpoint of the interval ending at the published clock. Slip, formation flags and phase describe the accepted endpoint. Compare the positions of the seed-connected 0.01 and 0.05 contours to their own initial positions. Check phase ahead of the original tip separately. The compact observer writes both strip records and the coefficients for this reconstruction. The built-in full history observer also writes native tensors, strip angles in radians and energies in J/m.
