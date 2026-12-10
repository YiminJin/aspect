# Translating signed RSF at 128 × 64

**The refinement passes the arriving and rigid-midpoint stress gates. It still fails the signed slip-force gate, and the distributed Krylov solver fails its first correction on both layouts.** The coarse cases accepted 10 ms. The fine cases retained their initial accepted state at 0 ms.

## Physical comparison

Both layouts give the following rounded results. Stresses are resolved shear in Pa, reported as domain peak absolute error / area-weighted RMS error on the spline supports. The limits are 600 / 200 Pa. The four free signed Q1 rates, 96 RSF aging stations, 3,000 Pa compression, 6 m/s translation, frozen damage production, limiter and six Gauss points per cell direction were held fixed.

| Mesh | Arriving | Rigid midpoint | Recovered | Published |
|---|---:|---:|---:|---:|
| 64 × 32 | 184.125 / 35.625 | **680.831** / 63.392 | **752.692** / 71.592 | 504.174 / 70.059 |
| 128 × 64 | 58.506 / 8.590 | 81.294 / 9.713 | Unavailable | Unavailable |

The worst coarse value was recovered stress at (0.876055164, 0.376055164) m, 1472.669315 Pa versus 719.977695 Pa. At the rigid stage, the worst coarse point was at those same coordinates. The worst available fine value moved to (0.884676712, 0.391152582) m, cell 1986, point 18, with rigid stress 2581.294146 Pa versus 2500 Pa. The figure shows the one-rank native rigid stress error at 5 ms. Circles identify each mesh's worst point.

![Native rigid stress errors at 5 ms in the two moving supports](rigid-midpoint.png)

| Mesh | Cell / x-momentum row | Signed slip, measured / reference (Pa m) | Maxwell, measured / reference (Pa m) | Assembled / target (Pa m) | Allowance per term (Pa m) |
|---|---|---:|---:|---:|---:|
| 64 × 32 | 457 / 3856 | **−17.653733** / −17.036185 | **+17.664852** / +17.036185 | +0.011119 / 0 | 0.340724 |
| 128 × 64 | 1830 / 15032 | **−12.868004** / −12.599679 | +12.816914 / +12.599679 | −0.051090 / 0 | 0.251994 |

At 5 ms, material node 1 is at (0.784421356, 0.338421356) m. Its cell origins are (0.78125, 0.3125) and (0.78125, 0.328125) m. For the local Q2 x-velocity bubble, the checker integrates the prescribed spline slip rate times its physical x-gradient on panels cut at every spline break. With half-step h, modulus G and parent weight B, the slip load is G B h times this integral. The Maxwell term has the opposite analytic value. Cell dimensions come from the requested subdivisions of the 2 × 1 m domain. Checks covered cell origins, observer extents, every physical Gauss coordinate, weights, and all 36 identities per cell. The meshes integrate 2 m² with 73,728 and 294,912 receivers. Applying the coarse dimensions to fine data fails both the native inventory and knot-cell checks. The coarse preflight passed.

Replacing arriving damage, Maxwell stress and recoverable cohesive strain **together** at the fine receivers reduces the rigid peak from 81.294146 to **0.034265 Pa**. The signed slip becomes −12.599682386 Pa m, Maxwell +12.599678658 Pa m and their sum −0.000003728 Pa m. Both ranks give these values. This isolates the fine rigid-row discrepancy to the incoming histories in this substitution. It gives no accepted stress or work for the failed coupled step.

## Solve and MPI outcomes

| Mesh | Ranks | FGMRES iterations | True relative residual | Completed corrections / retries | Wall (s) | Peak sampled summed RSS (GiB) |
|---|---:|---:|---:|---:|---:|---:|
| 64 × 32 | 1 | 1400 | 6.50e−14 | 1 / 0 | 17.30 | 0.80 |
| 64 × 32 | 2 | 1400 | 6.40e−16 | 1 / 0 | 13.09 | 1.04 |
| 128 × 64 | 1 | 2100 | 3.26e−5 | 0 / 0 | 68.25 | 2.51 |
| 128 × 64 | 2 | 2100 | 5.88e−5 | 0 / 0 | 42.40 | 2.78 |

Every run attempted a single 0.010 s interval with distributed Krylov and one thread per rank. The coarse cases verified curve shifts of 0.030 m at midpoint and 0.060 m at publication, with 10 DG substeps per leg. Both fine cases completed the incoming half-leg in 20 DG substeps and verified the 0.030 m midpoint shift against the native projected labels. The first prescribed-row solve started at mechanical residual 3.03498e−6 and projected phase residual zero. Each of three FGMRES passes exhausted its 700 iterations. The recomputed residual exceeded 8e−13. The configured abort policy fired before line search, outgoing transport or publication. The intended 0.060 m fine endpoint shift therefore has no measurement. Identical diagnostic reruns counted the iterations at the solver-control return and reproduced both true residuals. Wall times span log creation through last process output on the original runs. RSS sums the live ASPECT ranks at one-second intervals.

On both coarse layouts the four speed signs and magnitudes, four projected resistances, all kinematic and resistance rows, 96 station ages and tractions, both tangents, and the discrete and continuum work checks passed. Accepted work was 0.360443366723 J/m against 0.361798777913 J/m. Every coarse physical metric and classification reproduced its archived value. On both fine layouts the rigid bulk and curve tangents passed. The failed correction prevented checks of accepted speeds, resistances, rows, station updates and work. The returned stress column of the rigid *trial* was used only to form its midpoint stress.

The coarse MPI comparison reproduced **5 published zz** and **29 published xy** violations. The largest discrepancies were 1.13519e−8 Pa at cell 1, q12 and 2.60474e−8 Pa at cell 1, q23. The fine initial and rigid-trial exports had **zero MPI violations**. The largest trial returned-shear difference was 7.28e−12 Pa at cell 1836, q17. Published MPI agreement on the fine mesh is undetermined. The stress tolerance remained 1e−8 Pa absolute plus 3e−11 relative. The component table gives the original tolerances for every column.

## Reproduction

Baseline `47b6a8eee42de0990aea57ecdfeb1186368c79cd`, GCC 12.4, deal.II 9.6.2, Open MPI 5.0.6, Release. From the worktree root, use a fresh output path. The replay retains nonzero statuses, runs the standard full checker for all four cases, and diagnoses the partial fine trials from the preserved exports. Full-check exit 1 on coarse means failed gates. On fine it means that accepted output is missing. Both original fine solver invocations exited 1. The tables preserve these outcomes separately.

```sh
export PATH=/opt/openmpi/5.0.6/bin:$PATH
export LD_LIBRARY_PATH=/opt/openmpi/5.0.6/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export OMPI_MCA_accelerator=null ASPECT_SOURCE_DIR=$PWD
b=$PWD/build-maxwell-curve/release
p=benchmarks/growing_fault/nodal_friction
r=refactoring/phase-field-fault/results/translating-signed-rsf-128
cmake -S . -B "$b" -DCMAKE_BUILD_TYPE=Release
cmake --build "$b" --target aspect -j3
cmake -S "$p" -B /tmp/rsf128-build/plugin -DAspect_DIR="$b" -DCMAKE_CXX_COMPILER=/opt/gcc/12.4.0/bin/g++
cmake --build /tmp/rsf128-build/plugin -j1
export EXE="$b/aspect-release" PLUGIN=/tmp/rsf128-build/plugin/libnodal_pilot.release.so
export OUT="$PWD/build-maxwell-curve/translating-signed-rsf-128-repeat"
bash "$r/replay.sh"
```

To reproduce the counts on this x86-64 Release build, run the same fine deck under the supplied GDB observer in fresh directories. It reads the iteration count returned to the correction solver. In the two-rank log each rank reports the same three 700-iteration passes.

```sh
export OMP_NUM_THREADS=1 DEAL_II_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for n in 1 2; do
  d="$OUT/count-r$n"
  mkdir "$d"
  sed "s|^set Output directory = .*|set Output directory = $d/output|" "$OUT/moving-128-r$n/case.prm" > "$d/case.prm"
  mpirun -np "$n" gdb -q -batch -x "$r/count.gdb" --args "$EXE" "$d/case.prm" > "$d/count.log" 2>&1
done
```

The original raw outputs are retained under the following worktree path.

```text
build-maxwell-curve/translating-signed-rsf-128
```

The normal path is the Simulator's coupled midpoint solve, the fault stage residual with its prescribed-row Krylov correction, then material publication on acceptance. The input, spline integral, checker, substitution and solver residual gate can be read here.

```text
benchmarks/growing_fault/nodal_friction/run.py
benchmarks/growing_fault/nodal_friction/finite_slip.py
benchmarks/growing_fault/nodal_friction/check_finite_slip.py
refactoring/phase-field-fault/results/signed-rsf-45/diagnose.py
source/simulator/solver/fault_stage_linear_solver.cc
```
