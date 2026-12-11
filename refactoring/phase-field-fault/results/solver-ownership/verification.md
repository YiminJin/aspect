# Projected vertex moments on the two solver paths

The parent was `62a365a3910bc02b527f05f92fbfbddc8f8e6284`. The four-file production change is `31f16de44`. Fresh pre-edit runs exercised the mature midpoint patch in both nonlinear modes, the optional pressure filter, the manufactured transfer and the stationary signed curve. Copies of the parent executable and plugins were retained to repeat the complete script, including the moving controls, in a fresh reference directory. Each candidate used the same source inputs, clocks, quadrature, linear backend and rank layout as its own parent.

Across the 184 CSV files in the main comparison, 175 match byte for byte. The other nine match on every column except measured elapsed time. All 98 CSV files from the additional constrained-rate and history run match byte for byte. That gives a maximum parent-to-candidate change of zero at every exported physical row on the same layout, including the full lists of native points underlying each MPI discrepancy. Each executable passed 3,233 assertions in 79 unit cases and the four CTest regressions for fixed fault, advected interior fault, DG stress transport and split spin.

## What each case measured

| Case and layout | Parent and candidate against the independent check | Largest same-layout change and decision |
|---|---|---|
| Mature hanging-node midpoint patch, Picard and Newton, 1/2 ranks | Per run, 213 owned bulk rows and 756 published DG coefficients. Maximum section tangent error $1.67\times10^{-16}$ Pa m (station 0, two ranks), budget $2\times10^{-11}$. Centered section error $1.33\times10^{-13}$ Pa m or less for both perturbations, budget $2\times10^{-10}$. Returned bulk equilibrium ≤ $8.14\times10^{-14}$ Pa m, budget $2\times10^{-10}$. | 0 Pa m at all section/volume rows and 0 Pa at all DG coefficients. Each accepted 0.1 s. The endpoint oracle failed on every run. Its first row is diagnosed below. |
| Mature filtered traction, both modes, 1 rank | At 25 ms Newton vertex 0 has raw compression 5.000291815161372 Pa, filtered compression 5.000294549704058 Pa and shear 3.811299514351092 Pa. Vertex 1 has shear 3.811200485648911 Pa. The nonuniform data exercise the positive-length filter and all three accepted-traction projections. | 0 Pa at both vertices in the three published frames for each method. Both accepted through 25 ms. |
| Mature Picard, prescribed speed and floor, 1/2 ranks | Independent Q24 dense section solve against native Q8. Maximum correction defect $1.3\times10^{-14}$ m/s (budget $3\times10^{-12}$). Free iterations 6/5 at the low/high floor. First two free corrections $(-0.68295369,-0.77234669)$ m/s, high-floor fraction 0.757431876752. Final scaled free residual ≤ $2.71\times10^{-17}$ (budget $64\epsilon$). Physical prescribed reaction goes from −0.0673189940482 to +0.00618973794291 Pa m. | Zero change in every sampled rate, force row and prescribed reaction. Both accepted through 25 ms. The blocked fixture had zero admissible fraction, reaction −0.466931272805 Pa m and no accepted output on either layout. |
| Manufactured transfer, 1/2 ranks | Analytic nodal moments, rates and virtual work below. Both ranks own contributing points. | 0 m²/s and 0 W/m at every matched row. Both operator checks passed. |
| Stationary signed 45°, 64 × 32, 1/2 ranks | Opposite signs occur on adjacent vertices. Largest native signed-moment error $8.68\times10^{-18}$ m²/s (vertex 1, one rank), budget $1.222\times10^{-11}$. Bulk and nodal work were 0.36181891597963045 and 0.36181891597962995 J/m on one rank (budget $10^{-10}$). At this vertex $V=0.09290894686716232$ m/s against 0.09290507041775965 m/s (budget 0.00046453). | 0 m²/s, m/s, Pa and J/m across all nodes, native histories and work records. One correction, zero retries, accepted to 10 ms on both ranks. The 32 × 16 dashpot substitution also accepted at 10 ms with zero difference at all four vertices. |
| Restart and retry | Curved mature Picard, 5 labels and 2,304 native points. One-rank restart and one forced retry matched the clean trajectory exactly at 25 ms. Two-rank resumed stress differed from its continuous two-rank run by at most $1.82\times10^{-15}$ Pa. A changed sense, seed vertex, load or law parameter triggered its original restart diagnostic. Signed cohesive 16 × 8 resumed from 10 to 20 ms on one rank. | 0 at every matched CSV row between builds. The cohesive continuous/resumed endpoint files for nodes, ages, work, native histories, recovered stresses and FE fields are byte-identical within each build. |

The translated-shear Newton fixture was also tried with a Picard override as a possible traction observer case. On both binaries its startup section correction reached the minimum admissible speed at $t=0$, before the first bulk iteration. The positive-length filter case in the table supplied converged nonuniform tractions for both methods.

### An independent transfer check

The benchmark uses three unequal segments (0.20, 0.30 and 0.30 m), a signed manufactured bulk field and its analytic line moments. Its C++ fixture calls the production transfer on each admitted quadrature point. The independent reference on the split support is $b=(0.8)(0.02)(1/24,17/96,-1/16,-1/32)$ m²/s, $V=0.02(0,1,-1/2,0)$ m/s and power 2 W/m. The section length and a strip half-width of 0.105 m give 0.168 m² active area. Test weights pair with the forward evaluation through $z^Tb=\sum_q w_q r_q (N z)_q$. The manufactured test uses both 0° and 45°, with shifts along the tangent and along the normal. It also records unsplit cell quadrature, for which crossing a support edge introduces integration error.

Across the split, orthogonal-projection cases the two-rank maximum moment error is $1.04\times10^{-17}$ m²/s (budget $2\times10^{-12}$). The speed error is $7.29\times10^{-17}$ m/s (budget $2\times10^{-11}$). Both maxima occur at 45°, 0.033 m tangential offset, four subdivisions and vertex 1. The largest bulk/nodal power difference there is $7.33\times10^{-15}$ W/m (budget $5\times10^{-12}$). Using a vertical projection on the inclined curve turns the equal 150 Pa probes into 75 and 225 Pa and changes the first row by more than $4\times10^{-5}$ m²/s. This detects a geometrically wrong foot even when both transfers use the same wrong interpolation. The stationary native return and work checks above exercise the actual Newton candidate with native Q6 area, including its mobility term.

### First failed mature endpoint coefficient

The patch checks the constrained rows, bulk tangent, centered difference, equilibrium and the section action before reading endpoint coefficients. At $t=0.1$ s the first failed published coefficient is cell `0_2:00`, xx, local basis 0 at $(0,0)$ m. Newton on one rank gives 0.1782665548290395 Pa and the patch expects 0.1000000000000001 Pa (budget $2\times10^{-10}$ Pa). The latter is the Maxwell endpoint **before** the outgoing relative spin and boundary flux. The largest difference against this patch reference across the four runs is 0.146523028505 Pa at cell `0_2:22`, yy, basis 6.

For this cell $B=2/3$, $h=0.05$ s, $V_n=3/13$ m/s and $\tau_{xy}$ just before the second spin is $2/13$ Pa. The in-plane diagonal of the incoming tensor is isotropic, and the endpoint has shear. The second half-spin gives departing $g_{xx}=0.1-(2/13)\sin(0.05\times3/13)=0.09822489146012084$ Pa at $y=0$. The inlet function continues to prescribe $g_b=0.3$ Pa there. For the left cell of width 0.125 m, $u_n=0.125$ m/s gives Courant number $C=1/20$ over the outgoing leg. With basis at $0,1/2,1$, the 1-D DGQ2 mass is $M=\tfrac1{30}\begin{pmatrix}4&2&-1\\2&16&2\\-1&2&4\end{pmatrix}$. Set $K_{ij}=\int N'_i N_j-N_i(1)N_j(1)$, $A=M^{-1}K$, $b=M^{-1}(1,0,0)^T$. One SSPRK3 step from the spatially constant departing value adds $(Cb+C^2Ab/2+C^3A^2b/6)(g_b-g_{xx})$. Its first coefficient is $6347/16000$, giving **0.17826655482903414 Pa**. This agrees with Newton within $6\times10^{-15}$ Pa and all four runs within $7\times10^{-13}$ Pa. This localizes the failure to the observer's endpoint reference. Updating its full tensor and cell-moment expectation is a separate fixture correction.

### Moving signed curve

Both grids use the same prescribed 6 m/s translation, 45° curve, 5 ms midpoint, 10 ms endpoint, Q6 native rule and distributed Krylov backend. The first two columns below compare production against the frozen physical gates. The final column gives the strict parent-to-candidate comparison.

| Grid and physical location | Failure in both builds | Change |
|---|---|---|
| 64 × 32, cell `496_0:`, q0 | Rigid-stage and recovered peak errors 680.831268 and 752.691620 Pa, each against 600 Pa. | 0 Pa at every point. |
| 64 × 32, cell `457_0:`, row 3856 | Slip −17.6537328205 vs −17.0361852278 Pa m. Maxwell +17.6648517657 vs +17.0361852278 Pa m. Each allowance is 0.3407237046 Pa m. | 0 Pa m in both components on each layout. |
| 128 × 64, cell `1830_0:`, row 15032 | On two ranks slip −12.8680039248 vs −12.5996786580 Pa m. Error −0.2683252668, allowance 0.2519935732 Pa m. The assembled sum, −0.0510901396 Pa m, passes. | 0 Pa m on both layouts. |
| 64 × 32, accepted stress, two ranks against one | zz has 6 violations, first `1_0:/2`, maximum magnitude $1.141780\times10^{-8}$ Pa at `1_0:/12`. xy has 30, first `1_0:/1`, maximum $2.594631\times10^{-8}$ Pa at `1_0:/23`. | Same identities and signed component values in parent and candidate. |
| 128 × 64, accepted stress, two ranks against one | zz has 19 violations, first `1_0:/30`, maximum magnitude $1.920762\times10^{-8}$ Pa at `4_0:/12`. xy has 63, first `1_0:/24`, maximum $4.532719\times10^{-8}$ Pa at `4_0:/23`. The budget is $10^{-8}$ Pa absolute plus $3\times10^{-11}$ relative. | Same identities and signed component values in parent and candidate. |

The archived fine-grid correction runs on solver `35485d77c` also reproduce the stresses, knot terms, accepted slips and violation lists. A direct comparison of the old raw exports found differences only in the observer's last-vertex endpoint x (one floating-point unit, $2.22\times10^{-16}$ m) and point-foot coordinate $\xi$ (up to $9.99\times10^{-16}$). The current parent is the matched baseline. The earlier ten-leg trajectory and centered-gradient probes are documented in the transport investigation. The archived figure locates the two-minus-one xy stress (Pa) near the inlet and the signed slip contribution (Pa m) in the knot cell. Its report supplies the replay command and caption.

```text
refactoring/phase-field-fault/results/trace-mpi-stress-and-knot-force/trace.png
refactoring/phase-field-fault/results/trace-mpi-stress-and-knot-force/README.md
refactoring/phase-field-fault/results/transport-accumulation-mpi-recovery/README.md
```

| One 10 ms interval | Krylov iterations, 1 / 2 ranks | True free-row relative residual, 1 / 2 ranks (budget $8\times10^{-13}$) | Parent → candidate wall s, 1 / 2 ranks | Peak process RSS, candidate MiB, 1 / 2 ranks |
|---|---|---|---|---|
| Stationary 64 × 32 | 61 / 59 | $1.006\times10^{-13}$ / $1.317\times10^{-13}$ | 8.56 → 7.70 / 6.48 → 4.86 | 810 / 526 |
| Moving 64 × 32 | 59 / 60 | $1.160\times10^{-13}$ / $9.413\times10^{-14}$ | 8.66 → 9.24 / 5.86 → 5.04 | 813 / 529 |
| Moving 128 × 64 | 137 / 110 | $1.494\times10^{-13}$ / $1.317\times10^{-13}$ | 53.3 → 51.5 / 30.4 → 29.2 | 2,569 / 1,428 |

All six signed runs used one nonlinear correction, one prescribed-row solve and zero retries on each build. The timing values are single observations, some concurrent with local CTest. The evidence for this extraction is identical rows, work and iteration counts.

## Reproduce

Run from the worktree root. The SDK was the existing ASPECT 3.1.0 Release build, GCC 12.4, deal.II 9.6.2, Trilinos 14.2 and Open MPI 5.0.6. Its configure-time banner still prints `47b6a8eee`. The verified source tree, build dependencies and captured executable digests identify the tested binaries.

| Binary | SHA-256 |
|---|---|
| Parent | `483f5a8012c42472147e1e06d1a792f583e67e351dca107d78e9ef5022418123` |
| Candidate | `d81469675c742d46efeae872c32d44c3255ffc9423a5968c51a3e1632d84c275` |

The following are the build and run commands. Run the per-revision build block at the respective source revision with its own configured Release build directory, or use the two locally retained SDK copies for the run block. The parent plugins used the parent headers. For the supplemental parent Picard plugin and CTest configuration after editing, the same SDK configuration pointed its source include directory at an exact `git archive 62a365a39 include` extraction. Use fresh run directory names when repeating an existing comparison.

```bash
export PATH=/opt/openmpi/5.0.6/bin:/opt/gcc/12.4.0/bin:$PATH
export LD_LIBRARY_PATH=/opt/openmpi/5.0.6/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export OMPI_MCA_accelerator=null
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 DEAL_II_NUM_THREADS=1 MKL_NUM_THREADS=1
export CMAKE_BUILD_PARALLEL_LEVEL=1
review=$PWD/build-fault-ownership-review
build=$PWD/build-maxwell-curve/release
evidence=refactoring/phase-field-fault/results/solver-ownership
# Set rev=parent at 62a365a39 or rev=candidate at 31f16de44.
sdk=$review/$rev-sdk
mkdir -p "$sdk"
cmake --build "$build" --target aspect -j2
cp "$build/aspect-release" "$sdk/aspect-release"
for item in 'patch fixed_fault/midpoint_patch' 'section fixed_fault/coupled_newton' \
            'pilot growing_fault/nodal_friction' 'picard fixed_fault/picard_section'; do
  read -r target project <<< "$item"
  cmake -S "benchmarks/$project" -B "$sdk/$target" -DAspect_DIR="$build"
  cmake --build "$sdk/$target" -j2
done
cmake -S tests -B "$review/$rev-ctest" -DAspect_DIR="$build" \
  -DASPECT_BINARY="$sdk/aspect-release" -DCMAKE_BUILD_TYPE=Release \
  -DASPECT_RUN_ALL_TESTS=ON -DASPECT_COMPARE_TEST_RESULTS=ON
ctest --test-dir "$review/$rev-ctest" -R '^(fixed_fault|layered_moving_fault|dg_stress_spin_order|dg_stress_transport)$' \
  --output-on-failure -j1
```

```bash
bash "$evidence/replay.sh" "$review/parent-sdk" "$review/reference"
bash "$evidence/replay.sh" "$review/candidate-sdk" "$review/candidate"
python3 -B "$evidence/compare.py" "$review/reference" "$review/candidate"
python3 -B "$evidence/check_history.py" "$review/parent-sdk" "$review/parent-ctest" \
  "$review/reference/stationary-r1/case.prm" "$review/parent-history-final"
python3 -B "$evidence/check_history.py" "$review/candidate-sdk" "$review/candidate-ctest" \
  "$review/candidate/stationary-r1/case.prm" "$review/candidate-history-final"
python3 -B "$evidence/compare.py" "$review/parent-history-final" "$review/candidate-history-final"
```

The main driver records each oracle exit in `check-status`. The patch checker runs separately on each already-exported layout so its first endpoint discrepancy leaves the other three observable. The moving checker records its physical and cross-rank failures independently in the measured CSVs. Running the checkout’s `contrib/utilities/indent` with AStyle 2.04 on isolated copies of the four touched C++ files reproduced each source byte for byte. `git diff --check` passed.
