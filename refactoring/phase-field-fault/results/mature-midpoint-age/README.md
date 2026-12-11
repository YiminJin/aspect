# Mature fault interpolation and midpoint age

The accelerating patch qualifies physical midpoint age for mature rate-and-state friction. At a 5 s step the largest traction, speed and endpoint-age errors fall from 9,404 to 361 Pa, from 0.02872 to 0.0006811 mm/s, and from 8.747 to 0.08807 s. Both methods start from the same accepted state. The separate spatial change preserves the balanced mature load and the signed-curve work.

The tracked baseline was clean at `75e6d99023e4f207dfd1881ac97609da8596c681`. Commit `37e3076e7` shares the segment coordinate and interpolation. Commit `bab9acd65` changes the mature constitutive stage and its tangent. All three revisions use the same ASPECT 3.1.0 Release configuration, GCC 12.4, deal.II 9.6.2, Trilinos 14.2 and Open MPI 5.0.6. Runs use one thread per rank. The timestep comparison uses one rank. The mesh and signed-work checks also use two.

The retained executable SHA-256 values are `d81469675c742d46efeae872c32d44c3255ffc9423a5968c51a3e1632d84c275` for the incoming build and `51a912188c8b90b046193cf4aec1f1f9b1694c51aa5f030484dca51a24d0ddce` for the spatial build.

## Spatial contract and controls

`FaultSegmentCoordinate` owns the ordered first vertex, the dimensionless coordinate $\xi$ on the segment, and $N=(1-\xi,\xi)$. The mature projection foot and the cohesive material station use it directly. The stock mature law interpolates vertex ages in seconds. The BP3 plugin exponentiates the interpolated logarithms. A cohesive station carries its own age through the step and samples the signed vertex **rate** with $N$. Each caller supplies its area or line measure. The balanced lift samples $V_j+\xi(V_{j+1}-V_j)$, so equal vertex rates give exactly zero correction after subtracting their common reference speed.

| Before and after the spatial commit | Observed result |
| --- | --- |
| Freely sliding BP3 balanced lift, 512 cells, three vertices, 0 and 1 s | All accepted shear, rate, age and slip records are byte-identical. The largest absolute errors from steady sliding are $3.42\times10^{-6}$ Pa, $6.70\times10^{-21}$ m/s and $9.32\times10^{-10}$ s. |
| Accelerating stock law, 5 s steps to 60 s | Every accepted vertex record is byte-identical. |
| Inclined BP3 plugin, vertex ages 240, 180 and 360 s, two 5 s steps | Maximum changes are 0 Pa, $8.14\times10^{-20}$ m/s and $2.85\times10^{-14}$ s. |
| Stationary signed 45° curve, 64 × 32 cells, 0.01 s, order 6 | Native work is 0.361818915979630 J/m on both MPI layouts. The native, line-law and ledger work checks pass with $10^{-10}$ J/m tolerance. The work-adjoint defects are $2.78\times10^{-16}$ and $4.44\times10^{-16}$ J/m on one and two ranks. |

A separate unit regression calls the production projected slip-stress operator at $\xi=0.0003, 0.4712, 0.03$, $V_{\rm plate}=10^{-9}$ m/s, $\chi=0.025$ per metre and $\kappa=10^{16}$ Pa s. Equal endpoint speeds return exactly zero stress. Directly summing the two weighted plate speeds at one of these coordinates would create $5.17\times10^{-11}$ Pa of spurious shear. At $\xi=0.03$, doubling the second endpoint speed gives the independently expected shear of −7,500 Pa.

The signed nodal and station-age exports agree byte for byte on each matching layout. A few returning bulk stress coefficients differ at roundoff. The largest one-rank difference is $4.55\times10^{-13}$ Pa in the accepted field at cell `204_0:`, component 5, local basis 0. The maximum balance-ledger difference is $9.45\times10^{-20}$ J/m. The independent signed work comparison uses the native area, signed line-law work, both slip senses present along the trace, and the published energy ledger.

### Moving signed controls

At 6 m/s the pre-existing knot-force checks still fail. All 40 scalar gate outcomes at each grid and rank layout match the baseline. Every failing knot or stress-maximum scalar has the same printed value. At 128 × 64 the knot slip force is −12.868003925 Pa m against −12.599678658 Pa m (tolerance 0.251993573 Pa m). The initial native fields, trial exports and manufactured knot rows are byte-identical on matching layouts. At the accepted endpoint, the maximum same-layout vertex-rate change is $2.02\times10^{-16}$ m/s.

The MPI stress comparison retains its original absolute $10^{-8}$ Pa and relative $3\times10^{-11}$ tolerances. At 64 × 32 all six zz and 30 xy violating sample identities match. At 128 × 64 all 19 zz identities match, and 62 of the 63 original xy violations remain. Cell `6_0:`, Q8 point 22, moved just inside its threshold of $1.0000007\times10^{-8}$ Pa. The one-/two-rank xy difference changed from $1.0056490\times10^{-8}$ to $9.8820486\times10^{-9}$ Pa. The peak xy discrepancy is still at cell `4_0:`, point 23, changing from $4.53272\times10^{-8}$ to $4.52926\times10^{-8}$ Pa. Both layouts still fail the registered moving check.

## Constitutive stage and Newton matrix

For positive mature vertex speeds $V_j$ (m/s), accepted vertex ages $\theta^n_j>0$ (s), slip distance $D_c>0$ (m) and physical half-duration $h=\Delta t/2$, the resistance law predicts

$$
A_j(h)=\theta_j^n e^{-x_j}+h\frac{1-e^{-x_j}}{x_j},\qquad x_j=V_jh/D_c .
$$

The continuous limit at $x_j=0$ supplies the aging term. The point age is $I(A)=\sum_jN_jA_j$ for the stock law and $I(A)=\exp(\sum_jN_j\log A_j)$ for BP3. The signed curve instead applies this same aging solution at each material station using its local speed magnitude. At initialization $h=0$ for friction and history, including when the Maxwell solve uses a positive initialization interval. Trial residuals, line searches and Jacobians read the same parent. Acceptance publishes $A_j(\Delta t)$ and adds $\Delta t V_j$ to slip once.

The regularized positive-speed law is
$$
R(V,\theta,\sigma)=\sigma a\,\operatorname{asinh}\!\left[\frac{V}{2V_0}
  \exp\!\left(\frac{f_0+b\log(\theta V_0/D_c)}{a}\right)\right]+\eta_{\rm rad}V .
$$
The stock and BP3 histories both use a constant aging slip distance $D_c$. The BP3 depth transition changes the direct effect $a$.

At a mature bulk quadrature point the test measure is $N_i\chi\,dA$ with normalized transverse density $\chi$ (1/m). Let $R(V,\theta,\sigma)$ be the friction plus radiation traction in Pa, $V=\sum N_jV_j$, $\sigma>0$ the compression and $\kappa=hG/(1+hG/\eta)$ the Maxwell stage viscosity. With the background and bulk iterate fixed the negative derivative of driving minus resistance is

$$
K_{ij}=\int N_i\chi\left[(\kappa\chi+R_V)N_j
       +R_\theta\frac{\partial I}{\partial A_j}\frac{\partial A_j}{\partial V_j}\right]dA .
$$

The interpolation derivative is $N_j$ for arithmetic age and $N_j I/A_j$ for log age. Unequal neighboring ages or trial rates can give different off-diagonals. The section retains both bands, zeros the increments at prescribed and active vertices, and solves the free tridiagonal system with LAPACK adjacent-row pivoting. Work and storage remain linear in the vertex count. The pressure derivative is evaluated at the same stage. The positive-speed floor, prescribed-speed reactions and endpoint checkpoint representation retain their physical meanings.

On mature Newton the Simulator calls `FaultStokesCoupling::linearize_section_balance`. Mature Picard calls `FaultStokesCoupling::solve_rates`. Both request `FaultResistance::at_midpoint` and assemble `BulkPoint::add_balance`. The material publishes the endpoint in `PhaseFieldFault::accept_section_rates`. A memoryless law can implement its existing local-speed response. BP3 supplies spatial coefficients and log-age interpolation through the resistance interface. The cohesive stage calls `CurveRateState::integrate`, with station history committed by the cohesive material.

```text
include/aspect/reconstructed_fault/segment_coordinate.h
include/aspect/material_model/rheology/fault_resistance.h
source/material_model/rheology/rate_and_state_friction.cc
source/simulator/solver/fault_section_balance.cc
```

## Accelerating patch and independent reference

The input specializes the existing homogeneous mature fault example to a 2,000 m wide, 1,000 m long shear patch. Two bulk cells and a three-vertex vertical trace at along-fault distances 0, 350 and 1,000 m admit an exactly homogeneous physical solution. The endpoints share the free sliding law. The tangential walls hold the patch. Spatially uniform pressure carries the prescribed quadratic top normal traction. This gives Picard a resolved bulk residual after time extrapolation. Friction uses the 50 MPa adiabat. The initial age is 240 s, three times the steady age at the initial speed of 0.1 mm/s. The scientist can change this initial age in the parameter file.

The shallow BP3 material has $a=0.010$, $b=0.015$, $f_0=0.6$, $V_0=10^{-6}$ m/s, $D_c=0.008$ m, radiation damping 4,624,440 Pa s/m, $G=32,038,120,320$ Pa and $\eta=10^{26}$ Pa s. Constant phase gives $\chi=1/W$. In the tangent-normal frame write $S=\tau_{tn}$, $D=(\tau_{tt}-\tau_{nn})/2$, $\gamma=V/W$ and $\tau_b=29,673,129.114004057$ Pa. The independent initial-value problem is

$$
\dot S=\gamma D-GS/\eta-G\gamma,\qquad
\dot D=-\gamma S-GD/\eta,\qquad
\dot\theta=1-V\theta/D_c,\qquad R(V,\theta,50\ {\rm MPa})=\tau_b+S .
$$

The reference starts from $S=D=0$, solves the positive fixed-age traction equation with Brent’s method in log speed, and integrates the stress and age with DOP853. Halving its maximum step from 1 s to 0.5 s changes 241 samples by at most $3.73\times10^{-9}$ Pa, $4.72\times10^{-18}$ m/s and $1.63\times10^{-12}$ s. At 60 s the reference is 29.531234 MPa, 0.233094 mm/s and 112.893451 s. The 0.001 s Maxwell initialization interval perturbs the exported startup shear by 0.801 Pa and the speed by $1.61\times10^{-10}$ m/s. The error norms start with the first physical interval.

Traction and speed use the midpoint clock. Age uses the endpoint clock. Entries below are maxima over **all** three vertices and all positive steps. The largest errors at $\Delta t=5$ s occur on the last interval, at 57.5 s for traction and speed and 60 s for age.

| Step (s) | Incoming traction (Pa) | Midpoint traction (Pa) | Incoming rate (mm/s) | Midpoint rate (mm/s) | Incoming age (s) | Midpoint age (s) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 14,530 | 1,300 | 0.04232 | 0.002344 | 15.696 | 0.35449 |
| 5 | 9,404 | 360.89 | 0.02872 | 0.0006811 | 8.7469 | 0.088071 |
| 2.5 | 5,442 | 95.657 | 0.01723 | 0.0001851 | 4.6572 | 0.021984 |
| 1.25 | 2,945 | 24.666 | 0.009538 | 0.00004834 | 2.4098 | 0.005494 |

On the last halving the observed orders for traction, rate and age are 0.89, 0.85 and 0.95 with incoming age, and 1.96, 1.94 and 2.00 with midpoint age. As a second reference, the 0.3125 s midpoint ASPECT trajectory differs from the continuous solution by at most 1.58 Pa, $3.13\times10^{-9}$ m/s and 0.000344 s. Comparing both closures against that run at matching clocks gives the same decision. At 5 s the refined-grid two-rank solution differs from the one-rank solution by $1.35\times10^{-7}$ Pa, $5.89\times10^{-18}$ m/s and $1.34\times10^{-12}$ s. The Picard/Newton differences are $1.98\times10^{-6}$ Pa, $1.26\times10^{-14}$ m/s and $1.71\times10^{-9}$ s.

![Transient trajectories and timestep convergence](transient.png)

**Figure 1.** Top panels show the central vertex with 5 s steps, sampled at the physical clock of each quantity, and the independent continuous trajectory. Bottom panels show the largest error across all vertices and times. The replay command below regenerates the figure and its tables.

## Discriminating checks and cost

* **Assembled Newton action.** At the second step, multiply the three incoming vertex rates by 0.70, 1.02 and 1.34 to form a nonuniform trial. Perturb each column about that same trial without publishing history. At a 5 s step, the centered-difference discrepancy divided by the largest action is $1.98\times10^{-7}$, $1.94\times10^{-9}$ and $2.35\times10^{-10}$ at relative perturbations $10^{-3}$, $10^{-4}$ and $10^{-5}$. Independent Q8 integration over the two nonaligned material segments gives $1.98\times10^{-9}$. Freezing the two stage ages in that integral gives **0.05153**. At this trial $\max|K-K^T|/\max|K|=1.76\times10^{-4}$. Applying the factored solve to each action recovers its direction within $1.36\times10^{-20}$ m/s. The separate inclined BP3 log-age test gives $8.26\times10^{-11}$ at $10^{-5}$.
* **Acceptance and computational work.** Both methods accepted every scheduled step on the 60 s transient. At $\Delta t=5$ s there were 37 incoming and 38 midpoint full Newton corrections including initialization. ASPECT counted 409 and 421 outer Stokes Krylov iterations respectively. For simultaneous accuracy targets of 500 Pa, 0.001 mm/s and 0.2 s, the coarsest qualifying tested steps were 0.078125 s with incoming age and 5 s with midpoint age. This took 768 versus 12 accepted physical steps and 1,537 versus 38 global corrections (17,444 versus 421 outer Krylov iterations). In the sequential replay the two qualifying runs took 4.27 s and 0.170 s, respectively, for the same 60 s interval. The refinement table records the wall time for every run. These are two-cell timings, including the observation plugin.
* **Other section paths.** The memoryless logarithmic law reproduced the dense-reference Picard corrections, prescribed reaction, damping and expected floor-blocked failure on one and two ranks. The free phase-ridge case gave a scaled independent force residual of $1.05\times10^{-14}$ at its second endpoint. A separate five-station Newton restart from Picard reproduced the continuing endpoint within $1.02\times10^{-13}$ s in age. On the homogeneous lifecycle control, forced retry, both restart selections, and permutation of the stress fields have zero differences in the checked records. The test inlet now looks up the stress component by name. The incoming and spatial Release unit runs passed 3,233 assertions in 79 cases. The final suite passed 3,240 in 80 cases. All four scoped CTest cases passed.
* **Older translated-shear control.** Its Picard startup hits the speed floor at zero physical time on both the preserved and current executables, before the first bulk correction. Running its Newton input separately reaches the first endpoint. The older analytical checker already disagrees there with the incoming-age build (first sampled xx stress 0.384164 Pa versus 0.382075 Pa). Its prescribed top traction uses an exponential Maxwell factor and an initial speed of 0.0547160 m/s. The actual midpoint initialization gives 0.0585508 m/s. That fixture also compares outgoing DG stress to a rigidly translated continuum ramp. The transient qualification above uses its own converged physical reference and separate initialization check.

The result qualifies midpoint age over this tested accelerating interval. The full BP3 earthquake-cycle trajectory and large-timestep recovery through an event remain open qualification intervals. The next application check is a matched adaptive BP3 acceleration interval, comparing station histories, accepted step sizes and rejections.

## Reproduction

Use a fresh run directory. The replay takes three SDK directories. Each contains the revision's `aspect-release` and matching `patch`, `bp3` and `pilot` plugin builds. The observer sources in this change build against all three revisions. For a fresh build, configure ASPECT at each listed commit and use its own `Aspect_DIR` for all three plugin targets. Use the observer from the qualified worktree for earlier revisions, and the BP3 and nodal plugins from the revision being built.

```bash
export PATH=/opt/openmpi/5.0.6/bin:/opt/gcc/12.4.0/bin:$PATH
export LD_LIBRARY_PATH=/opt/openmpi/5.0.6/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export OMPI_MCA_accelerator=null
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 DEAL_II_NUM_THREADS=1 MKL_NUM_THREADS=1
export CMAKE_BUILD_PARALLEL_LEVEL=1
export ASPECT_SOURCE_DIR=$PWD
export MPLCONFIGDIR=${TMPDIR:-/tmp}/mpl-mature-age
r=$PWD/build-mature-age
b=$PWD/build-maxwell-curve/release
e=$PWD/refactoring/phase-field-fault/results/mature-midpoint-age
# The retained run is in replay. The repeat below uses a fresh directory.
bash "$e/replay.sh" "$r/sdk/parent" "$r/sdk/spatial" "$r/sdk/midpoint" "$r/replay-fresh" "$e"
# Regenerate the figure and tables from the retained accepted records alone (wall times are specific to the run).
python3 -B benchmarks/fixed_fault/midpoint_age/check.py "$r/replay" "$e"
```

The equivalent SDK build commands, run for each revision with its source and release build assigned to `src` and `build`, are

```bash
cmake --build "$build" --target aspect -j3
mkdir -p "$sdk"
cp "$build/aspect-release" "$sdk/aspect-release"
cmake -S "$ASPECT_SOURCE_DIR/benchmarks/fixed_fault/midpoint_age" -B "$sdk/patch" -DAspect_DIR="$build"
cmake -S "$src/benchmarks/bp3_qd_thrust" -B "$sdk/bp3" -DAspect_DIR="$build"
cmake -S "$src/benchmarks/growing_fault/nodal_friction" -B "$sdk/pilot" -DAspect_DIR="$build"
for target in patch bp3 pilot; do cmake --build "$sdk/$target" -j1; done
```

The scoped acceptance commands use the registered test plugins from CTest.

```bash
"$b/aspect-release" --test
cmake -S tests -B "$r/ctest" -DAspect_DIR="$b" -DASPECT_BINARY="$b/aspect-release" \
  -DCMAKE_BUILD_TYPE=Release -DASPECT_RUN_ALL_TESTS=ON -DASPECT_COMPARE_TEST_RESULTS=ON
ctest --test-dir "$r/ctest" -R '^(fixed_fault|layered_moving_fault|dg_stress_spin_order|dg_stress_transport)$' \
  --output-on-failure -j1
python3 -B benchmarks/fixed_fault/check_lifecycle.py "$b/aspect-release" "$r/ctest/libfixed_fault.release.so" "$r/lifecycle-replay"
cmake -S benchmarks/fixed_fault/picard_section -B "$r/midpoint-log-law" -DAspect_DIR="$b"
cmake --build "$r/midpoint-log-law" -j1
python3 -B benchmarks/fixed_fault/picard_section/check.py "$b/aspect-release" \
  "$r/midpoint-log-law/libpicard_section.release.so" "$r/log-law-replay" --ranks 1 2
cmake -S benchmarks/fixed_fault/phase_ridge -B "$r/midpoint-ridge" -DAspect_DIR="$b"
cmake --build "$r/midpoint-ridge" -j1
python3 -B benchmarks/fixed_fault/phase_ridge/run.py "$b/aspect-release" \
  "$r/midpoint-ridge/libphase_ridge.release.so" "$r/ridge-replay" free 32
```


The separate moving controls used the same parameters on the archived incoming SDK and the spatial SDK. The incoming outputs are retained under the previous ownership review. Each checker returns 1 for the recorded physical failures.

```bash
pilot=benchmarks/growing_fault/nodal_friction
sdk=$r/sdk/spatial
for cells in 64 128; do
  for n in 1 2; do
    d=$r/moving${cells}-r$n
    python3 -B "$pilot/run.py" "$sdk/aspect-release" "$sdk/pilot/libnodal_pilot.release.so" "$d" \
      --mode signed-rsf --sense 1 --speed 6 --duration .01 --order 6 --cells "$cells" --ranks "$n" --solver 'distributed Krylov'
    args=()
    if [[ $n == 2 ]]; then args=(--compare "$r/moving${cells}-r1"); fi
    rc=0
    python3 -B "$pilot/check_finite_slip.py" "$d" 6 "$r/moving-measures/moving${cells}-r$n" --rsf "${args[@]}" || rc=$?
    test "$rc" -eq 1
  done
done
```
