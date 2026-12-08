# A fixed cohesive fault under prescribed and free slip

A formed fault can keep its phase and plane fixed and still store shear, relax it and return a different slip rate under the same load. The existing growing Newton solver advances this specialization. The storage-free mature trace remains the model for a pre-existing frictional fault.

Tested ASPECT parent `ea27d3d08cec2b95fd2404b038942c8eb35bdcf3` and production change `792f8b9ec338089eab38c287ff0e3f4e52358f06`. Release executable SHA-256 `ee84a433f4a720e27be2284a0711ef12ad9646c9a90f174cdc60dd39f5bcbda3`. The reused CMake build prints an older configure-time SHA in its banner.

## Fixed coefficients and common loading

In the formed-reduction growing input, keep the phase composition method `midpoint fault phase` and add

```text
subsection Material model
  subsection Phase field fault
    set Fix cohesive phase = true
  end
end
```

The usual Simulator step transports accepted history, solves for half-step displacement, scaled pressure, Bernstein phase and strip resistance, and publishes the endpoint through the material's acceptance callback. All phase rows remain in the physical residual and Jacobian. Each phase correction row becomes an identity in the bordered direct factorization. Equal bounds enforce the parent coefficients through line search, projected convergence and endpoint extrapolation. The fixed branch verifies the incoming seed, then bypasses prospective-plane search. A seed ending at 0.55 m on the four-strip mesh was refused at the first positive step.

Both laws start on the 1 m square with horizontal positive-x slip, uniform phase 0.2, zero slip and cohesive inventory, and physical shear stress 2 Pa. Equal in-plane normal stresses vary as $(y/1\,\mathrm m)\,\mathrm{Pa}$ and balance a pressure gradient. This gives the mature stopping criterion a resolved initial load. Removing the gradient while keeping stationary walls gave an initial mature bulk residual of 1.12e−15 and a relative target of 1.12e−25. The matched inputs retain the ordinary solver tolerances. Rock velocity at initialization agrees with zero within 2e−13 m/s on the correctness mesh. Adiabatic compression is 2 Pa. We compare the pressure gradient after subtracting each volume mean. The first-step pressure offsets are 0.4705882353 Pa (growing) and zero to roundoff (mature).

Four equal strips or five Q1 vertices represent the same constant rate over width $W=1$ m. On one and two ranks the measured native engineering rate equals $V/W$. The existing, separately assembled bulk patch with virtual velocity $(0.3y,0.3x)$ gives slip-load power **0.0282352941176 W/m** on both routes. The finite-slip nonuniform ridge row remains +0.0056762578721 Pa m and is excluded from the uniform law comparison.

The prescribed control has stationary walls. The free control holds the walls still for two steps, then applies pure shear with engineering rate 0.24 s⁻¹. The incoming rock velocity for all three transport operations is zero to solver precision. After the traces diverge each uses its own accepted parent. For the mature trace we independently rotate that parent by the slip spin, angle $\Delta t V_{\rm seed}/2$ on this horizontal unit band. The seed is the imposed target or the previous free rate, including the zero-duration initialization. This predicts 1.999999000000 Pa for the first imposed rotated parent, against 2 Pa on the growing route. We check the accepted DG shear and both normal components as well as native midpoint stress.

## Physical results

Here $G=100$ Pa, $\eta=20$ Pa s, $m=4$, $H=1.5$, $I=WH$, $h=\Delta t/2$ and $B=(1+hG/\eta)^{-1}$. Each reference starts with accepted engineering strain $a_n$. At the midpoint it uses
$q_m=B(Ga_n/H+hGV/I)$, $q_{n+1}=2q_m-Ga_n/H$, and $\tau_m=B(\tau_{\rm parent}+Gh\dot\gamma_{\rm bulk})-GBhV/W$.
Storage-free slip has $q_m=0$. Prescribed growing traction comes from the signed strip root. Prescribed mature traction is the sum of the **unreplaced** physical Q1 rows divided by the 1 m length. The test law supplies zero dummy friction on these rows. For free slip we solve $\tau_m-q_m=ZV$ independently with the same explicit $Z=20$ Pa s/m on both routes.

Measured prescribed results, with the physical endpoint clock in the first column. Successive steps of 0.025 s start from the preceding accepted history.

| End (s) | Imposed V (m/s) | Midpoint excess, cohesive / mature (Pa) | Reaction, cohesive / mature (Pa) | Endpoint cohesive excess (Pa) | Cohesive inventory (J/m) |
|---:|---:|---:|---:|---:|---:|
| .025 | .04 | .03137254902 / 0 | 1.80392157 / 1.83529318 | .06274509804 | .0000295271050 |
| .050 | .04 | .09042675894 / 0 | 1.43483276 / 1.52525624 | .11810841984 | .0001046219913 |
| .075 | .02 | .12684714024 / 0 | 1.14838184 / 1.27522450 | .13558586064 | .0001378764420 |

The first midpoint and endpoint reproduce **8/255 and 16/255 Pa**. The mature excess is below 1e−15 Pa on the reported two-rank trajectory. Both final signed slips are 0.0025 m. Final DG shear is 1.17052717 / 1.17052297 Pa and final interval reaction work is 0.000574190922 / 0.000637612252 J/m. Independent native integration of $Ga^2/(2H)$ and midpoint dissipation verifies $\Delta t\,q_m V=\Delta E_c+\Delta t(G/H)a_m^2/\lambda$ for each interval, with zero phase work. For example, step two gives a 0.0000750948863 J/m inventory gain and 0.0000153318726 J/m relaxation loss. A private step-two replay clears only incoming cohesive strain. Its first failure is midpoint excess **0.03137254902 instead of 0.09042675894 Pa**, a −0.05905420992 Pa error against a 3.64e−12 Pa budget.

| End (s) | Free V, cohesive / mature (m/s) | Signed traction, cohesive / mature (Pa) | Signed slip, cohesive / mature (m) |
|---:|---:|---:|---:|
| .025 | .085714286 / .088888611 | 1.71428571 / 1.77777222 | .002142857 / .002222215 |
| .050 | .061224490 / .069134980 | 1.22448980 / 1.38269960 | .003673469 / .003950590 |
| .075 | .056588921 / .067104371 | 1.13177843 / 1.34208742 | .005088192 / .005628199 |

Suppressing rotation only in the independent first free-stage calculation gives 0.088888889 m/s for the mature law. The rotation correction is −2.78e−7 m/s, compared with the measured 0.00317433 m/s separation between laws.

![Midpoint excess shear traction and signed slip speed versus midpoint time for both laws under prescribed and free slip.](uniform.png)

*The markers sample the three positive-duration midpoints. The prescribed rate falls on the third interval. The free-slip wall shear increases on that interval.*

The scalar checks use absolute tolerances of 8192 machine epsilons times the 2 Pa, 0.1 m/s and 0.01 J/m scales. On the 4×4 mesh an interior velocity bubble drives the minimum mass-normalized physical phase residual to −424.42 in units of the 150 Pa fracture density scale. The private fixed-row solve returns **zero for every one of 144 phase corrections**. The projected residual is zero, all four planes are established, and zero strips are eligible for prospective search. Every published phase coefficient equals its initial value. On two ranks a restart from the 0.025 s checkpoint, with nonzero inventory, reproduces the clean fields, native tensors, section slip and work ledger exactly through 0.075 s. The ordinary three-step evolving seed reproduces the reviewed executable's exports exactly. The Release unit suite passed 3,487 assertions in 85 cases. The BP3 pilot and production inputs passed parameter validation with the BP3 plugin.

## Cost and tested stability

The timed free-slip runs use an 8×8 mesh, one pinned rank/thread, ordinary material and velocity statistics only, twelve 0.025 s intervals and the pure-shear load on the last interval. Same tolerance 1e−10 and matched initial step, output and clocks. All runs accepted 12 steps, rejected zero and took 12 positive-duration Newton corrections. One warmup triplet was discarded, followed by four measured triplets in alternating order. Positive-interval wall time subtracts ASPECT's step-zero elapsed time from the final elapsed time. Launch-inclusive time also includes MPI and program startup/shutdown.

| Comparison | Positive-interval wall s / simulated s, median [range] | Launch-inclusive wall s / simulated s | Positive-interval linear work |
|---|---:|---:|---|
| Cohesive, explicitly fixed | 8.053 [8.027, 8.090] | 14.71 [14.67, 14.86] | 24 UMFPACK factorizations and solves |
| Cohesive, naturally unchanged | 8.045 [8.013, 8.260] | 14.74 [14.58, 14.91] | 24 UMFPACK factorizations and solves |
| Storage-free mature trace | 1.283 [1.273, 1.360] | 8.28 [8.08, 8.64] | 12 block-AMG Newton solves, 243 outer FGMRES iterations, 486 velocity and 243 Schur iterations |

**Same backend and law.** All accepted fields and native exports agree exactly between explicit and natural fixing on the timed mesh and loading in separate diagnostic runs. Each direct step factors a continuity projection and a coupled correction. The 1,239-row bordered system retains 576 phase rows. Total direct setup and solve/check time over 0.30 simulated seconds was 1.320 / 0.245 wall seconds with the freeze and 1.321 / 0.247 with natural bounds. The measurements resolve no end-to-end timing benefit from explicitly fixing phase.

**Different implemented routes.** Total DG transport timer medians were 0.0382 s (cohesive, including the cohesive projection and six-component advection) and 0.0332 s (mature, three-component advection). The advection kernel itself took 0.0256 / 0.0327 s. A separate twelve-stage replay measured about 0.028 s for cohesive endpoint assembly and recovery and below 0.0003 s for neighborhood setup on either branch. Fixed-phase prospective search costs zero calls. Physical phase assembly shares the native quadrature loop with mechanics. The measured route difference includes phase rows, section transfer, direct versus iterative linear algebra and different convergence tests. Its storage-only share is unresolved.

On stationary walls, halving the timestep from .025 to .0125 s reduced the error in mean speed over the same final interval [0.05, 0.075] s from 7.05e−5 to 1.77e−5 m/s (cohesive) and 1.06e−4 to 2.63e−5 m/s (mature). Corresponding traction errors fell from 0.001410 to 0.000355 Pa and from 0.002121 to 0.000526 Pa. The continuous references are the exponential cohesive relaxation and the spin-coupled mature stress ODE. With the wall loading change and adaptive controls, both laws accepted .00625, .0125, .025, .025 and .00625 s, with zero retries. The final adaptive step transports an already moving parent and is used for the clock comparison. These tests cover a positive dashpot above the mature floor. RSF nucleation remains outside the tested stability range.

### Additional backend check

The growing distributed Krylov backend accepted the free-slip trajectory and held phase fixed on both layouts. At the default 1e−10 Newton tolerance, the existing **1e−12 Pa** near-zero accepted-field comparison against direct first fails at cell `0_0:`, component 4 (xx), local coefficient 1. On one rank, step 3 gives −3.74472e−12 versus +1.05211e−15 Pa. On two ranks, step 1 gives −1.03396e−12 versus +3.50414e−16 Pa. The independent solution has zero xx stress at this support point. A Newton tolerance of 2e−17 resolves the coefficient on both layouts with the original comparison budgets. The timings above use direct for both cohesive runs.

## Reproduce

From the worktree root, use a Release build of the production commit plus the benchmark/report commit, deal.II 9.6.2 and Open MPI 5.0.6. The checkout's MPI wrapper binds the one-thread ranks to cores 8 and 10. Elsewhere, substitute a locally bound MPI launcher. Each run requires a fresh destination. The generator writes the complete physical input and log for each case. The test material changes the mature fixture's cached kinematic targets at the rate change. Production mature inputs continue to use time-independent targets. Timings use the ordinary material without the diagnostic observer.

```sh
source build-pressure-velocity/env-bulk.sh
release="$PWD/build-maxwell-curve/release"
out=$(mktemp -d "$PWD/build-frozen-phase-replay.XXXXXXXX")
bulk=benchmarks/fixed_fault/bulk_stokes_patch
formed=benchmarks/growing_fault/formed_reduction
seed=benchmarks/growing_fault/check_linear_backends.py
cmake --build "$release" --target aspect.exe.release -j2
cmake -S "$bulk" -B "$out/plugin" -DAspect_DIR="$release" -DCMAKE_BUILD_TYPE=Release
cmake --build "$out/plugin" -j2
cmake -S benchmarks/growing_fault -B "$out/dashpot" -DAspect_DIR="$release" -DCMAKE_BUILD_TYPE=Release
cmake --build "$out/dashpot" -j2
dashpot="$out/dashpot/libgrowing_fault_checks.release.so"
exe="$release/aspect-release"
plugin="$out/plugin/libbulk_stokes_patch.release.so"
python3 -B "$formed/frozen_trial.py" "$exe" "$plugin" "$dashpot" "$out/check" --mpiexec "$mpi"
python3 -B "$formed/frozen_trial.py" "$exe" "$plugin" "$dashpot" "$out/time" --mpiexec "$mpi" --suite timing
python3 -B "$formed/check_frozen_trial.py" "$out/check" "$out/uniform.png" --timing "$out/time"
python3 -B "$bulk/run.py" "$exe" "$plugin" "$out/bulk" --freeze-uniform \
  --ridge-speed 1e-22 --growing-nonlinear-tolerance 1e-15 --mpiexec "$mpi"
python3 -B "$seed" compare "$out/check/imposed-growing-2/output" "$out/check/resume/output" --from-step 2
python3 -B "$seed" compare "$out/check/resolved-fixed/output" "$out/check/resolved-natural/output"
base="$PWD/build-slip-consistency/accept/prefix/bin/aspect-release"
for side in base exe; do
  if [ "$side" = base ]; then bin="$base"; else bin="$exe"; fi
  taskset -c 12 python3 -B "$seed" run "$bin" "$out/seed-$side" --solver direct --steps 3
done
python3 -B "$seed" compare "$out/seed-base/output" "$out/seed-exe/output"
(cd "$out" && "$exe" --test)
```

To reproduce the additional Krylov coefficient comparison, use the generated free-slip input. Set `np=1` or `2`. The comparison at the original tolerance reports the row above. For the resolved run use a fresh output directory and append `set Nonlinear solver tolerance = 2e-17` to the generated Krylov input.

```sh
np=1
d="$out/krylov-$np"
mkdir "$d"
sed -e "s|^set Output directory = .*|set Output directory = $d/output|" \
    -e 's/set Growing fault linear solver = direct/set Growing fault linear solver = distributed Krylov/' \
    "$out/check/free-growing-$np/case.prm" > "$d/case.prm"
"$mpi" -np "$np" "$exe" "$d/case.prm"
python3 -B "$seed" compare "$out/check/free-growing-$np/output" "$d/output"
```

BP3 parameter validation used its independently built plugin and the ordinary inputs.

```sh
cmake -S benchmarks/bp3_qd_thrust -B "$out/bp3-plugin" -DAspect_DIR="$release" -DCMAKE_BUILD_TYPE=Release
cmake --build "$out/bp3-plugin" -j2
mkdir "$out/bp3"
cp benchmarks/bp3_qd_thrust/{bp3-common,bp3,pilot,production}.prm benchmarks/bp3_qd_thrust/vertices.txt "$out/bp3/"
ln -s "$out/bp3-plugin/libbp3_qd.release.so" "$out/bp3/libbp3_qd.release.so"
(cd "$out/bp3" && "$exe" --validate pilot.prm && "$exe" --validate production.prm)
```
