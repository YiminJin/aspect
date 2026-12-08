# One slip increment for growing momentum and history

Numerical commit `201f3c6c236e` starts from `bd307f92ec0674c79a03abd4b414a6a1266679a7`. The first failing equation is the signed **material-point** shear rate at zero applied shear, on a fully mobile horizontal plane with incoming recoverable shear 0.03. The independent reference is exactly zero. The baseline Release build returns −3.4694469519536142e−18 s⁻¹. Adding either sign of a 1e−20 Pa traction remainder gives the same baseline output.

| Remainder (Pa) | Baseline slip strain | Baseline rate (s⁻¹) | Corrected slip strain | Corrected rate (s⁻¹) |
|---:|---:|---:|---:|---:|
| 0 | −1.2027416100105863e−18 | −3.4694469519536142e−18 | 0 | 0 |
| +1e−20 | −1.2027416100105863e−18 | −3.4694469519536142e−18 | +1e−20 | +1.5000000000000001e−20 |
| −1e−20 | −1.2027416100105863e−18 | −3.4694469519536142e−18 | −1e−20 | −1.5000000000000001e−20 |

The scalar reproducer in the assignment returned zero baseline slip. The table records the production binary's return values. The test uses $G=1$ Pa, $\eta=2$ Pa s, $h=1$ s, $P_{xy}=1/2$, zero incoming stress, zero bulk increment and zero resistance. It checks the slip strain and the xy stress correction exactly. The rate allowance is $10^{-15}|r|$ in this unit fixture, including exact zero at $r=0$.

## Physical row and accepted state

The simulator calls the growing midpoint step. Its stage assembly evaluates the material response with the transported parent, trial phase, fixed oriented plane, and $h=\Delta t/2$. With $B=(1+hG/\eta)^{-1}$, $a=2E_n^c:P$, predictor $T=B(\tau_n+2G\,\mathrm{dev}\,E)$ and signed strip resistance $f$, write $t=T:P-f$. The admissible phase is in $[0,1]$ up to the existing endpoint roundoff check. For $n=m\phi(1+\phi)$ and $d=(1-\phi)^2$, the two weights are $F=n/(n+d)$ and $C=d/(n+d)$.

The full stage cohesive shear is $F(t+r+GBa)/G$. Subtracting $Ba$ algebraically gives $s=(n\,t/G-dBa)/(n+d)+Fr/G$. The point law differences the two products with a common denominator, restores multiplication and division roundoff with fused multiply-adds, then applies $r$. If the unnormalized difference overflows, the normalized weights give the finite-scale difference. This also keeps $C$ available for the cohesive reaction when $F$ rounds to one.

* **Momentum.** Stress is $T-2GsP$ in Pa. Each native momentum test receives $-2G\,s(P:\mathrm{dev}\,D(w))\,dA$ before constraint handling. Growing stores $hu$ and $p/G$ and divides the physical momentum residual by $G$.
* **Section and history.** The point rate is $\dot\gamma=s/(Bh)$ in s⁻¹. Each strip reduces $V=\sum_q A_q\dot\gamma_q/L$ in m/s. Recovery restores the low traction remainder of the signed section root. The candidate accumulates $2h\dot\gamma$ into signed shear and $2hV$ into strip slip. Stress and recoverable strain use twice the full stage tensor minus the transported parent. Only acceptance publishes the candidate.
* **Tangent.** At fixed parent, $h$, plane and $r$, $G\,\delta s=F(2GB\,\delta E:P-\delta f)+F'(t+r+GBa)\delta\phi$. The same $\delta s$ enters stress and rate. The centered coupled check varies strain, phase and resistance together and checks stress, slip, rate and phase driving. The unit suite retains the large-prestress test. Additional cases cover a nonbinary exact balance, a one-bit residual between two large products, near-complete damage, and large finite compliance.
* **Work.** Point friction work is $\sum_q 2h A_q f_k\dot\gamma_q$, with section counterpart $\sum_k 2h L_k f_k V_k$ in J/m. Cohesive storage uses the full endpoint tensor. A small physical increment can survive even when adding it to the total recoverable shear rounds away.

The point implementation and its normal assembly caller are:

```text
source/material_model/rheology/cohesive_maxwell.cc
include/aspect/material_model/rheology/cohesive_maxwell.h
source/simulator/solver/phase_field_fault_assembly.cc
source/simulator/solver/growing_fault_step.cc
unit_tests/material_sections.cc
```

## Positive-duration runs

The 8 × 4 growing seed accepts 5, 10 and 15 ms with each backend on one and two MPI ranks. No physical interval was rejected. The maximum incoming accepted $|A_{xy}|$ on the final interval was 1.739819e−5. All four runs took 3, 3 and 5 nonlinear iterations. The table includes plane and bulk corrections counted by the backend.

| Backend, ranks | Prescribed solves at 5 / 10 / 15 ms | Baseline factors or FGMRES iterations | Candidate factors or FGMRES iterations |
|---|---|---|---|
| Direct, 1 | 6 / 5 / 9 | 6 / 5 / 9 | 6 / 5 / 9 |
| Direct, 2 | 6 / 5 / 9 | 6 / 5 / 9 | 6 / 5 / 9 |
| Krylov, 1 | 6 / 5 / 8 | 420 / 340 / 523 | 420 / 340 / 523 |
| Krylov, 2 | 6 / 5 / 8 | 459 / 367 / 566 | 459 / 366 / 566 |

| Maximum absolute difference over matched accepted clocks | Stress (Pa) | Section speed (m/s) | Friction work (J/m) | Prescribed-wall work (J/m) |
|---|---:|---:|---:|---:|
| Candidate versus matching baseline layout | 2.97e−9 | 5.41e−16 | 1.84e−16 | 1.12e−16 |
| Each candidate layout versus candidate direct on one rank | 1.99e−9 | 3.92e−15 | 9.34e−16 | 5.42e−16 |
| Old and new Krylov, restarted from the same 5 ms parent | 3.10e−12 | 2.83e−16 | 5.56e−17 | 2.78e−17 |

The original frame checker compared native stress, cohesive strain, shear histories, section quantities, FE coefficients and the complete balance. Its native stress budget is $10^{-6}$ Pa absolute plus $10^{-7}$ relative, section speed $10^{-11}$ m/s plus $10^{-7}$ relative, and ledger work $10^{-11}$ J/m plus $10^{-6}$ relative. Maximum mechanical and projected phase residuals were 3.15e−12 and 1.02e−9 against 1e−9 and 1e−7. Independent summation from accepted signed-shear differences gave section speeds within 2.09e−17 m/s and signed work within 7.64e−17 J/m. Friction work at the three clocks was approximately 4.646e−14, 0.005102806561 and 0.01873947723 J/m.

Both two-rank executables read generation 02 from a fresh baseline writer, copied into separate output directories. The resumed intervals used 5 and 8 solves, with 367 and 566 FGMRES iterations for each binary. Candidate restart versus its own clean trajectory differed by at most 1.85e−10 Pa in native stress and 2.83e−16 m/s in strip speed.

## Bulk controls and below-resolution refusal

The original direct input and the matched direct/Krylov inputs passed the independent row comparisons on each rank layout. At the free x-momentum row at (0.1875, 0.4375) m the finite-slip mature-minus-growing residual is **+0.0056762578721 Pa m**. Mature and growing slip-load powers are 0.0282352941174 and 0.0282352941176 W/m. The mixed-shear direction redistributes the ridge point rate by up to 0.0132910779 s⁻¹ in the section-split cell. Its maximum centered momentum defect is 9.19e−13 Pa m. Omitting the one-third divergence correction first fails the free x-row at (0.0625, 0.0625) m by −0.000871459695 Pa m. The row budget remains $2\times10^{-11}(1+|R|)$ in physical units.

The original Krylov startup uses $V=10^{-30}$ m/s and nonlinear tolerance $10^{-10}$. It refused before publication on each rank layout. The first reported strip is given below. The acceptance check requires a finite defect within the native roundoff budget and strictly smaller than the magnitude of a nonzero root.

| Ranks | Baseline strip, recovered speed (m/s) | Candidate strip, recovered speed (m/s) | Candidate roundoff budget (m/s) |
|---:|---|---|---:|
| 1 | 2, −1.37507e−30 | 0, +2.34691e−30 | 9.34693e−28 |
| 2 | 0, +4.17850e−30 | 2, +2.80955e−30 | 1.15434e−27 |

Both candidate defects exceed the 1e−30 m/s relative-sign bound. The point test identifies one local cancellation. Establishing the cause of the remaining refusal would require tracing the FE iterate and cancellation across a whole strip. The matched finite-slip row controls retain the existing $10^{-22}$ m/s ordinary speed and $10^{-15}$ growing nonlinear tolerance.

### Matched assembly cost

The existing cost fixture alternates baseline/candidate order on the same 25 ms growing ridge step. It discards one warmup pair, takes five measured pairs per layout, and uses the slower rank for each assembly sample. Both binaries load the same baseline timing plugin. Entries are median milliseconds, baseline → candidate.

| Backend, ranks | Linearization | Residual | Endpoint recovery | Coupled timestep |
|---|---:|---:|---:|---:|
| Direct, 1 | 16.211 → 16.183 | 1.557 → 1.588 | 2.578 → 2.742 | 192 → 191 |
| Direct, 2 | 8.422 → 8.448 | 0.829 → 0.825 | 1.429 → 1.480 | 124 → 125 |
| Krylov, 1 | 16.987 → 16.934 | 1.668 → 1.657 | 2.672 → 2.896 | 162 → 167 |
| Krylov, 2 | 8.443 → 8.548 | 0.884 → 0.912 | 1.500 → 1.550 | 123 → 124 |

Recovery cost increased by 0.05–0.224 ms on this patch. Each binary used two direct solves or three Krylov solves. The one-rank Krylov iteration count increased from 354 to 355. Both two-rank counts were 375. These timings cover this small fixed mesh.

## Frozen transfer and recoverable storage

The prescribed speed on the 1 m horizontal fault is $V(x)=0.04(0.5+x)$ m/s with $x$ in metres. The four mature vertices carry 0.02 to 0.06 m/s. The three growing strips carry their exact means, 0.0266667, 0.04 and 0.0533333 m/s. The frozen trial pairs the actual FE momentum load change with a Q2 virtual velocity $w_x=(1+x)(z+4z|z|)$, $w_y=0$, $z=y-0.5$, in the unit-square coordinates. Its shear varies along and across the band. Mature reverse power uses the production bulk-to-section derivative before prescribed-row replacement. Growing reverse power uses the change in each signed strip reaction at fixed speed. The checker compares every reverse row with independent quadrature and the sum with the pre-constraint momentum load.

| Frozen phase | Route | Momentum power (W/m) | Section power (W/m) | Native minus continuum (W/m) |
|---|---|---:|---:|---:|
| Uniform | Mature Q1 | 0.223529411765 | 0.223529411765 | <2e−15 |
| Uniform | Growing strips | 0.222222222222 | 0.222222222222 | <2e−15 |
| Ridge | Mature Q1 | 0.0908880903852 | 0.0908880903852 | +9.81e−14 |
| Ridge | Growing strips | 0.0937071499687 | 0.0937071499687 | +8.45e−10 |

Holding the mature transverse density fixed and changing Q1 to strip averages accounts for **+0.000531509300498 W/m** of the ridge continuum difference (mature minus growing). Holding the strip means fixed and changing the transverse weight from normalized $H=m\phi(1+\phi)/(1-\phi)^2$ to normalized $F=H/(1+H)$ accounts for **−0.00335056803862 W/m**. The checker integrates these counterfactuals at orders 24 and 32 on resolved panels. The native actions retain mature whole-cell Gauss-8 and growing strip-split Gauss-6. The independent three-vertex transfer-work fixture also gives 0.494235968292736 m forward and 0.494235968292737 m reverse for its middle-hat perturbation (continuum 0.5 m).

![Prescribed trace speeds and native transverse shear densities](varying-transfer.png)

*Left, the same affine prescription represented on vertices and by strip means. Right, measured native engineering shear rate divided by the corresponding prescribed speed on the frozen ridge.*

In the ordinary formed-reduction pair, the same finite varying profile was prescribed through two 12.5 ms steps. The phase and horizontal geometry stayed fixed. The growing midpoint excess shear traction agreed with $G(2E^c:P)/H$ within 3e−10 Pa at active points. Independent endpoint integration gave 6.537716625e−5 and 2.458827702e−4 J/m of recoverable cohesive energy. Mature storage is zero by its constitutive law. Native and section friction work agree within 6e−18 J/m in this experiment. The experiment uses kinematic reactions, so this work measures signed traction times imposed slip.

**Author decision.** Sharing these operators requires choosing the mature-limit transverse distribution and deciding when a formed strip releases its stored shear energy. The measured interpolation, transverse weight and quadrature contributions identify which terms would change. The two physical formulations retain their current laws pending that decision.

## Reproduction

Run in the refactor worktree. The Release build uses GNU 12.4, deal.II 9.6.2 and Open MPI 5.0.6. Each rank used one thread. The MPI wrapper binds ranks to cores 8 and 10. The baseline executable SHA-256 is `31cef5bc3c32942b0c84c51446abd6f2a313f3b9262aeca055ffd671e61bebd9`; the checked candidate is `04a00184b5469dd90bc58dcb757d3e6486646953961be3de9116b79156d4aa7b`. The existing build directory embeds an older Git banner. These hashes identify the executed binaries. The complete runs and separate checkpoint copies are under:

```text
build-slip-consistency/handoff
```

The focused red test was run with the test added to the baseline before changing the point law. To reproduce it in a separate checkout of `bd307f92e`, apply the test diff, rebuild there, then run the same Catch filter. The final suite passed 3,487 assertions in 85 cases.

```sh
# In the baseline checkout, with the numerical commit available in the local repository
git diff bd307f92e 201f3c6c2 -- unit_tests/material_sections.cc | git apply -
cmake --build "$baseline_build" --target aspect.exe.release -j3
"$baseline_build/aspect-release" --test 'Cohesive slip and rate*' -s
```

The following commands replay the candidate using a fresh destination. The existing seed outputs in the baseline prefix's parent directory contain the matched baseline layouts. Each plugin builds with `cmake -S "$fixture" -B "$plugin_build" -DAspect_DIR="$PWD/build-maxwell-curve/release" -DCMAKE_BUILD_TYPE=Release`, followed by `cmake --build "$plugin_build" -j1`.

```sh
source build-pressure-velocity/env-bulk.sh
w="$PWD/build-slip-consistency"
base="$PWD/build-intact-maxwell/named"
exe="$w/accept/prefix/bin/aspect-release"
bulk=benchmarks/fixed_fault/bulk_stokes_patch
seed=benchmarks/growing_fault/check_linear_backends.py
report=refactoring/phase-field-fault/results/cohesive-slip
probe="$w/varying-plugin/libbulk_stokes_patch.release.so"
formed="$PWD/build-intact-maxwell/plugin-named-formed-reduction/libformed_reduction.release.so"
out=$(mktemp -d "$w/replay.XXXXXXXX")
(cd "$out" && "$exe" --test)
for backend in direct 'distributed Krylov'; do
  for np in 1 2; do
    name="seed-${backend%% *}-$np"
    python3 -B "$seed" run "$exe" "$out/$name" --solver "$backend" --steps 3 --ranks "$np" --mpiexec "$mpi"
    python3 -B "$seed" compare "$base/$name/output" "$out/$name/output"
    python3 -B "$seed" compare "$out/seed-direct-1/output" "$out/$name/output"
  done
  python3 -B "$bulk/run.py" "$exe" "$probe" "$out/matched-${backend%% *}" --mpiexec "$mpi" \
    --backend "$backend" --ridge-speed 1e-22 --growing-nonlinear-tolerance 1e-15
done
python3 -B "$report/seed_audit.py" "$out"/seed-{direct,distributed}-{1,2}
python3 -B "$report/restart.py" "$base/prefix" "$w/accept/prefix" "$out/seed-distributed-2/output" "$out/restart" --mpiexec "$mpi"
python3 -B "$bulk/run.py" "$exe" "$probe" "$out/default-direct" --mpiexec "$mpi"
for np in 1 2; do
  if python3 -B "$bulk/run.py" "$exe" "$probe" "$out/cold-$np" --backend 'distributed Krylov' --ranks "$np" --mpiexec "$mpi"; then
    echo "Unexpected acceptance of the original near-zero control" >&2
    exit 1
  fi
  rg --text -m1 -A2 'Unresolved native slip rate' "$out/cold-$np/ridge-growing-$np/log"
done
timing_probe="$PWD/build-intact-maxwell/bulk-plugin-named/libbulk_stokes_patch.release.so"
taskset -c 8 python3 -B "$bulk/cost.py" "$base/prefix/bin/aspect-release" "$timing_probe" \
  "$exe" "$timing_probe" "$out/cost" --mpiexec "$mpi" --pairs 5
python3 -B "$bulk/varying_transfer.py" "$exe" "$probe" "$formed" "$out/varying"
python3 -B benchmarks/fixed_fault/transfer_work/run.py "$exe" "$w/transfer-plugin/libtransfer_work.release.so" "$out/hat"
```
