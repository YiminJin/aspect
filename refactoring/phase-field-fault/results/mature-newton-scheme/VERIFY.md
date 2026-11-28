# Global mature-fault solver selection on the five-station dipping fault

The only mechanical input changed between the Picard and Newton runs was the top-level nonlinear solver scheme. The installed public curve supplied the same stationary five material vertices, opposite-tangent slip, nonuniform Gaussian phase, RSF age and shear loading. The test used a 4 × 4 mesh and 0.2 m normal-traction filter, with physical stress transport off. It compared Picard and Newton at 25 ms starting from the **same accepted 12.5 ms checkpoint**, by material ID and (CellId, Q3 point). It also compared the initialization and both physical steps of independent fresh runs. The inherited tolerances are 1e−10 absolute plus 1e−8 relative. The clean/retry comparisons require numerical identity.

```text
set Nonlinear solver scheme = single Advection, iterated Newton Stokes
```

```text
set Nonlinear solver scheme = single Advection, iterated Stokes
```

## Field schedule and actual solver

For each logged attempt, the probe records the ordinary `post_advection_solver` and `post_nonlinear_solver` signals. Each of the two global schemes must complete temperature and all four named compositions in order before the first mechanics iteration. The Newton residual log must start at correction zero, increase without gaps, and report the terminal correction count to the completion signal. Picard must report its Stokes-iteration residuals. The legacy no-advection inputs must have zero field completions. The probe inspects the installed box's assembled operator list for one ordinary incompressible Stokes bulk term, one plane-strain correction, one projected fault stress load and the ordinary Stokes preconditioner.

The heated control sets temperature to the ordinary FEM field method and uses the stock constant heating model. Its specific heating rate of 1250 W/kg and specific heat of 1250 J/(kg K) give a uniform exact solution T = 293 K + (1 K/s)t. Each accepted minimum, mean and maximum is checked against this physical clock. The forced-retry run solves and rejects a 25 ms interval before accepting two 12.5 ms intervals. A repeated field solve inside Newton would add another completion callback even if it overwrote its own result. Carrying rejected heating into the next attempt would change the reported temperatures.

## Operator checks

The six-direction [coupled weak form, units, signs, independent residual and perturbation sizes](../mature-newton/VERIFY.md#what-the-directional-difference-measures) apply unchanged. The test freezes accepted stress, geometry, FE phase and log-interpolated age. It reevaluates trial rock fields and slip speeds on each perturbed side. Slip feeds the Q8→DGQ2→Q3 projected load. The reverse action includes resolved normal stress and the Q1 normal traction projection and filter. The Q3 rock residual difference calls the material and `FaultStressLoad`. The analytic bulk block uses the two ordinary Stokes assemblers. The new assembler-list check verifies that the production run registers precisely those volume operators. The endpoint runs exercise the assembled production solver and its convergence and publication paths.

## Replay from the checkout

```sh
ROOT=$PWD
B=$ROOT/build-newton-scheme/local
I=$ROOT/build-newton-scheme/install
P=$ROOT/benchmarks/fixed_fault/coupled_newton
SDK=$ROOT/build-6b/release  # matching Release build SDK; or use $I/lib/cmake/Aspect
mkdir -p "$B/retry-source"
cp tests/fixed_fault.cc "$B/retry-source/"
sed 's/mature_newton_probe/fixed_fault/g' "$P/CMakeLists.txt" > "$B/retry-source/CMakeLists.txt"
for name in probe layered retry; do
  case "$name" in
    probe) source_dir="$P" ;;
    layered) source_dir="$ROOT/benchmarks/layered_moving_fault" ;;
    retry) source_dir="$B/retry-source" ;;
  esac
  cmake -S "$source_dir" -B "$B/$name" -DAspect_DIR="$SDK"
  cmake --build "$B/$name" -j1
done
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 DEAL_II_NUM_THREADS=1
python3 -Bu "$P/check.py" "$I" "$B/probe/libmature_newton_probe.release.so" \
  "$B/layered/liblayered_moving_fault.release.so" "$B/retry/libfixed_fault.release.so" \
  "$B/qualified" --mpiexec /opt/openmpi/5.0.6/bin/mpiexec
python3 refactoring/phase-field-fault/results/mature-newton/plot.py "$B/qualified" \
  refactoring/phase-field-fault/results/mature-newton-scheme/dipping-endpoint.png
```

## Results on the installed Release executable at cbff5ed69

| Schedule and mechanics | Field completions on each attempt | Mechanics corrections at 0, 12.5 and 25 ms |
|---|---|---|
| Single advection, mature Newton, one and two ranks | Temperature, xx, yy, xy, phase, once each | 5, 4, 3 |
| Single advection, mature Picard | Same five, once each | 38, 16, 16 |
| Legacy no advection, explicit mature Newton | Zero | 5, 4, 3 |
| Legacy no advection, default mature Picard | Zero | 38, 16, 16 |
| Heated Newton with rejected first attempt | Same five, once on each of four attempts | 5 at initialization, 4 on rejected 25 ms, 4 on retried 12.5 ms, 3 at final 25 ms |

- The two canonical schemes identified their effective global input, actual mature solver and inactive physical stress transport at startup. Only the shipped no-advection Newton spelling printed its migration message. The test saw the matching Stokes method and Newton correction count through the nonlinear completion signal. Each legacy input reproduced all checked fields exactly at the three clocks.
- From the same 12.5 ms checkpoint, Newton and Picard at 25 ms had maximum absolute differences of 5.93e−15 m/s in speed, 7.37e−17 m in accumulated slip, 6.57e−14 s in age, 7.55e−15 Pa in raw/filtered/shear traction, 9.55e−15 Pa in deviatoric stress, 6.51e−15 m/s in bulk velocity and 4.24e−15 Pa in pressure. The integrated work difference was 7.31e−17 J/m. The one- and two-rank field comparisons passed at all three accepted clocks. Rejection and retry gave numerically identical native fields, material histories and tractions on the accepted steps, in both the static and heated cases.
- With the heating term enabled the ordinary temperature solve ran once on each attempt. The accepted minimum, average and maximum in both trajectories were all 293.000000, 293.012500 and 293.025000 K at the three clocks. Injecting a second temperature completion into one attempt's scratch log failed the schedule check. Replacing 293.0125 K by 293.025 K at the first physical endpoint failed the analytic temperature check.
- The pressure-only derivative vanished exactly for prescribed adiabatic compression. On the resolved-compression run, 466 and 497 Q8 samples on the two owners contributed to the section residual. Normal smoothing changed a sampled compression by up to 0.270603 Pa. With the off-balance section residual at 0.121841 Pa m, the mixed-direction errors at h=0.0001 were 1.71e−13 Pa m (momentum), 1.19e−12 Pa m (scaled continuity) and 3.27e−12 Pa m (section force). All twelve rows of the two-rank actions CSV matched the [previous measured table](../mature-newton/actions-two-ranks.csv) byte for byte. The floor-release trajectory reproduced the three previously observed releases at IDs 3, 4 and 2.
- The two conflicting global/legacy pairs stopped at the named parameter paths. Interior geometry and physical stress advection each stopped at their respective capability checks. All four diagnostics preceded any accepted label output.

![Shared-parent dipping endpoint and distributed action errors](dipping-endpoint.png)

**Figure.** Accepted positive slip speeds by material vertex at 25 ms from one shared 12.5 ms parent, and the corresponding two-rank relative Jacobian errors of the independent fixed-parent directional probes. The plot regenerated from the new selectors has the same SHA-256 as the reviewed no-advection figure, `6b27eec72087801d91fb4e4cb0ff8d047607370e5b0ee03a173789d7483308d8`.

```sh
cmp "$B/qualified/jacobian-2/output/coupled-actions.csv" \
    refactoring/phase-field-fault/results/mature-newton/actions-two-ranks.csv
cmp refactoring/phase-field-fault/results/mature-newton-scheme/dipping-endpoint.png \
    refactoring/phase-field-fault/results/mature-newton/coupled-newton.png
```
