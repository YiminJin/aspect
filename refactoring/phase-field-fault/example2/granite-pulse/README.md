# Granite pulse from the accepted step-207 checkpoint

The [report on the saved run](REPORT.md) covers all accepted frames through step 1562, with the [pulse figure](results/pulse.png) and [phase-driving measurements](results/tip-balance.csv).

The ordinary Release executable resumed the 48-strip, 738-cell steady-drive granite case on two MPI ranks, one thread per rank. The saved parent is the accepted step at 99.8193623411 ms. Its metadata contains the next proposed clock. Reading the clock from the strip output avoids treating a rejected proposal as a measurement.

## One-step overlap

The repaired executable rejected the saved 1.83085304018 µs proposal on strip 19. The next trial accepted 0.915426520090 µs at exactly 99.8202777676586 ms. Against the archived Newton replay, all 48 IDs, formation flags, angles, accumulated slips and the clock were identical. The maximum absolute differences in signed rate and age were 4.77049e−17 m/s and 1.73472e−18 s. The full Bernstein phase exports of both owners were byte-identical. The ordinary repaired executable was used for the scientific trajectory. No solver thresholds were changed.

The initial archive SHA-256 is `680fcfdfccc3606fba128ca4fa7542f9f3b5242cab67e4fb54fe1dc09be2dc4b`. Production executable `build-6b/release/aspect-release` SHA-256 is `ad534121667ed0721c01783dfe55c523ebf20987f9f6973a21a1b4054d7a1a88` (continuity repair db0e53d93, worktree f30006384). The eight-column compact plugin used here is `build-granite-continuity/matrix/observer/libgranite_history.release.so`, SHA-256 `eadb9bcc9116c32d189227eb8fb4b8e37b95d7b5e03cf8a5a74e01db5e00c159`. The repaired path retains its 8e−13 true-residual tolerance. The retained comparison frames come from `build-growing-friction/granite/accelerating-newton/output`; the previous one-step restart also reproduced that step-208 reference. The small replay-reference archive also contains the time-zero seed from the original newton-1250 run, for contour displacements measured from the seed itself.

## What the phase balance measures

The returned coupled midpoint solve calls `MidpointSystem::assemble_stage` on the final prospective planes. At a native point, `CohesiveMaxwell::response` computes the damage drive from the shear predictor, the transported parent and the signed resistance of its strip. The intact limit on the tested cells is Y = m(τtn − f)²/(2G) in Pa. During the replay we record the **midpoint**, not an extrapolated endpoint estimate. The point is intact, so its zero-rate strip has zero signed RSF resistance. The phase still pays the AT1 fracture cost.

For each local DGQ2 Bernstein test Nᵢ, the physical derivative for increasing its coefficient is

    Rᵢ = Kf ∫ Nᵢ dA + Kf (H b)ᵢ − ∫ Nᵢ Y dA     [J/m].

Here Kf = Gc/(cw ℓ) = 60,000 Pa, H is the mapped gradient and symmetric interior-penalty face matrix, and b is the returned stage. ASPECT sums the residual on each owning rank and checks the projected obstacle at this stage. A positive Rᵢ at the lower bound resists further damage. The accepted phase and cumulative slip are endpoints; each published strip speed is the signed rate at the preceding interval’s midpoint.

The read-only recorder is relinked separately. It exports the 72 native points and 18 phase rows of the two cells sharing the seed centerline in strip 36, x = 1.125–1.15625 m, y = 0.34375–0.40625 m. The script checks the one-step replay against the ordinary accepted fields. It independently evaluates the intact point law and all nine tensor-product Bernstein loads in physical coordinates, checks the per-test cost against Kf times area/9, and compares the sum of components with the solver’s actual returned residual. A transposed basis is also evaluated. This local measurement does not substitute a point threshold for the constrained FE residual. The connected contours use the existing two-dimensional polynomial/face-connectivity checker, with an independent Bernstein bound on any phase ahead of x = 1.125 m.

## Replay

Run from the worktree root. Use a fresh destination and the same Release SDK for the executable and plugin. The two terminal invocations reproduce a bounded one-step replay and its continuation to the requested time. The separate watcher retains copies of completed rotating generations for the short diagnostic replays.

```sh
set -eu
root=$PWD
R=$root/refactoring/phase-field-fault/example2/granite-pulse
F=$root/refactoring/phase-field-fault/example2/friction-solvers
D=$root/build-granite-pulse-replay
B=$root/build-6b/release
export PATH=/opt/openmpi/5.0.6/bin:$PATH
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 DEAL_II_NUM_THREADS=1
mkdir -p "$D/production" "$D/reference" "$D/parent" "$D/samples"
python3 "$F/granite.py" build-observer --work "$D" --aspect-dir "$B"
tar -xzf "$R/replay-reference.tar.gz" -C "$D/reference"
tar -xzf "$F/latest-newton.tar.gz" -C "$D/production" --strip-components=1
tar -xzf "$F/latest-newton.tar.gz" -C "$D/parent" --strip-components=2
cd "$D/production"
cp "$F/granite_observed.prm" base.prm
ln -s "$D/observer" observer
cp "$R/continue.prm" to100.prm
cat >step208.prm <<'END'
include to100.prm
subsection Termination criteria
  set Termination criteria = end step
  set End step = 208
end
END
mpiexec -n 2 "$B/aspect-release" step208.prm >step208.log 2>&1
python3 "$R/check208.py" "$D/reference" output step208.log
python3 "$R/save_generations.py" "$PWD/output" "$D/saves" &
watcher=$!
mpiexec -n 2 "$B/aspect-release" to100.prm >to100.log 2>&1
touch "$D/saves/stop"
wait "$watcher"
cd "$root"
python3 "$R/build_recorder.py" "$B" "$D/recorder"
python3 "$R/sample_stage.py" "$D/production" "$D/parent" "$D/recorder/aspect-release" "$D/samples/start"
python3 "$R/sample_stage.py" "$D/production" "$D/saves/00319" "$D/recorder/aspect-release" "$D/samples/peak" --through-step 327
for parent in 00239 00271 00391 01559; do
  python3 "$R/sample_stage.py" "$D/production" "$D/saves/$parent" "$D/recorder/aspect-release" "$D/samples/from-$parent"
done
MPLCONFIGDIR=/tmp/granite-pulse-mpl python3 "$R/analyze.py" "$D/production/output" "$D/reference" "$D/samples" "$D/report"
```
