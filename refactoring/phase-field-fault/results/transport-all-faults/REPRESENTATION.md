# From native stress to a transported DGQ2 field

At a growing endpoint the midpoint law returns one deviator at each cut-cell integration point. Acceptance projects its in-plane components into the three discontinuous biquadratic fields. The mass uses Gauss(3) on the whole cell. The right-hand side uses the native strip quadrature and its physical area weights. The mapping Jacobian is constant on each admitted Cartesian cell. Subtracting the first tensor sample before projection preserves uniform prestress exactly. Native stress samples on the accepted mesh are evaluations of the resulting polynomial, with zz = −(xx + yy). On refinement the DG field transfers through ASPECT's solution transfer. New point locations sample the prolonged polynomial. The native strain, signed shear and absolute shear use the existing strip-preserving history transfer.

The 5 ms remesh parent separates representation error from advection. It starts with zero deviatoric stress and zero accepted rock velocity. The pre-transport direct reference and current direct calculation give identical wall work of 0.010198256164423594 J/m at 5 ms. A physical-area weighted least-squares fit of the old endpoint samples in a Legendre basis predicts the new samples to 1.55e−13 Pa on two ranks. At this clock the strip-14 angle split previously observed between the two linear backends does not enter the comparison. Both sides used direct factorization.

| 5 ms fixture | Largest cut-cell component change (Pa) | RMS tensor change over domain (Pa) | Maximum Q2 moment defect (Pa m²) |
|---|---:|---:|---:|
| 9-strip seed | 5.51302e−7 | 3.99257e−8 | 7.67e−17 |
| Loaded 18-strip remesh parent | 2.39262 | 0.427507 | 8.37e−16 |

The largest 18-strip difference occurs in shear at CellId `25_0:`, native point 182 in strip 13. The unprojected law returns 112.9488366 Pa and the DG polynomial returns 110.5562168 Pa. The independent elastic energy difference is −9.13809159777e−8 J/m. The accepted ledger records −9.13809159783e−8 J/m of projection energy and zero transport energy. At 10 ms the separate transport and projection columns are −2.66940027e−7 and −7.77261220e−6 J/m, respectively. The physical midpoint wall work is 0.0304710290995 J/m; the old native-only calculation gives 0.0304712490860 J/m.

At 5 ms all 18 signed rates on the loaded remesh match the transport-off direct result exactly. Both direct trajectories select −0.49047549772989707 rad on strip 14. The older Krylov angle was −0.49047534117701597 rad. At 10 ms the largest current-minus-old direct rate change is −3.66764e−6 m/s on strip 13 (0.00197018371 to 0.00196651607 m/s). At 15 ms strip 13 differs by +3.97037e−4 m/s. These later trajectories include stress transport, DG endpoint representation and mechanical feedback on phase and rates. The recorded changes in the two energy columns isolate the respective operators on the current trajectory.

The midpoint shear strain is restricted to a one-dimensional crack mode on a formed, damaged section. Write its plane tensor as P = sym(t ⊗ n), so P:P = 1/2. The spatial update carries a projection of native strain through the same stage and halo as stress. At the receiving point it adds 2(ΔA:P)P to the native parent strain. Here ΔA is the DG-resolved transported increment, and the restricted increment is zero on an intact or unformed point. This keeps the unresolved native residual and gives exact identity when the spatial update has zero travel. It also distinguishes spatial transport from an objective change of frame; the growing law has no spin update. The unconditional Cartesian-strain experiment reached the accepted 5 ms remesh but the 10 ms preparation delivered strain norm 8.0840414592e−11 into a point at phase zero, where finite cohesive storage requires zero strain. The compact nine-strip case showed the same incompatibility at 3.8363069264e−17. The final two-rank reconstruction gives maximum discarded increment norms of 1.04212e−9 and 1.63163e−8 over all points and all components at the 10 and 15 ms preparations of the remesh case.

The new 32-to-77 cell refinement moved 12 cells between ranks. Restriction of the accepted phase differs by at most 7.29e−16. Across parent/child cut-cell quadratures, the largest zeroth or first stress moment discrepancy was 3.11e−15 in the reported SI units. Independent interpolation from the parent biquadratic stress predicted all descendant stresses within 2.99e−13 Pa. A parent-cell constant would miss by 9.79 Pa. The companion strain reconstruction error was below 1.78e−20. The energy change across mesh replacement alone was 1.73 J/m in the discrete fracture term, explained by independent jump integration to 2.6e−14 J/m.

Use the original installed two-rank comparison outputs as the native-only reference. The following commands run from the pf-rsf root. Use a fresh destination for each new lifecycle run.

```sh
W=$PWD/build-fault-parcel
R=refactoring/phase-field-fault/results/transport-all-faults
I=$W/install/bin/aspect-release
P=$W/plugins/growing/libgrowing_fault_checks.release.so
MPI=/opt/openmpi/5.0.6/bin/mpiexec
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 DEAL_II_NUM_THREADS=1
python3 "$R/lifecycle.py" "$I" "$P" "$W/final-remesh" --remesh --ranks 2 --mpiexec "$MPI"
python3 benchmarks/granite_fault_growth/check_remesh_history.py "$W/final-remesh/clean/output" --ranks 2
python3 "$R/check_projection.py" build-growing-krylov/verified/remesh-direct/output --candidate "$W/final-remesh/clean/output"
python3 "$R/check_projection.py" build-growing-krylov/verified/direct-r1/output
```

The same two-rank compact remesh run accepted 5, 10 and 15 ms. Two deliberately discarded solves from the 5 ms parent left every accepted field and native record intact. Same-version continuation from generation 02 reproduced both subsequent frames. The comparison used 1e−12 absolute and relative tolerances for every keyed field, native point, section and ledger column. Log counts were 3 tensor transports in the clean run, 5 with the rejected attempts, and 2 on restart.

An independent uniformly damaged control uses positive phase 0.2, a through-going horizontal seed and an external linear dashpot, carrying xx, yy and xy under nonzero wall translation and differential shear. It accepted the same three clocks on one and two ranks through clean, rejected and restarted trajectories. Its 15 ms maximum absolute native Axy was 1.8839631662e−4. Across all accepted clocks and MPI layouts the largest xy stress, zz stress and signed section rate differences were 4.32e−12 Pa, 2.71e−11 Pa and 5.00e−16 m/s. The transport and projection contributions to the ledger differed by at most 3.67e−19 and 8.45e−19 J/m.

```sh
python3 "$R/lifecycle.py" "$I" "$P" "$W/final-positive-serial" --positive --ranks 1
python3 "$R/lifecycle.py" "$I" "$P" "$W/final-positive-mpi" --positive --ranks 2 --mpiexec "$MPI"
python3 benchmarks/growing_fault/check_midpoint_solvers.py compare "$W/final-positive-serial/clean/output" "$W/final-positive-mpi/clean/output"
```

Using the unprojected old 18-strip native table as the candidate deliberately fails the projection check. In the first failing cell it rejects 540 of 720 stress entries, with a maximum absolute difference of 0.83537 Pa there. The matching projected candidate passes the same 1e−6 Pa absolute and 1e−7 relative tolerances.

```sh
O=build-growing-krylov/verified/remesh-direct/output
python3 "$R/check_projection.py" "$O" --candidate "$O"
```

On the final Release build, start the automatic switching experiment with 128 cells, transfer its loaded endpoint onto 308 cells and run the ordinary solver on the new partition. The independent comparison of the original and prolonged DG stresses gives a maximum error of 8.25e−13 Pa across the 52 migrating cells and other descendants. The corresponding constant-cell control misses by 5.67 Pa. The same checker also passes on the archived native-only run, where it uses that writer's piecewise affine stress contract.

```sh
python3 "$R/lifecycle.py" "$I" "$P" "$W/release-switch" --switch --remesh --clean-only --ranks 2 --mpiexec "$MPI"
python3 benchmarks/granite_fault_growth/check_remesh_history.py "$W/release-switch/clean/output" --ranks 2
python3 benchmarks/granite_fault_growth/check_remesh_history.py build-growing-krylov/verified/remesh-direct/output --ranks 2
```

The final two-rank job accepted 5 ms with 2,445 bordered unknowns and direct factorization, then 10 ms with 5,797 and the distributed correction. The latter used 132,499 FGMRES iterations over 638 active-set passes including continuity. The converged scaled mechanical and phase measures were 6.21e−11 and 5.41e−8. There were two tensor transports, one for each attempted interval. ASPECT reported 221 s elapsed with other local checks sharing the workstation.

A pre-transport checkpoint made with the one-field 18-strip input is distinguishable from the new mixed DoF layout. The same installed executable refused generation 02 at the field-count check and instructed the user to start the native-only growing case fresh with three transported DG stress fields. To repeat against the retained native-only writer's checkpoint:

```sh
mkdir -p "$W/legacy-replay/output/restart"
cp -a build-growing-krylov/verified/remesh-direct/output/restart/02 "$W/legacy-replay/output/restart/"
cp "$W/final-remesh/clean/input.prm" "$W/legacy-replay/input.prm"
cat >> "$W/legacy-replay/input.prm" <<END
set Output directory = $W/legacy-replay/output
set Resume computation = true
subsection Checkpointing
  set Resume checkpoint = 2
end
END
"$I" "$W/legacy-replay/input.prm"
```
