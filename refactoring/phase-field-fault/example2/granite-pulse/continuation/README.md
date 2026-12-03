# Granite continuation from accepted step 1559

Starting revision f30006384. On two local MPI ranks with one numerical thread each, stage1 starts from a fresh copy of saved generation 02 after step 1559. It requests 100.10 ms and a terminal checkpoint. The sole changed effective parameter relative to the previous production run is End time. The 738-cell mesh, distributed Krylov solve, safeguarded Newton friction and slip/age limits are inherited intact.

The measurement executable is the existing repaired Release build with the private strip-36 recorder. Its solver source differs from the repaired source only by the include immediately following final residual assembly. It records the returned phase row and native point terms for both cells bracketing the seed centreline on strip 36. Pair a record with its accepted strip and phase files. A rejected trial has no new accepted physical clock. The earlier ordinary-executable outputs establish the numerical control. The input preparer checks the SHA-256 values of both executable builds and the compact output plugin.

Run from the worktree root in a fresh destination, using two terminals. The existing run uses the paths below. The preparer refuses to overwrite an existing segment. ASPECT and Open MPI write separate standard output and error streams; the launcher exit code appears only after mpiexec returns. Stage1, the taper replay and stage2 have separate launcher files.

```sh
D=refactoring/phase-field-fault/example2/granite-pulse/continuation
W=build-granite-pulse-front
python3 "$D/prepare.py" stage1
bash "$D/launch.sh" "$W/stage1"
```

```sh
D=refactoring/phase-field-fault/example2/granite-pulse/continuation
W=build-granite-pulse-front
OPENBLAS_NUM_THREADS=1 python3 -u "$D/monitor.py" >"$W/monitor.stdout" 2>"$W/monitor.stderr"
```

The monitor records the first accepted endpoint at or beyond 100 ms. It measures the first 100 **new** intervals using the completion times of accepted strip/phase files from 1562 to 1662. The wall clock therefore includes rejected proposals and checkpoint writes, and excludes the three replayed intervals. An estimate for another machine assumes its time per accepted step and the evolving physical step sizes match these measurements.

Between segments, the monitor replays steps 1432–1437 from a copy of checkpoint 1431, verifies the strip outputs and both phase shards against the saved production frames, and recovers the phase balance when strip 32 first crossed 1 mm/s. No two of these MPI jobs run concurrently. The 100.10 ms checkpoint remains in stage1 if a further segment is warranted. The bounded stage2 target is 100.30 ms. Its automatic decision records the rightmost active and furthest crossed station, elapsed time since crossing, the previous station-to-station time and whether the next station's speed is increasing. An edge that has advanced from the previous run, is still active and is within two previous transit times of a crossing with a rising tipward neighbor supports continuation. At strip 35 the next strip may still be unformed. A marginal or ambiguous decision should be read with the actual arrivals and tip loading.

To measure any fully published step, substitute its integer step for `1562`:

```sh
D=refactoring/phase-field-fault/example2/granite-pulse/continuation
W=build-granite-pulse-front
export OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR=/tmp/granite-front-plot
python3 "$D/measure.py" --through 1562 --dest "$W/replay-report"
python3 "$D/plot.py" "$W/replay-report"
```

The crossing table uses absolute midpoint slip rate and retains its sign and both bracketing clocks. Strip 32 is the first full material strip in the taper, from x = 1.0 to 1.03125 m. The history distinguishes the fastest strip from the rightmost active station at 1 and 10 mm/s. The two seed-connected phase contours are endpoint quantities measured relative to the initialized FE field. Their coordinates can be reused while the full tip-side Bernstein patches and a connected witness attaining the global bound remain unchanged. For every returned step we record the strongest strip-36 mechanical load and least net phase resistance in J/m. The event table checks the point law and independently integrates the Bernstein loads on the actual two cells at taper/strip-35 arrivals and around the largest measured drive and smallest net resistance. If a maximum occurs in the final frame only its incoming side is observed.

Figure caption. First arrivals and the currently active tipward edge at each slip-speed threshold are shown against the fastest strip. The lower panels measure displacement from the initialized seed contours and compare the returned mechanical drive with fracture cost on the most favorable strip-36 test row.
