# Prescribed quarter-circle transfer

This experiment starts at midpoint commit `aead1a30118bd7b7ddfe01d39be970b971b8036d`. The initial polyline replay used the production operators at `73f1fe97d886edf6e5173d0d78312b1982ead968`. It measures local curvature in finite-width transfer at a fixed traction accuracy. Both models use the same material vertices, stress, field of normal weighting and physical sample points. The circle is inside a 2 m square and has radius 1 m. Its vertex angles are $\theta_j=(\pi/2)[j/N+0.18\sin(2\pi j/N)/(2\pi)]$. Cubic Bézier handles point along the two analytic tangents, each with length $(4R/3)\tan(\Delta\theta/4)$. Candidate feet include interior stationary points and both endpoints. Slip interpolation uses integrated arclength along the winning span. Material order runs from horizontal through 45° to vertical.

Positive slip follows the increasing tangent on the left-normal side. Set $\tau_{xx}=3$, $\tau_{yy}=-3$, $\tau_{xy}=2$, $p=10$ Pa and $V(s)=0.4+0.13s$ m/s, with $s$ in metres. The continuum oracle resolves $t\cdot\tau n$ and $p-n\cdot\tau n$ on the radial foot. The virtual tensor is $(1+0.2x+0.3y)\tau$ with coordinates in metres. The density $\chi=15[1-(r/H)^2]^2/(16H)$ across $|r|<H=0.04$ m integrates to one along the normal. Independent tensor Gauss quadrature on the circle uses $(1-r/R)\,ds\,dr$ and analytic Q1 label functions. Its signed power is −2.643760715580074 W/m. Increasing the reference order from 16 to 24 changes individual rows by at most $2.7\times10^{-15}$ N/m.

## What the native operators see

`MaterialFaultTrace::project` chooses the nearest admissible finite normal span, with closed endpoint tests and the lower span on exact distance ties. `FaultPhaseProfile::sample` supplies the projected Q1 coordinate and normalized weight. `Sample::rate` is the native forward interpolation and `Sample::add_load` the transpose. The experiment pairs the actual mature slip stress in `FaultStokesCoupling::projected_slip_stress` with the virtual tensor and calls `BulkPoint::add_balance` for its nodal rows. It keeps the first prescribed node's reaction in the power sum. The polyline supplies its constant segment frame. The cubic supplies the tangent at the projection to these same operations. Cubic projection, the prescribed handles, and trial extension live in the benchmark. Production normal-ray reconstruction, cutting cells, and fault evolution still use a polyline.

Each spacing uses 772 fixed off-centre probes and common physical quadrature for the two representations. The paired study prescribes the exact normal integral, isolating geometry error. The separate finite-profile input initializes the actual DG phase operator without extending contacts. At the internal vertex, both the native and supplied-foot polyline reject a point that the continuous band admits. Two interior native controls give positive weight. The straight tests cover both slip senses, rigid translations, end caps, shared vertices and consistently rotated stress.

At 8 spans the true point $\theta=\pi/4,r=-0.02$ m lies at (1.321248917, 0.778751083) m. The geometric foot is material ID 4. The polyline selects span 3, $\xi=1$, outside its normal fan. Its interpolated label speed is correct at 0.5021017612 m/s, while zero weight removes its physical load on row 4. The circle weight is 13.18359375 m⁻¹. The cubic gives that weight at the same material vertex. At 64 spans the missing integrated normal weight remains about 0.00982 m. Both discrete transfers can therefore agree in power even when continuum work is lost.

At four spans, replacing the local cubic frame by the first chord frame at $\theta=0.1006707888$, $r=0.017$ m gives 0.5398888994 Pa shear. The local cubic gives 1.359643867 Pa. Interpolation in raw Bézier parameter gives 0.4130655953 m/s at the same point, compared with 0.4130872035 m/s from physical arclength. These substitutions fail the independent circle checks at 0.1 Pa and $10^{-7}$ m/s respectively.

## Accuracy and decision

The sampled error budgets are 0.1 Pa in shear and compression and $10^{-4}$ m/s in speed, measured as maxima over the admitted members of the 772 fixed probes. For the entire band, require $10^{-4}$ m/s in the integrated absolute weighted transfer error divided by arc length, and 0.1% relative work error. These are pilot budgets for this manufactured stress and signed field.

| Representation | Spans | Peak shear error (Pa) | Peak speed error (m/s) | Weighted transfer error (m/s) | Absolute work error (W/m) |
|---|---:|---:|---:|---:|---:|
| Polyline | 4 | 1.54 | 9.01e−4 | 3.14e−2 | 9.58e−2 |
| Polyline | 8 | 0.758 | 4.62e−4 | 3.88e−3 | 6.02e−3 |
| Polyline | 16 | 0.377 | 2.30e−4 | 3.19e−3 | 1.32e−2 |
| Polyline | 32 | 0.185 | 1.13e−4 | 3.16e−3 | 1.57e−2 |
| Polyline | 64 | 0.0969 | 5.88e−5 | 3.15e−3 | 1.63e−2 |
| Cubic | 4 | 1.56e−5 | 8.61e−9 | 1.32e−9 | 3.71e−7 |
| Cubic | 8 | 5.95e−7 | 3.37e−10 | 4.24e−11 | 5.82e−9 |
| Cubic | 16 | 1.77e−8 | 1.09e−11 | 1.33e−12 | 9.12e−11 |

The errors table gives both geometries at all five spacings, including projection distance, foot, station, frame angle, both tractions, prescribed reaction, work and timings. The per-label table gives every independent row integral, its native value on one and two ranks and the higher-order repeat. At four polyline spans the change under quadrature doubling is 0.00346 N/m against a 0.197 N/m maximum geometry error. At 64 spans these values are $2.4\times10^{-9}$ and $9.6\times10^{-4}$ N/m. At high cubic resolutions both the circle and native integrals approach floating-point precision.

At the same sampled traction and speed budgets the coarsest passing cases among these five spacings were 64 polyline spans and four cubic spans. Their median projection costs were 0.196 and 0.681 µs per point, respectively. Including phase sampling, forward stress, rate and transpose load gave 0.318 and 0.875 µs per point. These timings compare in-memory operations on one pinned core. They exclude construction, output and MPI reduction. The fastest pointwise-admissible polyline still falls outside the full-band transfer budget.

Across all five spacings the maximum discrepancy between native bulk and nodal power was $2.67\times10^{-15}$ W/m, including the prescribed reaction. One and two ranks agreed on all 258 individual nodal loads to $1.56\times10^{-15}$ N/m. The separately initialized FE phase sample agreed exactly across the two partitions.

For a prescribed smooth trace with supplied tangents, the four-span cubic meets all four budgets. The 64-span polyline meets the pointwise budgets on its admitted support and misses the full-band budgets. The omitted vertex material persists as the polyline is refined at fixed physical width. This experiment does not supply a physical error budget for a regional model or measure tangent accuracy from a diffuse phase field. An advancing tip may provide just one new direction. The append/discard/accept experiment preserves old IDs, arc stations, attached slip, age and old projections outside the extension support. Use the existing strip solve as the reference until a turning-tip test also covers tangent inference, rejection/restart and work across a turn through vertical. Selecting section-constant or nodal Q1 growing slip remains a separate comparison.

![Errors in resolved shear and individual nodal load against physical resolution, and shear error against sampling cost](curve-cost.png)

The left and centre panels use the largest material interval in metres. The right panel gives median single-thread cost of one in-memory sample. Numbers next to points give span counts. Timing excludes mesh preparation, file output and MPI reduction.

## Replay

The integrated Release executable has SHA-256 `0bb6ee1d1b7d9d0da2de33fb32935b0cb1ebb229e1bb7afe496954e00662d3c4` and the plugin `fccd75d970f072cc22cf488b523ca7adb80c66a3f23c13efa2f80bd756d14ff8`. Its 82 unit tests and the four mature midpoint Newton/Picard patch comparisons also passed. Use the ordinary executable configured against this worktree. The following commands reproduce the independent integral table, individual loads and figure from fresh run directories. The two-rank observation uses process-owned mesh cells. Each process uses one computational thread. For the recorded timings the serial launcher was pinned to physical CPU 12 on an Intel Core Ultra 7 165H.

```sh
sdk="$PWD/build-maxwell-curve/release"
pilot=benchmarks/fixed_fault/curved_trace
out="$PWD/build-curve-replay"
cmake -S "$pilot" -B "$out/plugin" -DAspect_DIR="$sdk" -DCMAKE_BUILD_TYPE=Release
cmake --build "$out/plugin" -j2
plugin="$out/plugin/libcurved_trace.release.so"
exe="$sdk/aspect-release"
mpi=/opt/openmpi/5.0.6/bin/mpiexec
taskset -c 12 python3 -B "$pilot/run.py" "$exe" "$plugin" "$out/serial"
python3 -B "$pilot/run.py" "$exe" "$plugin" "$out/two" --ranks 2 --mpiexec "$mpi" --repeats 1
python3 -B "$pilot/run.py" "$exe" "$plugin" "$out/high" --quadrature 16 --repeats 1
python3 -B "$pilot/run.py" "$exe" "$plugin" "$out/finite" --finite-profile
python3 -B "$pilot/run.py" "$exe" "$plugin" "$out/finite-two" --finite-profile --ranks 2 --mpiexec "$mpi"
python3 -B "$pilot/check.py" "$out/serial" "$out/two" "$out/high" "$out/report"
```
