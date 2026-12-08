# Strict mature startup and ordinary ASPECT controls

The coarse mature startup uses two 1 m squares, constant 5 Pa adiabatic compression and a sign-changing manufactured velocity prescribed on all four box walls. At time zero the mature material can initialize rates with its finite Maxwell bootstrap interval. The ASPECT physical step duration is zero. The two rate unknowns and the assembled Stokes fields must converge together before initialization can publish an endpoint.

The strict Newton run on commit 2 took 42 accepted corrections. At correction 42, the scaled free bulk equation $b(V)-A x$ had norm $0.0034490490231123116$ against $1.9047619047619046\times10^{-12}$. The maximum normalized free section imbalance was $0.0018110446562238263$ against $10^{-12}$. The full Newton trial reduced the section imbalance and increased the bulk residual sufficiently to fail the inclusive mature Armijo test. The 24 subsequent halvings also exceeded their limits. With $M$ the larger of the two residual-to-tolerance ratios, the independently checked inequality for accepting a trial was $M_{trial}\le(1-10^{-4}\alpha)M_{base}$.

| Last search trial | Bulk residual | Section imbalance | Trial merit | Largest allowed merit |
| --- | ---: | ---: | ---: | ---: |
| $\alpha=1$ | 168.02469520389047 | 1.2253825075029154e-6 | 8.82129649820425e13 | 1.810863551758204e9 |
| $\alpha=2^{-24}$ | 0.0034502209351605401 | 0.0018110445490916018 | 1.8113659909592836e9 | 1.8110446562130318e9 |

GDB traces native assembly, the installed two-rate vector, the four doubles passed to the merit function and calls to the mature material publication operator. The final failed trial left temporary rates $(7.5930866412312055,9.8809420729411794)$ m/s. Failure recovery reinstated the retained pair $(7.593086655468694,9.8809420563268713)$ m/s and its Stokes load. The counter included this final assembly. The historical pre-shared-driver executable made 596 assemblies, whereas the preserved commit 2 makes 597. The separate commit 2 versus commit 3 and commit 2 versus commit 4 traces matched at every one of the 597 installed rate pairs, 597 assemblies, 43 retained Newton records and 681 full-precision pairs of physical residuals and stopping targets. All three executables made zero native endpoint publication calls and produced no statistics, labels or mixed-wall samples at this failed start.

The ordinary single-advection Newton case has manufactured physical velocity $(\cos y,\sin x+xy)$, divergence $x$, and pressure $-2\eta(x-1)/3$. It uses the release prescribed-dilation material and GMG. Commit 2 used 23 expensive GMG iterations on 64 cells and 25 on 256 cells. The measured velocity/pressure $L^2$ errors were $1.794305\times10^{-4}$ / $8.789928\times10^{-5}$ on the first grid and $2.245432\times10^{-5}$ / $5.910085\times10^{-6}$ on the refined grid. Commit 4 matched both complete VTU mesh/field payloads exactly after excluding the writer’s wall-clock comment. Its ordinary Newton histories, including the initial norms and residual reductions on both grids, also matched exactly. The run used the stock single-advection, iterated Newton Stokes entry.

The final Release executable passed all 3,459 unit assertions in 83 cases. The six scoped CTests and the release prescribed-dilation single-advection Newton test passed, 7/7. The CTest executable matched the final pin byte for byte. The single-worker CTest run took 68.02 seconds.

## Reproduction

The following replay starts from the final worktree and its configured release and integration-test builds. It rebuilds a separate pair of benchmark libraries for each executable. The baseline compiler searches the headers archived from commit 2 first. The candidate libraries use the candidate checkout. This matters for the parcel probe because it calls the fault material and history interfaces directly. The GDB observer uses the GNU/Linux x86-64 calling convention and a Release executable with its ordinary symbol table. All comparisons use one MPI rank and one thread, with the synthetic mature starts pinned to the same CPU. Supply a fresh destination.

```sh
work=$PWD/build-fault-timing/strict-startup
pin=$PWD/build-fault-timing
sdk=$PWD/build-maxwell-curve
checks=$PWD/refactoring/phase-field-fault/results
export OMPI_MCA_accelerator=null
taskset -c 12 "$checks/fault-timing-publication/replay-controls.sh" \
    "$pin/fix2/prefix/bin/aspect-release" "$pin/publication4/prefix/bin/aspect-release" \
    "$sdk/release" "$sdk/retry" "$work/final"
```

The earlier historical baseline and optional commit 3 trace were also replayed. The second command uses a separately compiled parcel module from the commit 3 sources and headers. Both traces matched their expected event counts.

```sh
taskset -c 12 "$checks/shared-fault-newton/trace-mature-failure.sh" \
    "$PWD/build-shared-fault-newton/baseline/aspect-release" "$pin/original/bin/aspect-release" \
    "$sdk/parcel-probe/libparcel_probe.release.so" "$work/historical"
taskset -c 12 "$checks/shared-fault-newton/trace-mature-failure.sh" \
    "$pin/fix2/prefix/bin/aspect-release" "$pin/entry3/prefix/bin/aspect-release" \
    "$work/c2/parcel/libparcel_probe.release.so" "$work/fix2-entry3" unchanged \
    "$work/c3/parcel/libparcel_probe.release.so"
```
