# Stage 20B.2 · Hold Stage 20C

**A single extra time point changes a permission decision.** From the same
accepted A397 checkpoint at 43.625 µs, insert 43.6875 µs. At the 43.75 µs
target ASPECT then has 192 live stations instead of 176. The independent
coupled FE calculation reproduces the switch. Refining this one interval
with uniform and shifted grids places permission about 10.79 ns before the
target. The original 125 ns interval placed it 66.93 ps after. The effect
survives independent refinement by a wide margin.

This is a real difference in damage history and eligibility. At the
target, slip on the extra stations is still below \(3\,10^{-38}\) m.
**Integrated growth is robust for the markers and duration tested.**
The increased number of permitted stations does not by itself count as
a passage. Neither tip reaches the connected 2.75ℓ criterion by 44 µs.
The 2.25ℓ and 2.50ℓ passages persist on all three time schedules.

## Four verdicts

| Question | Finding |
|---|---|
| Physical equations | Both full ASPECT histories pass the stage, event, reaction and energy checks through 44 µs. A ran cleanly. D resumed from validated step 1306, reproduced 1307 exactly and finished with 1,569 accepted intervals, seven grants and no automatic cuts. |
| Independent agreement | The tighter independent searches resolve all 14 historical 1 Pa exceptions on the new A comparison. A and D pass on every shared clock. **Strict verification still fails** on four additional replays of three distinct states. Row 4140 has a positive native lower-bound reaction and a negative independently reconstructed one. The discrepancy is about 1.85 × 10⁻¹⁵ in normalized units. |
| Local time resolution | Inadequate near both entries. The signed resistance oscillates by up to 1.34 MPa under a two-piece outgoing test. Refining the incoming interval changes the next permission. These effects are much larger than the uncertainty in locating a zero. |
| Propagation | Both tips pass 2.50ℓ and remain short of 2.75ℓ through 44 µs. Fixed 2.50ℓ slip changes by +0.00657% from A to D versus +8.09% with mesh refinement from A to C. The passage result is limited to these markers, times and meshes. |

The portable evidence check passes and reports all four exceptions. The
strict command returns 1. Both check the same data, including 67 independent
windows and 14 ASPECT windows. The original 20B strict check still returns
1 with its original 14 failures. None of the tests or thresholds has been
relaxed. The six previously reported CTest differences are tracked separately
in the verification report. The production suites were not rerun.

## Morning review order

1. Read the first two sections of the verification report for the
   counterexample and the separate issue with numerical signs close to zero.
2. Compare the two local-window figures, then the growth figure. All three
   tests start from actual accepted physical histories. No field or
   permission is prescribed from the other solver.
3. The methods note gives the equations, units, clocks, obstacles,
   inventory derivative and an exact polynomial check of the disputed
   rows. The run note gives reproduction, cold restart and checksums.

### What is causing the sensitivity

The midpoint history update is weakly damping for a stiff section.
At 231 the local derivative of endpoint slip inventory with respect to
incoming inventory is −0.9724 with midpoint input frozen. At 64 in the
second window it is −0.9847. The coupled two-piece perturbation at 231
changes inventory by +29.0, −26.9 and +25.1 pm at the first three common
targets. A small compliance amplifies the difference. The actual resistance
changes by −0.846, +0.722 and −0.476 MPa. The endpoint inversion and
the midpoint history rate are distinct observables.

The effect enters the phase equation through the **squared spring shear
stress**. At the last entry the altered neighbor phase reaches the
unformed rows through the penalty and consistency terms on the shared
face. At the 43.75 µs proposal the normalized minimum changes from
+0.001016 to −0.001574. The change in the mechanical term of that
unformed cell alone is only about \(4\,10^{-8}\).

The fixed-grant test isolates sensitivity after entry. The preceding-step
test exposes sensitivity **before** entry. The experiments do not show
that the act of granting permission injects a large traction, or that a
particular young station by itself caused front motion. Tighter clock
localization alone cannot repair the integration error.

### Smallest next test

Use the saved A397 parent in a test-only step-doubling experiment.
Compare one fully coupled trial and two half trials from that immutable
state, with the existing positive-pair, projection and entry rules
on each path. Compare the eligibility set and signs at the common target,
then the phase change and normalized reactions in the neighboring active
and unformed cells. If the decisions differ, discard both histories and
halve from the same parent. Measure the accepted timing and extra solves
against the two finest shifted and uniform partitions. Repeat in the first
window to check decay after a grant. Check both existing and newly live
stations. An estimator applied only to the first post-grant step would
miss the A397 case. Determine a useful physical accuracy target and the
cost of this control before adopting any production step-selection rule.
Keep an independent exact-moment sign check on the final low.
No model change or new integration method is adopted here.

## Scope and code to inspect

Review base and actual starting HEAD were both
`e7e2912c83d5fa72cbdfc3e6da2e585ca234dcb2` on
`experiment/nodal-cohesive-friction`. The 194 pre-existing untracked paths
are outside this change. All local changes are confined to this results
directory. The executable, finite seed plugin, equations, tolerances and
reference outputs are unchanged. The scope ends before 20C.

The ordinary Simulator time-step manager takes the minimum of the finite
seed loading model and, in local replays only, an additional model holding
an ordered list of times. The test model requests a repeat if an already
scheduled proposal spans the first inserted time. The stationary growth
solver owns the two equilibria, signed margins and entry search. The
material owns accepted history, pending permission and the v2 checkpoint.
The simulator owns retries and acceptance. The cap has no access to
constitutive state. No production type exists for this experiment.

The normal application path, the test-only cap, independent FE history,
reconstruction and row checks are in the following files.

~~~text
include/aspect/material_model/phase_field_fault/stationary_growth.h
source/simulator/solver/stationary_growth.cc
source/material_model/phase_field_fault/stationary_growth.cc
source/phase_field/fracture_rows.cc
refactoring/phase-field-fault/results/aspect-endpoint-resolution/partition.cc
refactoring/phase-field-fault/results/aspect-endpoint-resolution/integrate.py
refactoring/phase-field-fault/results/aspect-endpoint-resolution/qualification.py
refactoring/phase-field-fault/results/aspect-endpoint-resolution/permission.py
refactoring/phase-field-fault/results/aspect-endpoint-resolution/polynomial.py
~~~

### Figures

1. **Permission.** The bars show the minimum normalized reaction on the
   unformed proposal. Open circles mark ASPECT. The time offsets in ns
   are measured from 43.75 µs. Negative offsets mean earlier permission.
2. **First window.** At station 231, compare endpoint resistance in MPa
   and speed in mm/s against subdivision of the outgoing step. Open
   circles on the resistance traces mark native ASPECT restarts.
3. **Second window.** The same quantities at station 64 show the reversed
   sign of the first response. In both windows the lower panels separate
   contributions to the change in resistance and show the largest absolute
   phase difference over common targets.
4. **Growth.** Solid and dashed curves show right-tip advance and transverse
   half-width in ℓ. The other panels show the accumulated absolute defect
   in J/m, final slip in µm and passage brackets in µs. The left tip has
   the same passage brackets. Grey diamonds show the separate mesh test.

~~~text
refactoring/phase-field-fault/results/aspect-endpoint-resolution/permission.png
refactoring/phase-field-fault/results/aspect-endpoint-resolution/window-351.png
refactoring/phase-field-fault/results/aspect-endpoint-resolution/window-399.png
refactoring/phase-field-fault/results/aspect-endpoint-resolution/growth.png
~~~

Regenerate all four figures from the retained tables with

~~~sh
python3 refactoring/phase-field-fault/results/aspect-endpoint-resolution/figures.py
~~~

### Reading the record

The local fields tables use SI units except explicitly scaled values.
Station and row indices are zero based. The quotient tables store the
signed difference second minus first. The changes tables give a signed
value at the largest absolute discrepancy for each physical quantity.
The native and coupled subdirectories distinguish ASPECT restarts from
the independent FE windows. The schedule tables compare full histories.
The independent totals include the original prefix back to A349 or A397
so that the elapsed time is identical even when one run began before the
grant. Work columns of separate native restarts are cumulative from
preparation. The interval tests difference their ledgers from their
actual parent. Timing and attempt records separate rejected proposals,
linear direction retries and accepted positive pairs.

~~~text
refactoring/phase-field-fault/results/aspect-endpoint-resolution/VERIFICATION.md
refactoring/phase-field-fault/results/aspect-endpoint-resolution/METHOD.md
refactoring/phase-field-fault/results/aspect-endpoint-resolution/PLAN.md
refactoring/phase-field-fault/results/aspect-endpoint-resolution/RUN.md
refactoring/phase-field-fault/results/aspect-endpoint-resolution/verify.py
refactoring/phase-field-fault/results/aspect-endpoint-resolution/checksums.sha256
refactoring/phase-field-fault/results/aspect-endpoint-resolution/data/decisions.csv
refactoring/phase-field-fault/results/aspect-endpoint-resolution/data/reactions.csv
refactoring/phase-field-fault/results/aspect-endpoint-resolution/data/polynomial.csv
refactoring/phase-field-fault/results/aspect-endpoint-resolution/data/flags.csv
refactoring/phase-field-fault/results/aspect-endpoint-resolution/data/cost.csv
~~~

### Local storage

The cleanup covered 31 obsolete ignored Stage 16–18 directories.
Each was archived before removal, compared against the source tree,
hashed and indexed. The measured reduction before starting the new
outputs was 11.51 GiB, from 22,144,602,112 allocated bytes to
9,783,120,910 archive bytes. The relevant builds and all historical
reference data are retained. The new raw arrays, native archives,
interrupted prefix, validated checkpoint copies, replay stages and logs
remain local and ignored. The source and data manifests use the bases
specified in the run note.

~~~text
build-archives/index.tsv
build-20b-e3cb8be0a
build-20b2-e7e2912c8
build-20b2-e7e2912c8/parents/D
build-20b2-e7e2912c8/native
~~~
