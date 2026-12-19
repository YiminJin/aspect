# Stage 20B.3 · Go for a bounded coupled 20C test

**Keep the midpoint integrator. Start with uniform 15.625 ns substeps
in the short growth windows.** This was the less expensive of the two
strategies that met both provisional goals on every event window. The
continuous controller gave more accurate entry times. Its overhead
does not justify installing it in production from this evidence.
**Reject decision-only control.** It accepted incorrect histories even
when the entry times from all three local trials agreed exactly.

**Qualify a solved interior low separately.** Use the tested positive
margin approach for the next coupled experiment, with a fresh solve,
negative high, original width and tie checks, and a bounded failure if
there is no admissible clock. The old near-zero search remains sensitive
to quadrature rounding. Keep the strict signs. No search modification,
controller, constitutive change, damping or default was installed in
production.

## Basis for the decision

| Independent strategy | Worst entry error (ns) | Worst observed slip error (%) | Pairs | Corrections | Summed seconds |
|---|---:|---:|---:|---:|---:|
| Nominal | 15.869 | 3.511 | 133 | 1,395 | 283.0 |
| Decision only | 3.017 | 0.496 | 405 | 4,126 | 855.0 |
| Uniform 15.625 ns | 0.6802 | 0.02871 | 287 | 2,965 | 620.4 |
| Continuous, frozen factor 2 | 0.04210 | 0.02993 | 604 | 5,683 | 1,167.4 |
| Uniform fine 3.90625 ns | 0.005072 | 0.000156 | 944 | 8,808 | 1,911.1 |

All four event windows, one numerical thread each. Compare each method
with **both** same-parent references. The fine row reports separation
from the shifted grid. These are finite-grid estimates. The 1 ns and
1% goals apply to entry time and the observed nonzero interval increment
only. They say nothing about the relative accuracy of nearly zero newborn
slip. A and D carry different histories and start at different times.
The better nominal D results alone do not identify a safe step for A.

* Held out after A397 development, A349, D1370 and D1558 met both goals
  with the frozen controller and the preselected uniform alternative.
  Across these three windows uniform required 540.5 s versus 964.4 s.
  Across all four, 351 of 604 continuous pair evaluations were discarded.
  They consumed 3,192 corrections and 640.7 s of branch time. Extra
  checks and repeated searches consumed the potential savings. The quiet
  control had no rejection and still cost 2.48 times nominal.
* Each qualifying method agreed with the references on the ordered grants,
  origin rule, live sets at every nominal target and joint passage on both
  tips. In particular at 43.75 µs A397 nominal has 176 stations. Both
  qualifying methods have 192. The largest phase difference from the fine
  grid was \(1.14\,10^{-7}\) on a newly moving row in D1370. Both methods
  put motion in the same observed interval. The largest connected-length
  change over both axes, both sides and both levels was below
  \(2.62\,10^{-6}\ell\). The early windows pass 2.25ℓ, the late windows
  also pass 2.50ℓ, and neither tip passes 2.75ℓ.
* ASPECT independently localized the events on the two selected A
  partitions. The new strict checks passed on all eight prospective
  ASPECT replays, including six separate sign experiments. The largest
  shared-clock stress or pressure discrepancy was 0.0000323 Pa against
  the unchanged 1 Pa limit. One additional unchanged replay reproduced
  an old failure. The previous strict verifier still exits 1 on the four
  lower signs at three states. The original 14 historical field failures
  remain in the earlier archive. The two updated full A/D comparisons pass.
* Four evaluations of the same low differed by at most \(1.89\,10^{-15}\)
  on an individual row. The interior solve gave a minimum of
  \(9.79\,10^{-14}\) or larger in all six tests. The largest backward
  time shift was \(1.152\,10^{-18}\) s. These tiny shifts cannot account
  for the 10–16 ns history errors. The DG face contribution explains the
  switch at 43.75 µs. The fixed-grant control separately demonstrates the
  need to resolve motion after entry.

**Scope of the go.** This supports testing coupled curved growth with
its own geometry and time checks. The experiment measured straight
sections at one spatial resolution, on bounded holds with isolated entry.
It provides no guarantee for a curved tip, competing events, other
loads, a full cycle or a universal timestep. The nominal and selected
discretizations are distinct growth histories. No full campaign or
curved calculation was launched.

## Accuracy versus cost

~~~text
refactoring/phase-field-fault/results/aspect-local-time-control/accuracy.png
~~~

**Figure 1.** Each panel starts from its own saved state. Horizontal
position counts coupled pair evaluations, including search and discarded
work. Blue marks give the larger absolute timing error in ns, orange
the larger absolute local slip error in percent. The shaded region
exceeds the respective goal. Crosses measure the fine-to-shifted spread
at the cost of the fine path alone. D1558 decision-only and continuous
paths coincide. The quiet interval is tabulated separately.

~~~sh
MPLBACKEND=Agg python3 refactoring/phase-field-fault/results/aspect-local-time-control/accuracy.py
~~~

## Independent FE results by window

Numbers after × give pieces per nominal target interval. A uses 125 ns,
D uses 31.25 ns. Fine and shifted grids use the entire window with free
entry. Factor 2 is the frozen continuous choice. N counts accepted
positive intervals, P all pair evaluations, R rejected controller
decisions, Q probes, C corrections. Seconds include discarded trials.
Entry and slip errors are maxima over the two references, with their
mutual difference on the reference rows. All early windows grant 8 and
27 together, all late windows grant 7 and 28 together. No second grant
occurs. A dash means the quantity does not apply.

### A397 · 43.625–44 µs · station 64 · development

| Grid | Grant (µs) | ΔU231 (nm) | ΔU64 (nm) | ns error | % error | N | P | R | Q | C | s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Nominal | 43.750066935 | 73.33147351 | 0.653757280 | 10.86 | 2.286 | 4 | 27 | 0 | 22 | 215 | 43.3 |
| ×2 | 43.731919232 | 73.33611497 | 0.664397907 | 7.29 | 0.6951 | 7 | 22 | 0 | 14 | 233 | 51.5 |
| ×4 | 43.733519166 | 73.33777970 | 0.667499491 | 5.69 | 0.2316 | 13 | 30 | 0 | 16 | 272 | 56.7 |
| ×8 | 43.738528920 | 73.33826107 | 0.669041470 | 0.6802 | 0.001096 | 25 | 42 | 0 | 16 | 365 | 79.9 |
| ×16 | 43.739211247 | 73.33840638 | 0.669051412 | 0.003118 | 0.0003972 | 49 | 55 | 0 | 5 | 555 | 114.5 |
| Decision | 43.737599924 | 73.33704913 | 0.668208474 | 1.609 | 0.1256 | 13 | 84 | 1 | 54 | 728 | 155.7 |
| Factor 1 | 43.739210407 | 73.33823563 | 0.669027626 | 0.002278 | 0.003165 | 45 | 128 | 8 | 29 | 1030 | 222.3 |
| Factor 2 | 43.739210417 | 73.33803420 | 0.668944926 | 0.002288 | 0.01553 | 39 | 116 | 7 | 29 | 930 | 203.1 |
| Factor 4 | 43.739204482 | 73.33727794 | 0.668791935 | 0.004589 | 0.03839 | 33 | 106 | 6 | 31 | 860 | 192.6 |
| Fine | 43.739208129 | 73.33844213 | 0.669048800 | 0.0009419 | 6.688e-06 | 97 | 102 | 0 | 4 | 918 | 184.7 |
| Shifted | 43.739209071 | 73.33842750 | 0.669048755 | 0.0009419 | 6.688e-06 | 100 | 105 | 0 | 4 | 949 | 193.7 |

### A349 · 37.75–39.25 µs · station 231

| Grid | Grant (µs) | ΔU231 (nm) | ΔU64 (nm) | ns error | % error | N | P | R | Q | C | s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Nominal | 37.877229615 | 4.44491045 | 0.000220968 | 15.87 | 3.511 | 13 | 28 | 0 | 14 | 319 | 61.0 |
| ×4 | 37.890081690 | 4.60116546 | 0.000286346 | 3.017 | 0.1193 | 49 | 64 | 0 | 14 | 730 | 147.5 |
| ×8 | 37.893056895 | 4.60538378 | 0.000287943 | 0.04214 | 0.02772 | 97 | 112 | 0 | 14 | 1194 | 237.7 |
| Decision | 37.890081690 | 4.58381346 | 0.000280014 | 3.017 | 0.496 | 29 | 92 | 0 | 42 | 1010 | 200.8 |
| Factor 2 | 37.893110974 | 4.60528226 | 0.000287920 | 0.01702 | 0.02993 | 71 | 253 | 17 | 66 | 2309 | 459.3 |
| Fine | 37.893093959 | 4.60666020 | 0.000288438 | 0.005072 | 1.444e-05 | 385 | 390 | 0 | 4 | 3619 | 778.9 |
| Shifted | 37.893099031 | 4.60666087 | 0.000288438 | 0.005072 | 1.444e-05 | 397 | 402 | 0 | 4 | 3703 | 776.5 |

### D1370 · 37.84375–39.25 µs · station 231

| Grid | Grant (µs) | ΔU231 (nm) | ΔU64 (nm) | ns error | % error | N | P | R | Q | C | s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Nominal | 37.892636103 | 4.43955535 | 0.000288042 | 0.054 | 0.1232 | 46 | 54 | 0 | 7 | 624 | 129.4 |
| ×2 | 37.892575528 | 4.44375538 | 0.000289629 | 0.006578 | 0.02871 | 91 | 99 | 0 | 7 | 1088 | 229.4 |
| Decision | 37.892582774 | 4.44375540 | 0.000289629 | 0.0006673 | 0.02871 | 93 | 163 | 0 | 18 | 1779 | 370.5 |
| Factor 2 | 37.892582774 | 4.44394355 | 0.000289703 | 0.0006673 | 0.02448 | 95 | 169 | 1 | 18 | 1835 | 372.5 |
| Fine | 37.892582106 | 4.44502467 | 0.000290121 | 7.032e-08 | 0.0001557 | 361 | 366 | 0 | 4 | 3464 | 764.6 |
| Shifted | 37.892582106 | 4.44503159 | 0.000290124 | 7.032e-08 | 0.0001557 | 406 | 411 | 0 | 4 | 3786 | 809.3 |

### D1558 · 43.6875–44 µs · station 64

| Grid | Grant (µs) | ΔU231 (nm) | ΔU64 (nm) | ns error | % error | N | P | R | Q | C | s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Nominal | 43.737682662 | 61.63089325 | 0.579420619 | 0.6932 | 0.05611 | 11 | 24 | 0 | 12 | 237 | 49.3 |
| ×2 | 43.738276328 | 61.63133749 | 0.579740669 | 0.09953 | 0.0009049 | 21 | 34 | 0 | 12 | 318 | 73.4 |
| Decision | 43.738417947 | 61.63134652 | 0.579741239 | 0.0421 | 0.0008065 | 23 | 66 | 0 | 26 | 609 | 128.0 |
| Factor 2 | 43.738417947 | 61.63134652 | 0.579741239 | 0.0421 | 0.0008065 | 23 | 66 | 0 | 26 | 609 | 132.5 |
| Fine | 43.738375862 | 61.63149404 | 0.579745541 | 1.06e-05 | 6.439e-05 | 81 | 86 | 0 | 4 | 807 | 182.9 |
| Shifted | 43.738375852 | 61.63149513 | 0.579745915 | 1.06e-05 | 6.439e-05 | 91 | 96 | 0 | 4 | 887 | 198.0 |

### D1306 · 35.84375–35.96875 µs · no entry, station 64 absent

| Grid | Grant (µs) | ΔU231 (nm) | ΔU64 (nm) | ns error | % error | N | P | R | Q | C | s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Nominal | — | 0.00574683 | — | — | — | 4 | 4 | 0 | 0 | 27 | 5.8 |
| ×2 | — | 0.00574706 | — | — | — | 8 | 8 | 0 | 0 | 37 | 8.3 |
| Decision | — | 0.00574706 | — | — | — | 8 | 12 | 0 | 0 | 64 | 14.1 |
| Factor 2 | — | 0.00574706 | — | — | — | 8 | 12 | 0 | 0 | 64 | 14.4 |
| Fine | — | 0.00574713 | — | — | — | 32 | 32 | 0 | 0 | 133 | 29.3 |
| Shifted | — | 0.00574713 | — | — | — | 36 | 36 | 0 | 0 | 148 | 33.5 |

## Review and repeat

Thirty paths were integrated here. Six reuse complete 20B.2 freely
localized trajectories after matching the parent, target queue and
partition exactly (A397 ×2/4/8/16 and A349 ×4/8). The independent
reference is the full two-dimensional coupled FE code run from Python.
ASPECT is the compiled Release executable on native checkpoints. No
ASPECT run read an independently localized grant time. The adaptive
algorithm was tested offline. Its extra work is measured in the
independent solver only.

The verification record includes the failed controls, shortest misleading
histories, signed probes, actual solver work, phase-row investigation
and physical ledger. The plan and selection record distinguish
predeclared settings from interpretation after the tests.

~~~text
refactoring/phase-field-fault/results/aspect-local-time-control/VERIFICATION.md
refactoring/phase-field-fault/results/aspect-local-time-control/METHOD.md
refactoring/phase-field-fault/results/aspect-local-time-control/RUN.md
refactoring/phase-field-fault/results/aspect-local-time-control/PLAN.md
refactoring/phase-field-fault/results/aspect-local-time-control/SELECTION.md
~~~

Start the code review with the branch comparison and the private
interior-low experiment. No new public header was required.

~~~text
refactoring/phase-field-fault/results/aspect-local-time-control/control.py
refactoring/phase-field-fault/results/aspect-local-time-control/interior.cc
refactoring/phase-field-fault/results/aspect-local-time-control/native_checks.py
refactoring/phase-field-fault/results/aspect-local-time-control/measure_windows.py
~~~

The full comparison table contains all methods. `loose` is factor 2,
`control` factor 1 and `relaxed` factor 4. Numeric methods give pieces
per nominal interval. `peak` and `last` are maximum absolute and terminal
absolute differences relative to fine. `row` spans originally unformed
columns, `virgin` is the subset still unformed in both states and `face`
isolates the off-column terms. `spring_peak` is a shear stress, `spring_energy`
a storage increment. `wall` in the cost table gives seconds. `wall_work`
in the comparison and `wall` in the physical history give J/m.
Times, stresses and increments use SI unless the column gives a unit.
Lengths use ℓ. `changes` stores signed differences with maximizing indices.
`history` includes the 72 and 239 mirror stations. Each native run has
its own stage, cost and sign records. The saved-parent manifest gives
the checkpoint, native stage and independent state digests separately.

~~~text
refactoring/phase-field-fault/results/aspect-local-time-control/data/parents.csv
refactoring/phase-field-fault/results/aspect-local-time-control/data/comparison.csv
refactoring/phase-field-fault/results/aspect-local-time-control/data/history.csv.gz
refactoring/phase-field-fault/results/aspect-local-time-control/data/changes.csv.gz
refactoring/phase-field-fault/results/aspect-local-time-control/data/phase.csv
refactoring/phase-field-fault/results/aspect-local-time-control/data/trials.csv.gz
refactoring/phase-field-fault/results/aspect-local-time-control/data/tests.csv.gz
refactoring/phase-field-fault/results/aspect-local-time-control/data/signs.csv
refactoring/phase-field-fault/results/aspect-local-time-control/data/evaluations.csv
refactoring/phase-field-fault/results/aspect-local-time-control/data/native-cost.csv
~~~

Both new verification modes exit 0. Evidence mode checks coverage and
reports prospective failures. Strict mode additionally returns 1 for
any prospective failure. The known negative reproduction must be present
in both modes. A 1.01 Pa injected discrepancy in a disposable copy
produced the expected nonzero exit.

~~~sh
b=refactoring/phase-field-fault/results/aspect-local-time-control
(cd "$b" && sha256sum --check --quiet checksums.sha256)
python3 "$b/verify.py" --evidence
python3 "$b/verify.py"
~~~
