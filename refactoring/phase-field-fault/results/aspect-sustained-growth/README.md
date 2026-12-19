# Stage 20B · sustained growth at fixed wall displacement

**Both tips keep advancing after the walls stop.** All three full-plane
ASPECT histories reached 44 µs. Their 3,184 accepted physical stages pass
independent reconstruction. The separate comparison with the independent
histories passes on B and C. **A fails the 1 Pa field comparison** on
seven endpoints. Resolve that sensitivity before Stage 20C.

The guide is supplied and stationary. After an 8 µs ramp, prescribed
wall work remains exactly constant. In A the rock releases 936.410 J/m
during the hold. Spring and fracture storage take 339.431 and 456.295 J/m.
Friction and radiation consume 53.673 and 87.010 J/m. Both fronts
advance into initially intact material. Between 28 and 40 µs the
longitudinal gain exceeds widening by 0.48116ℓ at phase 0.020.

| Direct run | Steps | 2.25ℓ passage (µs) | 2.50ℓ passage (µs) | Final extent / ℓ | Slip at 2.50ℓ (µm) | Wall time (s) |
|---|---:|---|---|---:|---:|---:|
| A · 36 × 24 | 401 | (35.125, 35.250] | (40.250, 40.375] | 2.713621 | 4.410210 | 4,610 |
| B · finer time | 788 | (35.1875, 35.250] | (40.250, 40.3125] | 2.713642 | 4.410452 | 7,502 |
| C · 48 × 32 | 403 | (34.750, 34.875] | (39.750, 39.875] | 2.741878 | 4.767100 | 9,053 |

Both ends were measured separately. Both conventions give these
brackets. Each requires a connected 0.020 trace, positive signed slip
of at least 0.01 µm and travel of at least 1 µm. Neither end reaches
2.75ℓ. Slip in the table is interpolated at fixed x. Time refinement
changes it by +0.00550% and mesh refinement by +8.09%. The passage
decision is robust. Pointwise slip still has substantial spatial
uncertainty. Two resolutions do not give a convergence order.

**Parity and next action.** The first common-time failure is at 38 µs.
At station 231 a difference of 31.005 fs in the preceding permission
time changes the recovered resistance by 3.107 Pa. An independent
experiment varying just this clock accounts for the difference to
within 0.000001 Pa. The spring traction fails too. Small compliance
amplifies differences in the prescribed endpoint inventory. The phase,
rate, slip, aging and energy tests pass. Independently admissible
cutbacks near a different entry also give large rate differences.
Before extending the geometry, test tighter entry localization on
both independent branches from the pre-grant states and measure
sensitivity to the first outgoing step. Preserve the free trajectories
and the original field limits. No modeling decision or change of
tolerance was made here.

**Cost.** The three retained histories total 5.88 one-rank wall hours
including localization. Sparse direct setup dominates. The later
two-rank Krylov replay agrees physically and takes 3.79 times the
direct wall time. The replicated fields and gathered factorization
limit extrapolation to large problems. The verification record
separates pilot failures and repeated work after interruptions.

## Review record

Run these commands from the repository root. The first lists the
recorded discrepancies while verifying the evidence. The strict
comparison returns nonzero on the A result.

~~~sh
e=refactoring/phase-field-fault/results/aspect-sustained-growth
python3 "$e/verify.py" --evidence
python3 "$e/verify.py"
~~~

Read the discrete specification, failure analysis and reproduction
commands in this order.

~~~text
refactoring/phase-field-fault/results/aspect-sustained-growth/EQUATIONS.md
refactoring/phase-field-fault/results/aspect-sustained-growth/VERIFICATION.md
refactoring/phase-field-fault/results/aspect-sustained-growth/RUN.md
~~~

The data directory holds step and stage ledgers, witness and error
tables, physical locations, cutback and timing experiments, refinement
deltas, logs and native manifests. Compressed files use gzip. A blank
upper passage time means the condition was never attained. Times in
the numerical check tables are seconds unless labelled µs or us.
Passage bounds are in µs, lengths in multiples of ℓ = 0.0625 m and
energies in J/m. Native archives and cold restart parents are retained
locally under the ignored run root.

~~~text
build-20b-e3cb8be0a/native
build-20b-e3cb8be0a/parents
~~~

## Figures

The front panel magnifies the 2.50ℓ trace crossing on each side.
The dots mark formation at the first outward station. The energy
panel measures all changes from the end of loading. The last panel
compares the observed discrepancy and the controlled time perturbation.

![Connected front and outward slip on both ends](fronts.png)

![Energy changes from 8 to 44 microseconds](energy.png)

![Observed and independently predicted resistance differences](clocks.png)
