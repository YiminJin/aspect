# 16C · First characteristic distance of sliding

| Direct effect and grid | 10 nm | 0.1 Dc | 0.5 Dc | 1 Dc | Peak speed at 1 Dc (mm/s) |
|---|---:|---:|---:|---:|---:|
| Weakening .009, 8 × 32 | 3.77148467 | 3.86721381 | 3.92954097 | 3.95247527 | 33.28184 |
| Weakening .009, 16 × 64 | 3.76392282 | 3.85923209 | 3.92160738 | 3.94457313 | 33.48840 |
| Strengthening .0137, 8 × 32 | 3.86519478 | 4.01198123 | 4.22539103 | 4.37371195 | 4.53991 |
| Strengthening .0137, 16 × 64 | 3.85747664 | 4.00294530 | 4.19713551 | 4.33732803 | 4.79317 |

Times are $q=t/D$ on the most refined independent integration (R4), $D=1/1024$ s. The event is the first maximum of **travel since transfer** reaching each target, $D_c=1$ µm. The inherited approximately 48.45 µm is excluded. Each law accelerates under the ramp. Weakening reaches one distance before the loading slope drops at 4D, strengthening afterward. The earliest event is on the finer grid for each law. The spatial shift exceeds the last temporal change.

**Accept the 16 × 64 weakening native endpoint for a short paired hold.** At $q=3.9446131996908713$ it has 1.0000004607 Dc travel, 33.51500948 mm/s, age .369313005 s and reaction 58.508034 MPa at cut 64. At the same clocks the independent explicit-reaction calculation agrees with all 94 C++ stage exports to within $2.59\times10^{-9}$ mm/s in rate. Maximum moving row $8.68\times10^{-13}$ J/m, minimum lower reaction $1.945\times10^{-7}$ J/m, compatibility $1.85\times10^{-21}$ m and product-rule error $1.16\times10^{-10}$ J/m pass. The full audit below includes failed trials and inter-solver offsets. No physical tolerance changed.

## Localization and integration

R1, R2, R4 use 32, 64, 128 subdivisions per D from the original 3.5D fork through 3.75D. They share the original approach to that fork. R1 then uses $D/N$ as follows. R2 and R4 double and quadruple N, respectively.

| Law | Successive right endpoints in D | N in each block |
|---|---|---|
| Weakening | 3.84375, 3.875, 3.90625, 3.9375, 4 | 64, 128, 256, 512, 1024 |
| Strengthening | 3.9375, 4, 4.25, 8 | 32, 64, 64, 128 |

Each bracket uses shortened integrations from one untouched scheduled left endpoint. The largest width was 0.02911 ns. A separate solve at its center supplies the recorded sample. The first three observations have no descendants. At one distance, discard the full overshooting trial and accept the shortened interval with both stages. All twelve SI endpoints are within $4.88\times10^{-7}D_c$ of target. Both sides of the final R1 bracket also passed independently in C++ on all four paths. The fine weakening native sides were 0.99999997296 and 1.0000009484 Dc. Neither side became the hold parent.

| 1 Dc clock | R1 | R2 | R4 | Successive changes (ns, absolute) | Peak speed R1 → R2 → R4 (mm/s) |
|---|---:|---:|---:|---:|---|
| 8 weak | 3.95250917 | 3.95248208 | 3.95247527 | 26.45, 6.65 | 33.3043 → 33.2864 → 33.2818 |
| 16 weak | 3.94461320 | 3.94458117 | 3.94457313 | 31.28, 7.86 | 33.5150 → 33.4937 → 33.4884 |
| 8 strong | 4.37388247 | 4.37374683 | 4.37371195 | 132.47, 34.06 | 4.54125 → 4.54019 → 4.53991 |
| 16 strong | 4.33750693 | 4.33736396 | 4.33732803 | 139.62, 35.09 | 4.79464 → 4.79346 → 4.79317 |

On the fine weak path R1 arrives 39.13 ns later than R4. The R4 mesh shift is 7.72 µs for weakening and 35.53 µs for strengthening. Bracketing therefore resolves each discrete trajectory much more accurately than the trajectory resolves physical time. The roughly fourfold reductions suggest second order over these steps. The data do not establish a continuum arrival time.

At **common physical times**, the 16 × 64 peak at 3.9375D on weakening increases from 25.3160 to 25.3322 to 25.3362 mm/s with refinement. At the fixed point $x=.51270834516$ m the corresponding speeds are 22.8440, 22.8567 and 22.8599 mm/s and travel .751503, .752325 and .752531 µm. The coarse R4 values there are 17.3979 mm/s and .606995 µm. At 4.328125D on strengthening the fixed fine speed is 4.26256, 4.26396 and 4.26432 mm/s against 3.48239 on coarse R4. This mesh dependence includes the different loading histories up to each observation.

Four coarse intervals per law also used one, two and four fresh subdivisions of the **same left state**. For example over [3.8125,3.828125]D on weakening the peak travel was 38.4913, 38.5429 and 38.5558 nm, age .965839, .965789 and .965777 s and the accumulated work defect −27.70, −6.88 and −1.68 nJ/m. On [3.9453125,3.9462890625]D the endpoint speeds were 26.143856, 26.143858 and 26.143858 mm/s. The last midpoint changes time when subdividing. Use endpoints or integrated increments for convergence. The fine weakening R1 → R2 → R4 maximum midpoint travel fractions were .04656 → .02372 → .01197. The corresponding largest single-step work defects were $2.91\times10^{-8}$, $3.66\times10^{-9}$ and $4.88\times10^{-10}$ J/m.

## What accelerates

All differences below use simultaneous clocks and the same cut within a pair. The positive member of the symmetric peak-speed pair at 3.75D is cut 33 or 65 (zero based). The peak moves to 32 or 64 by half a distance. Maximum travel can move later. At half a distance on fine R4 the first maximizing index for travel is 62, while the positive speed maximum is 64. The final travel leaders are 31/32 and 63/64. The station table follows the **original** speed leader. The event-cut table instead samples all branches at the **current coupled travel leader** and includes the reflected value and each branch's own maximum.

At 3.75D the fine R4 coupled travel exceeds the 3.5D phase-frozen branch by 3.53661 nm (weak) and .60885 nm (strong). Its extra fracture cost over the 3.5D slip-locked branch is 20.1615 and 6.1961 mJ/m. These recover the two 16B comparisons. The locked branch retains its pre-fork travel and ages at rest.

| Fine R4 at coupled 1 Dc time, original leader 65 | Speed (mm/s) | Travel (µm) | Integrated local variation (µm) | Age (s) | f (MPa) | t−f (MPa) | Δd | ΔΓ (J/m) | Friction (J/m) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Weak coupled | 32.190 | .986508 | 14.2733 | .37433 | 58.4865 | 59.1643 | .007956 | 17.7446 | 4.3091 |
| Weak frozen | 3.576 | .183121 | 12.9626 | .83588 | 57.5441 | 60.2724 | 0 | 0 | .8343 |
| Weak locked | 0 | .000017 | 13.4424 | 1.00384 | 58.6796 | 59.1557 | .004357 | 15.1063 | 0 |
| Strong coupled | 4.682 | .995003 | 14.6638 | .37137 | 59.9313 | 59.1429 | .009114 | 21.4171 | 5.2315 |
| Strong frozen | .745 | .237913 | 13.2338 | .79165 | 58.6818 | 60.5586 | 0 | 0 | 1.3160 |
| Strong locked | 0 | .000036 | 13.7737 | 1.00420 | 60.0768 | 59.1899 | .005269 | 18.2894 | 0 |

Δd and cohesive stress sample the first positive normal point. Phase and energy increments start at the 3.5D fork. Slip is positive at this cut, so net added slip since transfer equals station travel. The normal integral of absolute local shear increments also includes redistribution. At the new leading cut 64 the frozen branches reach .179486 and .234629 µm while the coupled branch reaches 1 µm. Comparing at equal travel would change the load.

At cut 65, from 3.75D to each coupled event, the exact positive-branch log-speed change splits into traction, radiation correction and age. For weak coupled, $5.21110=4.33680-.21359+1.08790$ to rounding. For strong coupled, $5.05841=4.35445-.02039+.72435$. The frozen totals are 3.84661 and 3.76400, with age contributions .19921 and .17230. The largest identity residual is $2.58\times10^{-14}$. Increasing traction dominates the ramp. The paired controls show what changes when damage or slip is suppressed.

* The weak coupled minus frozen reaction is .94236 MPa. Elastic rearrangement adds .16737, changing compliance adds 1.75299, and extra signed slip removes .97800 MPa. For strengthening the three terms are .17146, 1.99662 and −.91857 MPa, yielding 1.24951 MPa. The largest cut-identity remainder in length is $1.74\times10^{-16}$ m.
* Extra weak travel at the original leader is .80339 µm on fine R4 versus .75990 µm coarse. The last fine time refinement changes it by .0042 nm. For strengthening the effects are .75709 and .72238 µm. These compare each grid at its own event and leading sample.
* Sliding raises fracture cost over the locked path by 2.63832 and 3.12766 J/m on fine R4. These are 17.47% and 17.10% of locked growth, up from .238% and .073% at 3.75D. Coarse R4 gives 2.66195 and 3.10984 J/m. The last fine timestep change is below .000010 J/m in both differences. No initially intact coefficient activated in the checked fields. These experiments provide no evidence for growth of fault length.

## Review and decision

The figure shows R4 endpoint speed (solid peak, dashed fixed position), extra travel at the original leader over frozen phase and extra fracture cost relative to locked growth. Markers join five simultaneous comparisons. The dotted line marks the change of slope at 4D. The verification record gives commands, checkpoint locations, tolerances, failed checks, timing and reproduction limits.

~~~text
refactoring/phase-field-fault/results/first-state-distance/data/ramp.png
refactoring/phase-field-fault/results/first-state-distance/data/events.csv
refactoring/phase-field-fault/results/first-state-distance/data/event_cuts.csv
refactoring/phase-field-fault/results/first-state-distance/data/endpoints.csv
refactoring/phase-field-fault/results/first-state-distance/data/schedule.csv
refactoring/phase-field-fault/results/first-state-distance/CONTRACT.md
refactoring/phase-field-fault/results/first-state-distance/VERIFICATION.md
refactoring/phase-field-fault/results/fixed-load-damage-feedback/README.md
~~~

The SI reference covers both laws, grids and controls at all three resolutions. C++ covers both grids and laws through their own R1 endpoint, both coarse controls, the final brackets and rejection/restart. The nearly complete fine strengthening group finished. Additional fine controls, C++ time refinements and further strengthening continuation are deferred. **Go for a D/64 fixed-force hold from the native weakening endpoint**, with a fresh frozen control at that same state. This qualification is limited to the sign test on the stationary strip.
