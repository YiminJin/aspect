# Stage 18B · Comparisons declared before coupled runs

Base b445432c7ff13568a2c775963653f6d83f0610a2 on experiment/nodal-cohesive-friction.
Private, single-threaded spatial calculations only. Mechanical-state transport is deferred.

**Slab.** Use [-6,6] × [-4,4] in units of ℓ = .0625 m, material plane r = 0,
stationary frame, and the two mirror symmetries of the centered experiment.
The displacement on all walls is (S r / G, 0), with correction zero.
Solve the Q2/Q1 perturbation with zero reference mechanical fields and pressure
odd across both axes. For the quarter, the x component vanishes on r = 0,
the y component on s = 0. Pressure vanishes on both axes. The other traces
there are natural. Reflect even DGQ2 phase with zero exterior traces. Check a
larger box. Use the 16A native rule (8 along strike, 4 across each cell),
full symmetric interior penalty 90 and both gradients. G = 80/3 GPa,
Gc = 10000 J/m², strength 85 MPa. Use local L and 18A signed A including
radiation and age with a = .0137, b = .0156. No scalar device.

**Preparation.** Sample .20 [1 − (s² + r²)/(1.25ℓ)²]₊² at Bernstein
control positions. Relax the full surface obstacle at zero shear. Retain
only the relaxed physical lower bound. No pre-slip, shear or elapsed time.
Initialize existing positive sections at 1 s. Use geometric formation at
loss of the wholly intact inequality for new sections, with right-hand age
1 s even if net slip is initially zero. No clock at a mere touch. This choice
needs review if a different clock for zero-slip growth changes the result.

**Pilot.** Allow the original positive columns to relax with prescribed
resistance min(S,6 MPa). Constrain the other columns intact with zero
reaction and examine the original spatial rows. This approximates low
compression sliding and ignores its actual duration, damping and age.
At 30 MPa the intact margin is positive on three grids and negative on
one. At 80 MPa all four margins are negative. At 82 MPa the coarsest
static iteration failed after 30 iterations. The other three still show
negative margins. No static solution past that failure is assumed.
The scalar temporal control uses the actual Stage 18A equations.

**Test.** Compare a linear 8 µs ramp from zero to 30 and 82 MPa with an
8 µs fixed-wall hold. These short, quasi-static calculations test the
equations without calibrating inertia. Use N = 6 MPa first, then check
70 MPa where feasible. Compare an intact twin, a zero-shear hold and the
two seeded paths. Check 2, 3, 4 cells per ℓ and change the 24 strike
cells on the last quarter to 26 at fixed box and physical seed. Halve time
steps on a fixed mesh. Refine near first release from a common parent.
Track inverse friction arguments, including midpoint excursions, and
compare integrated travel at matched clocks. Do not accept closure of work
as sufficient time resolution.

**Decision criteria.** Distances refer to the relaxed outermost positive
column face on each grid. Monitor the centerline at offsets 0, .25, .5
and 1 ℓ. Follow both traces and connected contours at d = .002 and .020
(1% and 10% of the fixed seed scale). Record births separately from
releasing a zero in a positive column. Count simultaneous stations,
islands, and first resolved 10 nm crossings. Use differences under halving
and the spread of the finer and shifted grids as empirical uncertainty,
with a minimum spatial distinction of .05 ℓ. Require displacement above
twice that uncertainty for both contours relative to the low case, and
successive connected finite markers through 1 ℓ into the old ligament
for a claim of resolved sustained advance. Examine motion during the
hold separately. Report finite-interval settling only if both contours
move less than .05 ℓ during the second half of the hold with no further
resolved target crossing. Treat inconsistent classifications as unresolved.
Compare travel and work to 2% at resolved amplitudes and ages in seconds.
Retain all unsuccessful controls and separate numerical from physical limits.
