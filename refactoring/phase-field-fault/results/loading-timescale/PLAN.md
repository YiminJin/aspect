# Stage 18D · Predeclared tests of loading time

Baseline b3d0d5773ec81d49576bccaf057b58ff10703b1b on
experiment/nodal-cohesive-friction, clean tracked tree. Preserve existing
private histories and untracked inputs. Private stationary quadrant only,
with the full Stage 18B equations and Stage 18C method. Keep local L,
signed A, endpoint M, both irreversible solves, physical station clocks,
fixed labels, symmetry, disk parameters, material and FE data unchanged.
Use the direct surface variation and bordered solve with the original
independent reconstruction. No interpretation as wave propagation.

## Clocks, guards and path priority

Use S = peak min(t/T,1), in Pa, wall strain S/G and a 32 µs fixed-wall
hold, splitting exactly at T. Start each mesh and seed at its own relaxed
zero-load preparation, physical t = 0, age 1 s only where formed. Store
SI histories and the case identity including T. Recheck compatible 8 µs
archives only on that same ramp. Repeat the grid 3 reference from zero
and compare old finite markers, including a pending-release restart
after splitting an outgoing step. Discard a trial on any original failed
gate. Preserve both sides, the unchanged parent, pending release and the
**revised** time queue on retry. Retain the 1e-13 s lower safeguard, event
localization, wall and intact-layer tests, d < 1, original row tolerances,
h max |Vm|/Dc ≤ .43 and Nb max IH/(G Dc) < 1 throughout official paths.

1. Disk on grid 3 in the 6 × 4 half-box at 82/6 MPa. Compare linear
   T = 8, 80, 800 µs with global halving from preparation. For 8 use
   the old .125 µs ceiling, for 80 use .25 µs, both with eightfold
   refinement below 7 MPa on the ramp. For 800 use nominal ceilings of
   4 µs up to half load, 2 to three quarters, 1 to seven eighths,
   .5 to fifteen sixteenths and .25 thereafter. Resolve low loads
   with at most .25 µs below 7 MPa. Halve all ceilings and verify
   the slower early integration against that refinement. Track the
   inverse asinh argument across both stages, especially finite motion.
   Subdivide coarse intervals for large excursions in moving regions.
   Keep microscopic birth excursions visible independently. Check local
   half steps at finite entry and rapid motion from native parents.
2. Repeat 30/6 and 82/70 controls at 80 and 800 on grid 3 with zero and
   intact twins. Separate motion inside the prepared support from growth.
3. Repeat strong disks on the 8 × 6 grid 3 and original grid 4, slower
   first. Include shifted 4s for the slow case. Where possible measure
   paired 8 vs 80 differences under mesh and time changes.
4. If a slower path stops early, use the geometric intermediate duration
   rounded to whole µs between it and its shorter neighbor. Otherwise
   use T = 3200 µs, same linear ramp and peak with the slow ceilings.
   Use existing 8 µs long and disk evidence, then the common 14 × 8 grid 3
   through at least the one-length decision or stop as cost permits.
   Cap local concurrency at four single-thread runs.

## Comparison and decision

Retain first accepted brackets for formation, 10 nm signed slip, one Dc
travel and the connected .002 and .020 contours, with .050 and .100
interior diagnostics. Both axes, both traces, quadratic roots, relaxed
end plus .25/.5/1 and fixed 1.75, 2.25, 2.4 and 2.5 in units of ℓ.
Check topology, ties, exterior margins, two separated wake profiles,
second moments of phase increase and fraction beyond the initial end.
Compare quarter loads and late ramp fractions, then 0, 8, 16, 20, 24 and
32 µs of hold. Include 0–8, 8–20, 20–32 and overlapping windows, loading
windows and slip intervals. For each principal level require the smallest
D = Δs − Δr across variants to exceed twice max(.05, observed changes
with time, mesh and alignment), in ℓ. Treat box changes separately.
Check the strong-minus-weak and both one-length tests independently.
Use the 18C .05 ℓ late-width criterion for a settled wake at two sections.

Match first increasing near-center signed slip at 45, 55, 65 and 70 µm,
adding 10, 20, 25, 30, 35 and 40 where available. Identify loading versus
held on each path, include fixed-location observations and replay at least
one 70 µm crossing. No extrapolation or clocks blended across birth.
Compare absolute and relative weighted field errors including increments,
new sections, support, age, slip, widths and recoverable energy. Test the
pilot .104% phase difference against paired time, space, alignment and
bracket uncertainty. Retain 2% for finite amplitudes, separate from
passage, directional preference and rate resolution. Compare midpoint
and endpoint speeds under refinement. Separate elastic release, AT1,
recoverable storage, friction, radiation, wall input and quadrature defect.
Compare loading and acceleration intervals separately with ℓ/cs and
wall scales.

Independently reconstruct the 24.75 µs exterior row and the 38.875 µs
weakening failure. Test the sharper derivative bound for both signs and
zero, fixed-phase inventory and pressure-constrained mechanical Schur
complement before any diagnostic bypass. Keep the official guards.
Assess the two stages and free phase rows, finite differences, rank,
energy and step subdivision on the same archived parent. Restrict any
diagnostic replay to that interval with every other gate unchanged.
Report the limits of fixed-phase uniqueness separately from solvability
with moving phase and from physical stability.

## Conditional fourth clock

The grid 3 disk at T = 800 µs encountered an exterior-row stop during
the hold. The 80 µs path reached hold end. Before launching the fourth
case, select round(√(80 × 800)) = **253 µs** at 82/6 MPa on grid 3
in the 6 × 4 half-box. Use the slow linear schedule above, same 32 µs
hold, ceiling counts rounded up within each panel and a separate cut at
7 MPa. Keep all original guards.
