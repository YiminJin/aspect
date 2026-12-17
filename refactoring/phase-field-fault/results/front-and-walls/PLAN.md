# Stage 18E · Separate the two wall directions

Baseline 26a68be1e9e9f0c1530493c14695b49a51a78eda on
experiment/nodal-cohesive-friction. Clean tracked tree. Keep the
existing native runs read-only. Private calculations only, at most
four single-threaded workers, approximately four hours including
analysis. No production, friction, orientation or transport changes.

Keep the 18B/18C/18D quadrant equations, relaxed .20 disk of radius
parameter 1.25 ℓ, local L, signed smooth A, 1 s birth, stationary
labels and midpoint/endpoint inequalities. Use the unchanged 18D
schedule, bordered solver and audits with 82/6 MPa, common affine
strain, ℓ = .0625 m and Dc = 1 µm. Keep both exterior and weakening
guards, travel ≤ .43 per half-step, connected support, both stage
checks and native parents on retry. Preserve failed proposals and
queues. Verify restart on this build. Hash and audit reused histories.

1. Check 6 × 4, 8 × 4, 6 × 6, 8 × 6 on grid 3, 8 µs ramp and
   32 µs hold. Check the matched prepared window and the pilot.
   Repeat on 4, halve from preparation for at least 6 × 4 to 6 × 6,
   check 4s and grid 5 at 6 × 4. Use measured cost to set priorities.
2. Start the age check on existing 8 and 800 µs paths. Independently
   integrate absolute travel, surviving birth B and unit source Q
   on live stations at both stages. Separate interpolation in space
   and time, near-axis versus fixed .01 ℓ registration, shortened
   70 µm solve and common strip averages. Find first local 1 and
   3 Dc crossings. Rebuild a limiting wall row from Q2 gradients
   with independent quadrature, checking its inactive neighborhood.
3. On grid 3 complete 9 × 6, 12 × 6, 9 × 8 and 12 × 8. Include
   14 × 8. Repeat the larger rectangle on 4 if affordable, at
   minimum the strongest wall contrast. Prioritize these over the
   two remaining 800 µs small-box sides. Keep all censoring visible.

Report actual one-wall effects at both settings, joint change and
interaction at holds +16, +24, +32 µs and first signed core slip
55, 65, 70 µm. Compare adjacent sections and fixed 1.75, 2.25,
2.4 and 2.5 ℓ targets with both traces, connected .002/.020 contours,
10 nm and one Dc. Include .050/.100 wake widths at 1.5 and 1.75 ℓ.
Use a single positive strike strip [2, 2.5] ℓ and both normal sides
through 3 ℓ for integrated phase gain from preparation. Check cut
panels independently. Report mean absolute travel, point travel,
log age, friction without radiation and whole-slab work separately.

For 55–70 µm compare the smallest D = Δstrike − Δnormal to twice
max(.05 ℓ, observed numerical changes) at both principal levels.
For each repeated contrast require common sign and magnitude above
twice the observed change of the paired difference. Keep unrepeated
signs provisional. Use .05 ℓ and 2% for finite locations and amplitudes
respectively, absolute changes near zero. Compare each wall and the
joint change separately. Distinguish an empirically reproducible
finite-specimen interval from wall insensitivity. End with one
scientific recommendation and retain unresolved measurements.
