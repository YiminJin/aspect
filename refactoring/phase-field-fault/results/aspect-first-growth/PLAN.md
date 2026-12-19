# Stage 20A · finite seed in the ordinary Simulator

Base 31f9811d5de23f5c3fe6b31d8875567d3d735341 on
experiment/nodal-cohesive-friction. Tracked tree clean, 192 unrelated
untracked paths. Release ancestor 0d97d2d33. Fresh root build-20a-31f9811d5.
The 19D checksum list and offline checks pass. Retain the original
flat start, 108 increments and high pairs as an offline oracle only.

* Start from the ordinary stationary cuts example. The provider gives a
  straight spanning trace, strike breakpoints, a finite disk obstacle,
  1 s ages and an affine ramp. The specimen and nominal targets belong in
  inputs and the plugin. Boundary data and the equilibrium lift must agree.
  Geometry owns the stable cell/panel/Gauss addresses and weights.
  Use Q2/Q1 and Bernstein DG2, full AT1 SIP and full intact search.
* The material owns the zero-time relaxed state and both accepted
  equilibria. Keep the actual native A, f, clocks, signed and absolute
  histories and masks independent of output projections. Rebuild every
  trial and probe from this parent. At h solve midpoint signed RSF with
  exact aging, then solve equilibrium at twice the slip increment with
  the midpoint obstacle. Use total displacement relative to the affine
  lift and scaled pressure, and recover midpoint velocity for ASPECT.
  Use the existing Newton callbacks, fixed-row solvers and cut moments.
* The Simulator owns repetition. A low bracket only grants the outgoing
  permission. Stage the new identities at that clock origin and publish
  through post_accept_timestep alone. Persist both stages, pending
  permissions, physical times and remaining targets across repartition.
  Check the recomputed low, high, 1e−12 tie set and 2e−6 relative width.
* Use the original physical gates at every stage, including phase
  ratio <1, projection <5e−10, mechanics <1e−13, gauge <1e−5 Pa,
  law <1e−4 Pa, age <1e−13 s, inventory and motion <1e−15 m,
  positive slopes and capacities, weakening <1 and half travel ≤.43 Dc.
  Compare with 19D at common clocks by physical ID within 1e−12 s in
  clocks, 1e−7 for d, A and age, 1e−6 m/s, 1e−11 m, 1 Pa and
  1e−9 J/m for energy and work. Separate physical defect from identity.
  Check both tangents, zero capacity, signed reversal, transfer <1e−11
  and intact reaction <1e−12. Localize any mask differences.
* Pilot preparation, first step, pre-entry and first release times on
  one direct rank before the full 8 µs run and multiplying controls.
  Log attempts, probes, corrections, memory, wall and rejected work.
  Exercise both backends, 1/2 ranks, pending and post-activation
  restarts, vetoes and corruptions. Preserve the frozen example,
  matched strip, 16D, transported, mature and feature-off controls.
  One numerical thread per rank. No push or cluster submission.
