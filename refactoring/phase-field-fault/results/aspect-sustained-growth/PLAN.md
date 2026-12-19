# Stage 20B · displacement hold

Base e3cb8be0aae82d72f65e2bc1740544c75a64e73c on
experiment/nodal-cohesive-friction. Tracked files clean. Preserve the
193 unrelated untracked paths, prior binaries, inputs and histories.
All four supplied manifests and verify19d pass. Use a fresh ignored
build-20b-e3cb8be0a root and local scratch for builds and raw outputs.
Release GCC 12.4, deal.II 9.6.2, Open MPI 5.0.6, binary128, one numerical
thread per rank and at most four local workers.

* The provider specifies the ramp, duration of displacement hold and
  nominal resolution from the start. Give StationaryBand::Seed one
  evaluation of S and differences. Use the physical accepted endpoint
  as parent, h half the attempted interval. End the ramp at T with
  positive wall rate. Start the next interval there with zero wall rate.
  No probe crosses T. Velocity is the midpoint correction increment plus
  the lift increment, divided by h. Pressure is midpoint and phase endpoint.
* The material retains both equilibria, work, clocks, pending permissions
  and target cursor. The Simulator owns retries and publishes once. Match
  targets within representable roundoff, independently of the entry
  bracket tolerance. Reproduce the old cap failure, retain the 200 ns
  control, test a genuinely close target, wrong wall velocity, wrong
  schedule, veto, old checkpoint, T and pending hold restores across ranks.
  Preserve the v1 ramp contract. Keep failed proposals separate.
* Run A first from zero through the corner, first hold, first hold entry
  and 11 µs. Audit before expanding. Continue with checkpoints through
  44 µs. Pilot costs then run grid 4 and the level 2 schedule, overlapping
  independent work within limits. Replay a later Krylov window. Keep
  full counts including probes, failures, ordered native files and logs.
* Validate the neutral chains and use independent mixed, SIP, uncondensed
  and aging reconstruction at every physical stage. Retain all 20A gates
  including true linear residual, positive slopes and small capacities.
  Distinguish event times and masks from same-clock field and energy
  comparisons. Check wall reactions with virtual shear even when actual
  work vanishes. Keep physical defect separate from polarization error.
* On both tips measure trace connectivity with both DG values, finite
  slip and travel together at fixed physical markers and first outward
  stations. Compare longitudinal and transverse changes at two levels,
  core, peak rates, storage and dissipation at common times across meshes
  and schedules. Report robust decisions separately from quantitative
  sensitivity. No tuning to archived event clocks or release decisions.
  Preserve independent work if any equation fails. Stop before 20C.
