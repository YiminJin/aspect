# Compact evidence

All tables under `data` are UTF-8 CSV with headers. Larger ones are
gzip streams. Use `compact19c.read(directory,stem)` for either form.
The manifest collection is JSON. Case names encode cells per ℓ,
optionally `h` for halved nominal time increment, guide (f flat, p
α=+.08, m α=−.08), warp β, split panels or `q` for 10 × 6 in place
of 8 × 4 integration, and signed target P in MPa after `@`.
Side +1 is right. Outward distance is positive, physical up is positive
on both ends. Distances in ℓ use ℓ=62.5 mm. Times marked `us`, event
brackets, passage and registration times are in µs. Native time, dt,
ages and mirror clock differences are in s. Indices are zero-based
for coefficient rows. Phase, its increments, A and ratios are dimensionless.

A blank denotes an inapplicable or absent value. NaN denotes a missing
intersection, unsupported measurement, unmatched stage comparison or
missed registration. Infinite birth means unformed. Zero support,
ambiguous traces and observations beyond the accepted prefix cannot
establish a sign. A censored history has no later samples. A zero
decision is inconclusive, including when required controls are absent.

## Physical and numerical checks

* `parents` hashes the native 28 µs stage pair, predecessor and full
  reference chain. `manifests.json` binds each new child to its parent,
  algorithms, input and library. `native` gives accepted step counts,
  horizons, hashes of stored arrays, audits and separate failed attempts.
  Neutral observations read the complete original path. The additional
  zero replay supplies the split-flat regression.
* `intact` gives patch maxima, pressure and projection errors, positions
  and minimum phase margins. `passive` gives lower minus upper mean
  drive divided by Kf. `manufactured` gives analytic exits and trace flags.
  `tangent` records centered perturbations and action errors. `work`
  uses Pa for both amplitudes and J/m for energy and work. `restart`
  covers the cold and interrupted proposal.
* `gates` contains maxima of scaled mixed residuals, gauge and resistance
  errors in Pa, row ratio, projection, age error, inventory, travel,
  local and slip errors in m, weakening fraction and half travel / Dc.
  It also gives minima of compliance (m/Pa), step, exterior reaction
  divided by row mass and the critical location in ℓ. Q action errors
  are J/m per unit amplitude ratio. Work gaps, identity, summed signed
  defect, dissipation and applied work are J/m. `neutral_checks` covers
  the two newly prepared neutral paths. `lines` checks normal integration
  in m, total spring energy in J/m, section energy and work in J/m²
  and cancellation in m. `mirrors` lists maximum absolute field errors
  in SI units with the two case identities and transformation.
* `release` gives the low/high normalized reactions, clock, relative
  bracket width, pending columns and outgoing capacity. Energy derivative
  probes are present only on challenged events. `stop` holds the accepted
  parent and **both rejected stages**, exterior normalized surface and
  drive, limiting test-function location and shear magnitudes. `retries`
  records the failed duration via parent and target in s. `cycle` contains
  cold diagnostics on the two positive retry cases.
* `throughput` reports sparse factorizations per wall second for the timing test.
  `cpu` and `neutral_cost` report accepted steps, rejected subdivisions,
  event probes, Newton and direct linear work, CPU and elapsed seconds,
  process high-water RSS in KiB and snapshot bytes. Weak pivot count
  uses reciprocal condition estimate below 1e−12. `pilot` counters
  restart at each `from_step`. `pending` lists the dry array inputs,
  unique directories and resource estimates.

## Observations

* `horizontal` gives unsigned outward exits, signed changes from 28 µs,
  F, B and errors in mm at physical height ±`height` ℓ. Trace kinds,
  extra intervals and ambiguity flags are separate per flank. `vertical`
  gives each Cartesian trace at outward x/ℓ with interval edges, width
  and center in mm. `secant` gives outward difference in mm and angle in
  degrees. `apex` gives signed x, y, x uncertainty and the competing
  y envelope in mm.
* `trace` and `aligned` give mean extent r in ℓ, core slip in µm, F and
  B in mm. Suffixes 002 and 020 give the old transverse r and longitudinal
  s measures in ℓ at the two phase levels. `joint` distinguishes actual
  outward station and interpolated slip and travel in µm at each target.
  `growth` compares axial, arc and connected Cartesian growth in ℓ.
* `moments` carries the clipped Cartesian window and full normal
  integrations, 19B.2 even and odd parts, masses in mm², support in m
  and heights and offsets in mm. `band` and `stations` use the same
  native feet for phase relative to preparation and to 28 µs, |A|,
  total absolute change since 28 µs, last two absolute half changes,
  their sum and absolute net step change. `equal`, `area` and `slip`
  weight ds dz by 1, J and 1/J. Station `inside` is the fraction within
  d ≥ .020. `feet` evaluates the exact requested normal including both
  DG traces. `moving` lies .25 ℓ behind the guide trace front, with
  requested and actual signed ξ/ℓ separate. Normal z and Cartesian y,
  widths and integration discrepancies are in mm.
* `drive` compares upper and lower normal points at .25 ℓ and half
  means over 0–.5 ℓ, with x and ξ in ℓ. The shear and diagonal terms,
  return, E, applied mode, induced elastic change and change in negative
  return are MPa in suffixed columns. The lower-minus-upper drive
  split and `drive_*` changes versus neutral use Kf as the unit. `weak`
  checks the assembled reaction, free rows and stage matching. `rows`
  retains both cell patches, individual AT1 terms and tolerance in J/m,
  normalized reaction, lower-bound status and coefficient increments.
* `clocks` separates labels already formed at 28 µs from those first
  activated later. It integrates the entire native support on each end
  with ds dz/J. First and last are absolute ξ in ℓ. Slip is integrated
  over ds, absolute is the integral of |A|, motion is cumulative
  absolute change since branching, and inside is its fraction in
  d ≥ .020. The two heights use new phase and motion, respectively.
* `decisions` gives per-control values. `plus`, `neutral` and `minus` are
  absolute measurements. `positive` and `negative` subtract the matching
  neutral. `odd` is half the difference and `common` the average minus
  neutral. Lengths and errors are mm, angle columns degrees. Registration
  is a time, r or core. For F and B, x is the positive height ratio,
  for secants it is the outer abscissa ratio. `responses` groups by
  control set and retains the range, maximum neutral flat signal,
  maximum propagated error, threshold and signed outcomes. `p-f` first
  subtracts the same flat quantity within each control. `empirical` uses
  available pairs, `main` also requires grid 3, grid 4 and half step,
  `full` additionally requires q and both warps. Apply the coverage
  qualifications in the review before interpreting these columns.
