# Stage 20C.7 prospective experiment

Pinned at c6fee518c177ea2b2d39d5621173c1fe38b5e5c1. Preserve the 20C.6
archive, 36 × 24 independent FE plane, supplied curve, loading knots,
TR-BDF2 stage equations, observers, SI limits and formation search.
The original replay and archived five groups are controls only. Do not
read them in a step selector. No production or sustained growth change.

## Loading from an immutable state

* Propose equal subdivisions of each original interval with a 3.90625 ns
  ceiling (4 or 32 pieces). Compare one step with two complete half
  steps starting from the same parent. Use actual endpoint values, with
  no extrapolation. Take the maximum over established sections of
  |ΔV| / (1e−8 m/s + 1e−4 max(|V₁|, |V₂|)), over any new sections of
  |ΔV| / (1e−8 m/s), and over sections of |Δf| / (822 Pa).
  Aim for one in external comparisons. Use **0.25** internally for
  safety. Also report the old absolute and 1e−5 relative diagnostics.
  This is a test of an estimator, with no change to physical acceptance.
* On passing a paired check use the two halves. On failure discard the
  proposal and recursively check both halves, carrying only the accepted
  left history into the right. Stop and save on a failure at depth 10.
  Check both stages of every solve including discarded branches.
* Compare pairing every proposal with screening on **any** strict
  moving-row change (previous endpoint to g, g to e), plus the first
  and every eighth base proposal per knot and the last. Pair all children
  of failed trials. Before a flagged proposal, check an unpaired
  predecessor while still retaining its parent. On failure discard both,
  correct the predecessor, then rebuild the proposal. Otherwise keep
  the predecessor intact. In the instrumented window shadow-test all
  other unpaired proposals without using the scores. Count avoided
  solves, misses, low scores on flags and retries below one. Compare
  retained steps with fresh finer same-parent solves near transitions.
* Start with intervals 82–86, including two lead intervals. Evolve the
  3.90625 ns and independent 1.953125 ns (.31 offset) prefixes from zero.
  Compare their arrivals and the buffer. If necessary extend upstream
  until inherited disagreement is identified. Use the same first parent
  for both candidates and an independent finer integration. Also use
  a shifted grid with an independent history. For validation use
  128 subdivisions per 125 ns and twice that density at offset .31,
  preserving original knots. On both, bisect any moving-row change
  down to 1/128 of the nominal validation spacing. These controls never
  use the paired estimate. Report their finite spread. Test common times
  and solve anew from the preceding reference endpoint at intermediate
  clocks. No interpolation. Distinguish local defects from inherited
  differences and tests with the same initial state.

## Consequence

Prefer the screened rule only if it passes the independent tests and
does not miss above-safety proposals. Otherwise prefer checking every
step. If neither qualifies, advance the better history (smaller worst
mixed discrepancy subject to traction and physical checks) and an
independent control conditionally. If successful, run from zero and
check the whole ramp. Carry each through 5.71875 µs, its own search
and the fixed 20C.6 four-piece retry at nominal 64 through 5.75 µs.
Compare nominal 32 as cost permits. Keep both published verdicts and
the 20C.6 matched-interval test including positive growth, overlap,
ordering, holds and reaction bounds. Check support, origin, local and
peak speeds, age, slip, work, decisions and cost. Use independent
aligned and shifted activation references. At most four numerical
workers, one thread each. No blanket 512 ramp.
