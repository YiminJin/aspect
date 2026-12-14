# Proposed guard for prescribed crossings

**Finding.** The present limiter cannot enforce a specified unloaded
entry when the active source ratios exclude zero. This is a reproducible
failure of that proposed extension. It does not prove a defect in a
co-moving material profile with unchanged parcel compliance. The ordinary
coupled test supplies no independent stationary spatial phase source.

## Smallest input

`production/entry.inc` calls the existing
`reconstruct_native_strain_and_shear` on private local data. Use a
straight plane, no relaxation, slip or native remainder, and a fixed
receiving site with $H=3$, $a=.015$, $Z$ shear component .020.
Supply the exact change of the resolved component to the donor value
and the bounds calculated by the actual `ConjugateBounds::include`.
The scalar diagnostic uses $G=10$ Pa. The C++ call tests dimensionless
strain, using the actual material's own inversion for phase.
The results are in `diagnostics/entry.csv`.

| Donor H | Donor a | Mobile component | Before bounds | After bounds |
|---:|---:|---:|---:|---:|
| 3 | .015 | .020 | .015 | .015 |
| 1 | .005 | .010 | .0075 | .015 |
| 0 | 0 | explicitly supplied 0 | −8.7e−19 | .015 |

All supported donors have $a/H=.005$. The intact donor supplies no
conjugate bound. Both ends of the allowed interval are therefore .005.
The last row changes the receiving spring inventory from zero to
.000375 J/m³ at 10 Pa. Its signed exchange would be −.000375 J/m³.
A direct check against zero at $10^{-10}$ fails. The second row shows
that just including zero in the bounds would still require checking
the positive-profile law over both directions of motion.

## Separate proposal for review

Keep this as a failing test for **extending** support. For an explicitly
prescribed profile, distinguish a known unloaded incoming parcel from
an unknown exterior. If the author selects zero content for new entries,
supply it directly on those characteristics, and ensure the admissible
interval contains it. For supported crossings the physical carrier must
determine the bounds. For example, a Z law would bound the transported
mobile component before multiplying by receiving F. Its traction need
not stay inside the source traction range. A traction-preserving law
would instead charge its own exchange. If those choices or their work
sources are absent, report the unsupported transition before settlement.
Neither option authorizes deleting loaded strain on exit. Retain the
two signs, the compatible positive test, the unloaded donor and the
full moving-profile energy check when qualifying any future change.
No change to the existing limiter is included.
