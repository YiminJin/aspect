# Independent review and response

A separate read-only reviewer examined the snapshot closed at
06:09 UTC, before the last duration tests. The reviewer used
serial Python, NumPy and SciPy with no imports from this
benchmark. This review covers the two nominal FE paths to
31 µs, private ASPECT from 8 to 13 µs and six-point mesh48
from 8 to 13 µs. It includes 2,562 physical stages.

## Reconstructing the challenge

1. Decode the ten significant bytes of the stored extended
   values, undoing the mirrored exclusive-or where present.
   Check continuity of phase and history at every block.
   Locate material by positive compliance and finite birth.
   Reintegrate V and both loss powers separately at g and e.
   The largest slip-increment gap was 3.30 × 10⁻²⁴ m. The
   largest integrated loss gap was 1.87 × 10⁻¹⁷ J/m.
2. Difference the last native ramp record and the 172 native
   hold pairs. Both stage powers, partial work and cumulative
   wall increments are zero. Reintegrating the powers gave
   discrepancies of 6.78 × 10⁻²¹ J/m at g and 8.58 × 10⁻¹⁹
   at e. Native bulk release was 101.9845758 J/m, with signed
   obstacle plus numerical supply 0.00013661921. The longer
   nested FE observation to 31 µs gave 386.22026346 and
   0.00007261281 J/m respectively.
3. Evaluate the tensor-product Bernstein basis on the analytic
   guide. Reverse both cell indices and local coefficients for
   x < 0. Check all traces at the join. Search each guide and
   cell segment in 128 subintervals, refine crossings by Brent's
   method and integrate arclength. The independent examination
   uses a scan. The benchmark also checks all monotone pieces
   and compares with subdivision bounds.
4. Intersect the later births, passing positions and both
   lifetime thresholds. Sum station weights separately for
   each side. The following measurements agreed on both sides
   to the precision shown, in mm.

| Per side | Native and coarse 13 | Nested 13 | Mesh48 13 | Nested 31 |
|---|---:|---:|---:|---:|
| Connected 0.020 | 94.343856 | 94.343771 | 94.711857 | 128.744594 |
| Fresh signed ≥10 nm in bend | 38.611789 | 38.611789 | 39.525932 | 70.503266 |
| Same on later births | 6.665937 | 6.665937 | 8.284592 | 38.557414 |
| Later births passing jointly | 0 | 0 | 0 | 3.119702 |

The four-trace minimum at the 48 × 32 entrance increased from
0.01995533 to 0.02007713 over (12.55, 12.60] µs. The nominal
intervals were (12.70, 12.75] on coarse and in ASPECT and
(12.70, 12.72928932] on nested. The nested second marker passed
in (29.3232233, 29.375].

## What changed after review

The review distinguished sliding material ahead of the contour
at 13 µs from the actual overlap later. The two nearest new keys
are 899 and 1472. Their |x| is 125.716930 mm and arclength
125.721306 mm. They first passed jointly on accepted endpoints
in (29.625, 29.75] on coarse and (29.625, 29.6982233] on nested.
The first passing nested internal sample was at 29.6678932 µs.
At 31 the 22 later-born passing stations on each side span
125.721306–128.708118 mm. Their nested fresh slip is
2.300243–2.769750 µm and their friction 0.04227982 J/m.
The review prompted an explicit overlap diagnostic for every
history and a longer native check.

Two distinctions in the draft required clarification. The
incorrect incoming velocity would add 3.162913 J/m at g versus
3.817973 J/m at e on the first nested step. Also, at 13 µs
friction over all 156 later births per bend is 0.000792001 J/m
on nested. Only 0.000561724 J/m belongs to the 42 passing
10 nm. The updated work and birth tables separate both
quantities.

The reviewer confirmed the recorded Newton failures. The
review supports advance over the examined finite interval.
Continuum convergence, general reliability of the starting
guess and attribution to curvature remain open. Subsequent
extensions undergo the archived checks and are outside this
reviewer's snapshot.

## Check of the extension after the review snapshot

A second calculation on the completed package reads the raw
block endpoints, station table and cumulative station ledgers.
The standalone terminal check imports no project code. It
converts both tensor-product DG polynomials to powers,
scans 512 subintervals per piece, brackets the first exit
and evaluates arclength by adaptive quadrature. The analytic
curve and all station positions agree to 10⁻¹⁴ m. This is a
sampling challenge. The primary component calculation also
handles tangencies and isolated incidents explicitly.

The check covers 16 separate side and endpoint combinations.
At 13 µs no newly born section passes jointly. At 31 µs
the private simulator after its independent late formation,
the matched-clock FE path and the nested FE path all give
22 later-born passing stations on each side. The two 44 µs
FE endpoints both give 297, with weight 40.27104378 mm per
side. Direct integration of friction on this set gives
1.39340112 and 1.39335837 J/m per bend. The independently
computed fronts agree with the recorded ones to 10⁻¹² m.
This supplement does not extend the read-only reviewer's
scope or qualify the failed half-margin test.

The extended check also starts with the ASPECT text export at
the stop. Using 45-digit decimal arithmetic on the printed
powers and times, it recomputes both partial and endpoint losses
for 330 pairs. After block 14 it reads the independent search
and its continuation. All 660 hold-stage wall powers and all
partial wall increments are zero, and the cumulative wall
ledger is constant. The largest discrepancy in a frictional or
radiated increment is 8.15 × 10⁻²⁰ J/m or less at g and
1.56 × 10⁻¹⁸ J/m or less at e. The raw storage changes plus
the two losses sum to +0.000251429906 J/m at 31 µs.
The largest gap in any cumulative energy term or net supply
at the 16 block endpoints compared with the separate field
and station reconstruction is 4.89 × 10⁻¹² J/m. The printed
records have their original precision. Extra arithmetic
digits only limit rounding in this check.
