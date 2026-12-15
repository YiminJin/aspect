# Spatial comparison at 55 MPa

**Carry the station reaction for this fixed band.** Integrating the station
law at x=0.68796535 m to t=0.298828125 s gives 25,764 µm of signed slip
under the reconstructed rule. The elastic inventory at that location
changes by only 10.66 µm. The label has zero weight in the cut ages.
At x=0.68988281 m, which enters a cut age with weight 0.3842, the same
comparison at 0.326171875 s gives 13,438 versus 8.89 µm. Both are on
the 16-column, Q4, 256-label mesh. Across all seven noncollocated
configurations the greatest mismatch per run ranges from 765 to 25,754 µm
for the reconstructed rule and stays below 0.000028 µm for the carried
rule. Adding stations alone fails to cure the problem. At N=16 and Q4
the largest mismatch is 18,493, 25,754 and 23,240 µm with 128, 256
and 512 stations respectively.

![Station slip and spatial errors](spatial.png)

*Panel A compares cumulative signed station rate with elastic inventory
change using 16 columns, Q4 and 256 labels. The carried residual lies
on the zero line at this scale. B and C compare mechanical reaction and
material age against the N=64 collocated reference over the entire line
and time interval. Open orange markers show reconstruction from cuts and
filled green markers the carried rule.*

### Against a finer coupled solution

Each pair below gives the RMS error with reconstructed then carried
reaction on the same physical line. U is the mechanical inventory change.

| N / order / labels | U (µm) | Mechanical reaction (kPa) | Age (ms) | Material reaction (kPa) | Integrated station rate (µm) |
|---|---:|---:|---:|---:|---:|
| 16 / 4 / 128 | 0.443 → 0.433 | 389 → 389 | 88.6 → 32.9 | 370 → 179 | 876 → 0.232 |
| 16 / 4 / 256 | 0.436 → 0.394 | 375 → 384 | 83.1 → 11.2 | 357 → 159 | 1,200 → 0.203 |
| 16 / 4 / 512 | 0.398 → 0.394 | 368 → 386 | 109.2 → 8.09 | 351 → 159 | 1,111 → 0.202 |
| 16 / 8 / 256 | 0.303 → 0.276 | 248 → 229 | 31.9 → 11.0 | 228 → 158 | 188 → 0.212 |
| 32 / 4 / 256 | 0.275 → 0.253 | 272 → 249 | 30.5 → 13.2 | 239 → 71.8 | 346 → 0.089 |
| 32 / 8 / 512 | 0.112 → 0.106 | 124 → 117 | 12.9 → 10.7 | 112 → 79.8 | 114 → 0.074 |
| 48 / 8 / 512 | 0.060 → 0.057 | 71.8 → 69.1 | 7.47 → 7.77 | 72.0 → 56.2 | 27.4 → 0.043 |

The mechanical improvement is conditional. At N=16 Q4 and 256 labels,
sampling reaction only on the native cuts suggests a gain from 288 to
159 kPa. Evaluating each solution between cuts instead gives 375 to
384 kPa. At x=0.6875 m the polynomial has a 6.62 MPa jump across a
cell interface at t=0.23046875 s even with carried history. The carried
rule avoids feeding that polynomial back as a material reaction. It
does not repair the mechanical representation. The common-line RMS
absolute section travel error falls from 0.436 to 0.394 µm on this mesh,
and the RMS absolute station travel error falls from 1,200 to 0.203 µm.

The two collocated solutions differ by 0.107 µm in U, 122 kPa in
mechanical reaction and 20.2 ms in age. This measures spatial sensitivity,
without establishing a bound. In particular, the ordering of the finest
age errors is unresolved. Work alone also gives an incomplete picture.
N=16 Q4 and 256 labels gives 666.79 J/m for reconstruction, 668.05 J/m
for carried history and 667.39 J/m for the finer comparator.

### Numerical checks and cost

The independent 32-step replay of the Stage 12B archive differed by
1.01×10⁻¹⁴ m in slip, 7.11×10⁻¹³ m/s in midpoint speed, 0.00883 Pa
in endpoint reaction and 1.11×10⁻¹⁰ s in sampled age at most.
Tightening BDF tolerances tenfold at N=16 Q4 with 256 and N=32 Q8 with
512 labels changed the native RMS answers by at most 3.35 Pa in reaction,
3.42×10⁻⁶ µm in U, 1.45×10⁻⁷ s in age and 0.0062 µm in station slip.
The greatest local change in that slip integral was 0.0852 µm. Switching
the time quadrature from two to four Gauss points changed it by at most
0.000195 µm. The largest cut slip and reduced energy defects were
0.000179 µm and 8.86×10⁻⁶ J/m. These are orders of magnitude below the
spurious reconstructed slip.

At the coarsest standard mesh the carried BDF model took 983 accepted
internal steps and 0.63 CPU s versus 2,994 and 2.32 CPU s for the
reconstructed one. At N=48 Q8 the corresponding values were 1,105
and 9.14 CPU s versus 1,853 and 19.03 CPU s. These single timings exclude
FE condensation and postprocessing and depend on the stiffness induced by
reconstruction. They only concern the adaptive reference algorithm.

## What the independent comparison measures

The supplied `stage12b_time_check.py` provides the Q2/Q1 Schur model and the
adaptive BDF solver. Each spatial discretization and each history rule gets
its own coupled solve. Both use the triangular multiplier on [0, 0.5] s with
an integration break at 0.25 s. The baseline reconstructs the reaction at
the material labels by the cell polynomial through the cut reactions. The
candidate carries the elastic difference at each label. Only the original
label ages feed back to cut friction. BDF relative tolerance is 2×10⁻⁷ and
absolute tolerance is 0.03 times that value in the author's scaled variables.
The controls tighten both tenfold on selected meshes. These solutions are
numerical time references for each spatial model.

### An inventory check independent of the peak

Here U denotes the **change** in ∫a dy since the initial state. Use MPa,
µm, s and J/m. Because F and the band geometry are fixed, the mechanical
identity I − I₀ = U + c f applies at every cut with compatible initial values.
At a fixed label the strain increment integrated through that band is at most
quadratic in x on each cell. Both Q4 and Q8 reproduce it, so evaluation of
this integrated increment at the label gives J(U + c f). The label's elastic
inventory change must therefore be

    U_label = J U − c (f_label − J f).

Independently integrate the signed rate from the label's own instantaneous
friction response and compare ∫V_label dt against U_label. Keeping the label
correction gives d[c(f_label − Jf)]/dt = JV − V_label and hence agreement.
Dropping the correction makes the target J U. The discrepancy then measures
the accumulated incompatibility, including its sign. The label rate integral
is an observer. Its value never enters bulk balance or the work ledger.

Integrate rates at four Gauss points inside each accepted BDF step, splitting
further at output times. A two-point repeat checks the signed label quadrature.
Also compare ∫V dt with U = Lₚ λ − S f directly on the cuts. With D the
tangential weights and D S symmetric, the reduced work check is

    W = ∫ fᵀ D Lₚ dλ − ½ fᵀ D S f.

This identity checks cut work against the integrated BDF work variable.
The full mechanical energy ledger belongs to the Simulator check. Absolute
travel here is ∫|V| dt at the section or station. Integrating the absolute
value of pointwise shear through the band is a different measure.

### Unbiased comparison and its limits

Use N=64, Q8 and 384 labels for the coupled reference. Six Q8 material panels
on each of eight edges place one panel on every active mechanical cell.
At these common abscissae J and the age sampler are identities to roundoff.
Both reaction rules coincide. The N=32, Q8, 192-label case provides a
second collocated check. These are finite spatial references. Peak errors
at the narrow front and accuracy below the separation of the two references
require further investigation.

At 256 shared times t = k/512 s, k=1…256, compare the mechanical fields
within each cell using the degree q−1 polynomial through the mechanical rule.
Use piecewise linear observations between labels with constant continuation at
each end for material quantities. For each observer take an RMS over the
0.75 m trace and then over those times, along with a second RMS on every
other time. The mechanical rule uses eight Gauss points on each of 144 common
intervals split at every cell edge. Material RMS uses two points between
each pair in the union of label locations. Both integrate squares of the
observation differences exactly in space up to roundoff. The reported maxima
sample these common points and times. Speed maxima also sample every BDF
knot and a uniform grid spaced by 48.83 µs. A separate native comparison
samples the reference at each case's own cuts and material labels with their
actual weights. The two traces at every interior cell boundary use positions
1 nm to either side.

## Files and reproduction

* `resolution.csv` gives speed maxima, work, independent integral checks, CPU
  seconds by operation and process peak RSS in MiB. BDF step counts include
  accepted internal steps only. These are offline solves.
* `spatial.csv` gives errors against the finer collocated solution. Fields
  f, u, abs_u are mechanical reaction, inventory change and absolute section
  travel. Fields fl, age, inventory, signed, travel are material reaction,
  age, elastic inventory change and the signed and absolute rate integrals.
  `controls.csv` uses the tighter time solutions on the same spatial model.
* `consistency.csv` separates the largest signed inventory discrepancies for
  all stations and for those contributing to at least one cut age. The
  weight is the maximum coefficient in the age sampler. `traces.csv` keeps
  the pair of traces and the reference at the greatest discrepancy for each
  interior boundary. `snapshot.csv` contains all material locations at the
  greatest baseline discrepancy for N=16, Q4 and 256 labels.

Run at the checkout root with Python, NumPy, SciPy and Matplotlib. Use a
fresh scratch folder for each run. One process and one numerical thread at
a time suffice. The archived numbers and figure use the author's separate
script, selected by default whenever it exists here.

```text
refactoring/phase-field-fault/stage12b_time_check.py
```

The same command also works in a clean checkout. If that script is absent,
the study uses the section model, ODE and archive replay from the time
study. To select that implementation explicitly, prefix the command with
`SPACE_USE_SECTION=1`. It carries the full station reaction in place of
the correction and adds the cut work integral as a passive variable.
Both paths use the same BDF tolerances, quadrature and comparison code.
The different state coordinates affect adaptive step selection and timings.

```bash
g=refactoring/phase-field-fault/results/normal-cut-label-history/space
w=/tmp/label-space-new
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR=$w/mpl MPLBACKEND=Agg
bash "$g/cases.sh" "$w"
```
