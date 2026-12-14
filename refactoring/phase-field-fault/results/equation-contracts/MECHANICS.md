# Stage 4A mechanical verification

[Working equations and call paths](../../IMPLEMENTATION.md#working-equations-for-fixed-frame-sections) · [normal tests](../../../../unit_tests/fixed_fault.cc) · [commands](mechanics.sh)

The existing equations survived the fixed-frame checks. No production edits. In particular a common work pairing does not imply a common transverse solution. Use [Stage 1 rational elimination](../transverse-mechanics/DERIVATION.md) for the reference and [Stage 2 independent sections](../stationary-sections/PROPOSED_THEORY.md) for nonuniform data.

## What the two new Catch cases exercise

Two unit thicknesses, a unit line, G = 10 Pa, η = 10 Pa s, Δt = .5 s, parent shear .3 Pa, H = (1,3), β = 1 Pa s/m. Bulk work per unit fault area includes the internal load, Δt Σ tᵢ ∂ₙuᵢ. Excess is the endpoint spring energy above that of the proportional field at the same integrated a. All values in SI.

| L input (parent a) | velocity gradients | q | t | V | work | excess |
|---|---|---|---|---:|---:|---:|
| compatible (.005,.015) | .1,.2 | .05,.15 | .34,.34 | .2 | .051 | 0 |
| forced (.005,.015) | .074,.226 | .036,.168 | .316,.356 | .204 | .05192 | .00024 |
| incompatible (.006,.014) | .096,.204 | .046,.154 | .34,.34 | .2 | .051 | 1/150000 |

The inputs are prescribed point gradients. These are operator tests, not a wall-value solve. For R0 the independently forced gradients .07125,.22875 give driving shear .3825,.6975 Pa. With χ = (.25,.75) m⁻¹ the zero-storage answer is V = .275 m/s, q = (.06875,.20625) s⁻¹, t = (.245,.285) Pa. The common force jump is .04 Pa. The finite R comparison would give .204 m/s on the forced patch.

Each rank integrates one layer on two ranks, both on one. The imposed affine perturbation 1.3 d to each L gradient produces V = .204 + d for d = slope × (2x−1). The .18 case retains local counter-slip, .42 reverses line speed. Both laws include the positive pair (.024,.384). With the same two-point area rule the weighted R0 mass is exactly the Q1 mass, as the two densities sum to one and the rule integrates products through degree three. Independent power is (V₀² + V₀V₁ + V₁²)/3 W/m here. The positive pair gives .052416 W/m. Lumping adds .0216 W/m. The forced L friction work is .020808 J/m². Slip work and applied work are distinct.

Maximum absolute discrepancies across layouts against closed forms (double evaluation, rounded up) follow. The new tests enforce the 10⁻¹⁰ SI absolute part of the 10⁻¹⁰ + 10⁻⁹ relative budget even at nonzero references. Existing gates stay as written.

| Operation | Absolute errors |
|---|---|
| L point q, t, endpoint a and stress | 5.56e−17, 5.56e−17, 2.78e−17, 1.12e−16 |
| Scalar spring, off-axis tensor, unresolved energy, work | 1.31e−18, 0, 2.05e−18, 6.94e−18 |
| L nodal speed, common friction power | 1.12e−16, 2.09e−17 |
| R0 q, t, balanced row, held reaction and free row | 2.78e−17, 2.78e−17, 1.65e−17, 3.47e−17, 2.64e−17 |
| R0 negative derivative, unsolved (.235,.265), direction (−.4,.7) | 2.27e−14 |

The held pair (.235,.295) leaves +.0225 Pa m on the left, zero on the right. Centered steps 1/64, 1/256, 1/1024 at fixed parent also give these maxima in the existing 21 L / 11 mature probes, with a nonuniform (−1,1) perturbation. L differentiates the eliminated transfer and point response. R0 differentiates the original signed rows. The Stage 1 negative controls miss by .06 Pa m (unweighted), .00512821 m²/s (lumped) and .00148 J/m² (wall only).

| Step | L q | L t | L V | R0 row |
|---|---:|---:|---:|---:|
| 1/64 | 6.11e−16 | 2.23e−15 | 8.89e−16 | 2.23e−16 |
| 1/256 | 2.89e−15 | 1.64e−14 | 1.34e−14 | 1.67e−15 |
| 1/1024 | 1.38e−14 | 1.96e−14 | 2.40e−14 | 7.11e−15 |

The exact rational table and [nonuniform operator replay](../stationary-sections/tables/production.csv) reproduced byte for byte. Peak physical layout difference was 4.45e−16 in Stage 1 and 7.78e−16 in Stage 2. Stage 2 reference checks differed by at most 1.39e−13, the operator replay by 2.38e−14. Both ranks contribute active data. The static dashpot pilot had ≤2.75e−14 tangent error and ≤1.67e−16 J/m work defect.

## Coupled checks and independent baselines

- Release Catch passed 3513 assertions in 85 cases, up from 3422 in 83. The focused 18 cases passed 346 serial assertions and 418/419 on two ranks. The per-rank counts include local samples.
- 98/98 CSVs matched byte for byte across the matched executable pair. These include short curved mature and signed accepted trajectories. Mature resume and negative identity controls, signed 10–20 ms resume, stationary signed mirror, repeat, one/two ranks, phase handoff and the hanging patch passed. The phase handoff wrong-stage controls separate incoming mechanics from endpoint publication.
- Mature Picard full and damped inputs on two ranks took six and five corrections, reaching scaled free errors 1.23e−17 and 6.63e−18 with +.00618973794291 Pa m prescribed force. Blocked and fractional rows retained their original outcomes. Mature coupled Newton, restart across solvers, speed floor, retry, pressure closure and lifecycle passed. Stage pressure was 102 Pa at midpoint versus 106 Pa at endpoint for the 0.1 s input (860 Q8 rows, zero pressure error). After veto the 0.05 s comparison gave 100.75 versus 102 Pa and at most one ulp from clean. L recovery and shorter retry are checked in the moving experiment.
- Both CTest runs passed 12/13. The unchanged `pressure_constraint` difference begins on statistics row 20 (76.1249075 versus 76.1249100). Compared and reference tables match the archived control separately. Translated mature Picard still stops at the minimum speed. Neither discrepancy was used to alter the checks. No BP3 or growth run.

## Optional exact discrepancy log

Catch rounds very small differences to zero. To print the arguments to the existing assertions without changing the checkout, run the following in the reproduction shell with `PYTHONPATH=$g` exported. Only the scratch test object changes. The first column is the assertion line number.

~~~bash
python3 -B - "$b" "$w/gaps" <<'PY'
from pathlib import Path
import sys
from link import relink
def measure(source):
    lines = source.replace('"common.h"', '"'+str(Path('unit_tests/common.h').resolve())+'"').splitlines()
    for i, line in enumerate(lines):
        if 'TEST_CASE("Finite cohesive layers' in line:
            start = i
        if 'TEST_CASE("Fault Newton tests' in line:
            break
        if 'start' in locals() and 'CHECK(std::abs(' in line and ' < 1.e-10);' in line:
            # Keep the expression inside a single statement (unbraced loops).
            quantity = line.split('CHECK(')[1].split(' < 1.e-10);')[0]
            lines[i] = 'do { const double gap = '+quantity+'; std::cout << "gap '+str(i+1)+' " << std::setprecision(17) << gap << std::endl; CHECK(gap < 1.e-10); } while(false);'
    return '\n'.join(lines)+'\n'
relink(Path(sys.argv[1]), Path(sys.argv[2]), {"unit_tests/fixed_fault.cc": measure})
PY
for n in 1 2; do
  mpirun -np "$n" "$w/gaps/aspect-release" --test 'Finite cohesive layers*,Cohesive and mature sections*' > "$w/gap-$n"
done
awk '/^gap /{if ($3>m[$2]) m[$2]=$3}END{for(i in m) print i,m[i]}' "$w"/gap-* | sort -n
~~~
