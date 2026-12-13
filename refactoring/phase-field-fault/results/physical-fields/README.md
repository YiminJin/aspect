# Physical fields at ASPECT consumers

The starting point was `fe1c3b01605cb3bddbe80b6e709925484286698c` on `experiment/nodal-cohesive-friction` with a clean tracked tree. The earlier consumer audit and untracked plans, inputs, checkpoints and results were left in place. [Reproduction commands and build identities](REPRODUCE.md) cover the original failure, each local change and the final regression.

## Temperature and the stored velocity

The stored Stokes unknown is the correction $w$. For a stationary lift, $u(x)=w(x)+u_{ref}(x)$ in m/s. Use the FE vector and time already chosen by each caller. Use $D=\mathrm{sym}(\nabla w+\nabla u_{ref})$ for thermal material inputs. ASPECT handles mesh velocity separately. No second solution vector is needed. Stokes, relative slip, spin, heating laws and acceptance are unchanged.

The 128 × 4 patch spans [−62.5,187.5] × [0,125] m. The positive plateau has $u=(-2.5,4.330127019)\,10^{-10}$ m/s. The thermal tests use constant $C=\rho c_p=4\,125\,000$ J/(m³ K), zero expansion and zero conductivity except for the SUPG control. The separate Python reference integrates the tabulated AT1 profile with five-point Gauss quadrature on each interpolation interval. It evaluates the normalized profile at the physical point, including the shear layer. The production integral uses eight points. At the first old DG sample (−62.2798795598,34.7719270431) m, both the current velocity and thermal material input were zero. Both now give $(2.5,-4.330127019)\,10^{-10}$ m/s.

**Direct actions.** The private test plugin calls the ASPECT assemblers and inspects the actual local blocks before constraint elimination. Each row below is a source, with sign from RHS minus matrix action divided by $C\Delta t$. The first step lasts $10^7$ s. Both layouts gave the same results to the indicated accuracy.

| Input and observable | Independent value | Old | Measured |
|---|---:|---:|---:|
| Positive plateau, Q2 cell center test, CG, K m²/s | +6.781684028e−9 | ≈0 | +6.781684028e−9 |
| Same test, DG | +6.781684028e−9 | +3.70e−19 | +6.781684028e−9 |
| Same test with correction (+3.5,−1) × 10⁻¹⁰ m/s | −2.712673611e−9 | −9.49436e−9 | −2.712673611e−9 |
| Inflow, four right faces together, K m²/s | +3.125e−7 | 0 | +3.12499999999984e−7 |
| Cross-rank here / neighbor rows at (62.5,15.625) m, K m²/s | +1.15024916e−8 / −1.53168501e−8 | 0 / 0 | +1.15024916e−8 / −1.53168501e−8 |

* For $T=300+x$ K with $x$ in metres, the center test vanishes on the boundary. Its integral is $4\Delta x\Delta y/9$, so the action is $-u_x4\Delta x\Delta y/9$ for the unit gradient. Diffusion of the linear field vanishes on that test. At (141.6015625,15.625) m the mixed result distinguishes retaining only the correction, replacing it with the reference and adding the reference twice. Doubling gives a positive source of +4.06901e−9.
* Wall action sums the boundary block change on 300 K. The prescribed trace is 310 K. The analytic value is $-125u_x(310-300)$. All four segments gave +7.8125e−8 each.
* For the interior jump let $v=u\cdot n$ point from here (300 K) to there (310 K). Applying the four blocks to the constant traces and summing the tests gives $-10\int\min(v,0)$ here and $-10\int\max(v,0)$ there. Each sample drives only the receiving side. The crossing above changes direction within the three-point rule. The volume terms vanish. On a plateau the pair sum $-10\int v$ equals net inflow through the remaining exterior of the pair by constant velocity and opposite integrated normal flows. Both directions passed. The mesh gave 892 unique pairs, including four crossing the two-rank partition. Neighbor material velocity was checked separately after reinitialization.
* At the second step with time-dependent drift, the first negative-plateau sample had old, older, averaged material and current x velocities of 6.5, 6, 6.25 and 7 × 10⁻¹⁰ m/s. The entropy residual checks the absolute value of the temperature difference quotient plus the averaged velocity dotted with the averaged gradient. The uncapped $\alpha=1$ entropy viscosity inverted for the physical maximum gave 8.025599012e−10 against 8.025599918e−10 m/s. Unanchored pure-advection SUPG hit 1000 iterations on both builds (residual 6436.108 against 1.384791 and 14974.23 against 1.221785). The active SUPG control uses 0.02 W/(m K) and fixed $300+x$ on all sides. At the negative plateau the streamline coefficient $h(\coth Pe-1/Pe)/(4C|u|)$ was 922.578258487 as predicted, with $Pe=h|u|C/(4k)$ and cell diameter $h$.
* When fixed temperatures are disallowed on outflow, the FE top sample changes from $w_y=-10^{-10}$ to $u_y=+3.330127019\,10^{-10}$ m/s on the positive plateau. The midpoint temperature constraint disappeared there and stayed on the opposite inflow. The right manager already supplies $u_x=+10^{-10}$ m/s. Its outflow stayed unconstrained. A second lift would give −1.5e−10 m/s.
* The independent convection ceiling $0.00512\min(\Delta x,\Delta y)/(2\max|u|)$ was 10⁷ s, followed by 5 × 10⁶ s to termination. Total slip reached 0.015 m, age stayed at 8 × 10⁶ s, phase at 0.35 and physical stress at zero. Written velocities and pointwise strain rates agree with the analytic profile. All accepted composition blocks, patch records and compression reports matched the starting executable on the six shared thermal cases.

**Written temperature.** The characteristic stays at constant normal distance in simple shear. The expected interior change is $-u_x\Delta t$ for the unit gradient. All sampled values on 140–175 m and 30 < y < 100 m gave +0.0025024414 K for CG and DG against +0.0025 K (previously zero). The mixed value was −0.0010070801 K against −0.001 K. In the separate wall run the integrated finite-step change was +3.125519 K m² from cellwise Q2 Simpson integration. The DG change ranged from −0.01889 to +0.11447 K. The local undershoot is retained. The finite-step check tests direction and scale separately from the initial source.

![DG temperature change and characteristic prediction](temperature.png)

*Temperature change in mK after 10⁷ s along y = 46.875 m. Each marker is one two-rank DG cell center. The curve uses the independent characteristic. The reproduction instructions include the command to regenerate this figure.*

## Velocity observations and heat flux

The residual is data minus model. Constant data equal the positive plateau vector. For the earlier observer at (150.390625,125) m the residual magnitude was 5e−10 m/s. The new residual is zero there and the signed mismatch on the opposite plateau is (−5,8.66025404) × 10⁻¹⁰ m/s. Quadrature uses three Gauss points per face for boundary statistics and the corresponding volume rule for mobility. The ordinary velocity statistic uses four Lobatto points.

| Full top or mobility measure | Expected | Written |
|---|---:|---:|
| Minimum / maximum / RMS, m/s | 0 / 1e−9 / 4.770110994e−10 | 0 / 1e−9 / 4.77011099e−10 |
| Minimum / maximum / RMS, m/year | 0 / 0.031556952 / 0.0150530164 | 1.63e−18 / 0.031556952 / 0.0150530164 |
| Drift volume / surface RMS, m/s | 5.520475227e−10 / 4.787883862e−10 | 5.52047523e−10 / 4.78788386e−10 |
| Drift mobility | 0.867295598 | 0.867295598 |

The previous left maximum was zero against 5e−10 m/s. Mobility was undefined with zero correction and one with the drift. The new measurements cover all walls. Enabling the diagnostic suite produced identical accepted compositions, rates, ages, slip, compression and Newton decisions to the quiet case.

Outward advective power per metre of thickness is $\int C T u\cdot n\,ds$ (ASPECT labels the column W). For 300 K the initial and positive-step right totals were −38.671875 as predicted. For initial $300+y$ K with fixed right temperature, the advective part is −46.728515625. The consistent boundary flux adds $-C u_y 125\Delta x/6$ from the volume equation because the summed right trace basis integrates to $125\Delta x/6$. The initial time derivative and net diffusive term vanish. The total −46.8011954 agrees with the three-point Lobatto face check and separate volume correction. Both old right totals were zero.

## Accepted deviatoric stress

At the initial pure shear with $p=2$ Pa, $u=0$ and $\tau_{xy}=+8$ Pa, both generic shear components were zero and the generic invariant was 1.15470052 Pa on both layouts. This is the viscous answer from zero strain rate and the plane-strain deviator of $pI$. The compression-positive shear would be −8 Pa. The previous mature named shear already gave +8 Pa. The cohesive material returned before filling named outputs and offered none.

The selected named components now read the indexed accepted DG compositions before either material branch. The tensor utility forms $\sqrt{-I_2}$ for a plane-strain deviator at the evaluation point, with $\tau_{zz}=-\tau_{xx}-\tau_{yy}$. No pressure or stage response enters the output.

| State | Independent expectation in Pa | Written in Pa |
|---|---|---|
| Both routes, pure shear | xy +8, zz 0, magnitude 8 | +8, 0, 8 |
| Both routes, in-plane (3,4,8) | zz −7, magnitude √101 | −7, 10.04987526 |
| Mature, 25 ms, initial pure shear | midpoint 7.529411765, endpoint 7.058823529 | xy 7.058823586 |
| Ordinary periodic shear, viscosity 4 Pa s and gradient 2 s⁻¹ | generic xy −8, magnitude 8 | −8 in both tensors, 8 |

For the mature control $r=G\Delta t/(2\eta)=1/16$ with $G=100$ Pa and $\eta=20$ Pa s. The prescribed rate is 10⁻²⁰ m/s. At negligible strain the midpoint is $T/(1+r)$ and the endpoint $(1-r)T/(1+r)$. Initialization uses 10⁻⁵ s only for the mechanics coefficients. A 10 Pa change of normal load shifts the mature pressure by 10 Pa (5.9999 to 15.9999 Pa initially for nonzero trace). On the cohesive control the initial pressure was changed from 2 to 12 Pa via the adiabatic datum. All five stress fields stayed identical.

For the stationary signed curve at 10 ms the incoming shear vanishes. The maximum absolute endpoint xy exceeded 3742 Pa. The independent projection uses all 36 native samples per cell, the exact Q2 mass and 128 separate cell identities. The largest raw-to-projected difference was 9854.645 Pa on this deliberately coarse case. The accepted samples agreed with evaluation of the independent polynomial within 2.92e−11 Pa. All five written point fields agreed within 0.000654 Pa, including a 5040.817 Pa xy jump. The repeated step ran twice and reproduced the clean native, DG, nodal, age and named endpoint records. All three incompatible selections failed during parsing on both routes and layouts before any VTU was written. The generic postprocessors and their release formulas are unchanged.

## Error budgets and limits

* Use absolute bounds for zeros. The binary64 thermal checks allow 5e−19 m/s and 1e−19 s⁻¹ for sampling, 1e−18 K/s for the residual and 2e−17 K m²/s for a row after subtracting the large transient terms (3e−17 for the pair). SUPG allows 1e−6 on its coefficient. Inverting the viscosity uses the Float32 field range and allows 1e−15 m/s. Two Float32 temperature roundings near 475 K allow 6.2e−5 K. The inflow response window 2.9–3.4 K m² uses the initial scale and a displacement of 0.0025 m across a 1.953125 m cell.
* Statistics use 6e−9 relative and 2e−19 absolute in SI before annual scaling by 31556952 s. Surface vectors allow 1e−16 m/s, with 1e−23 m/s on the matching plateau. Uniform stress and pressure allow 1e−6 Pa and near-zero velocity 1e−10 m/s. The nonfault solver check allows 2e−5 Pa. Nonuniform fields allow a Float32 relative unit of 1.2e−7 plus twice the existing cohesive projection roundoff budget, $2\times4096\epsilon\times2500$ Pa.
* The VTU reader checks the piece inventory and keeps separate cell patches. Face actions use one owner per pair. The balanced patch has no split faces. Coarse/fine resampling after reinitialization and the conduction-dominated face-flow decision were traced in source without a separate numerical isolation. The hanging stress transport check covers a different operator. No fixed-mesh restriction was relaxed.
* The heat checks exercise the ordinary consistent boundary flux and advective power. Robin, prescribed flux, alternate thermal formulations, moving meshes, Darcy transport and heat production were not independently tested under a lift. Total or principal fault stress, topography, dissipation, shear heating and new traction definitions remain outside this work.
