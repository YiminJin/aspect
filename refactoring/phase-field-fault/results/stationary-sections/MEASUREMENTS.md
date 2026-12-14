# Verification and interpretation

The [reproduction guide](REPRODUCE.md) gives the meshes, data layout and commands. [Proposed stationary theory](PROPOSED_THEORY.md) derives the balances. Here L denotes the local cohesive response, R the finite restricted candidate, R0 the storage-free restriction and L0 exact zero point stiffness.

## A · Coupled patch

The periodic length is 2 m. The two 1 m layers occupy $-1<z<0$ and $0<z<1$. Divide extensive work by 2 m to compare to Stage 1 per unit area. The lower wall is fixed, the upper velocity is .30 m/s, and the interface is **free**. Both laws start at .30 Pa shear and $(.005,.015)$ recoverable shear. At $m=1$, $\Delta t=.5$ s the independent rational comparisons give the following results.

| Load | Law | $V$ (m/s) | $g_1,g_2$ (s⁻¹) | $q_1,q_2$ (s⁻¹) | $t_1,t_2$ (Pa) | Work (J/m²) |
|---|---|---:|---|---|---|---:|
| Wall | Both | .200 | .100, .200 | .050, .150 | .340, .340 | .05100 |
| Interior | L | .204 | .074, .226 | .036, .168 | .316, .356 | .05192 |
| Interior | R | .204 | .089, .211 | .051, .153 | .316, .356 | .05162 |

The external traction on the internal plane is $t_1-t_2=-.04$ Pa. Omitting its work gives .0534 J/m², wrong by .00148 and .00178 J/m². The difference resides in cohesive storage change (.00024 J/m²) and relaxation (.00006 J/m²). The largest unit-scale L or R error is below 1.73e−15 in the corresponding SI unit. Through $m=64$ the largest discrepancy is 1.39e−13. All exact comparisons used $10^{-10}+10^{-9}|x_*|$. An independent uncondensed weak action on random periodic fields agreed within 1.07e−14. The unloaded zero state remained identically zero.

With the incompatible $(.006,.014)$ local parent, the projected inventory is smaller by 6.66667e−6 J/m² at **every** endpoint through 2 s. The deviation alternates sign, with zero midpoint excess. Halving time twice preserves the amplitude and doubles the rate correction each time. The midpoint method reflects the incompatible component. Projecting the original history would conceal it.

After velocity constraints, periodic identification and pressure pinning, L0 has rank 28 of 31. Largest singular value classified as zero 5.40e−15, cutoff 1.10e−13, smallest retained .01238. The Stage 1 triangular velocity mode gives maximum row action 2.56e−15. Its virtual load is zero to 2.09e−16 in wall motion and −.08 under the internal force in the chosen SI coordinates. The left-null projections of the lifted loads have norms 1.95e−16 and .04. The wall solution is nonunique and the forced system inconsistent. No L0 factorization or solution was used. The R0 patch agrees with both unique Stage 1 restricted answers.

## B · Stationary band

The smooth runs start at rest with zero stress and recoverable strain. The upper tangential velocity is $.30 S(t)L(x)$ m/s, $S=\sin^2(\pi t/2)$, sampled at physical midpoints. The uniform and localized-force cases use $L=1$. The wave uses $L=1+.5\cos(2\pi x/8)$. The localized case adds

$$
b_x=.1S(t)\exp[-(\sin(\pi(x-4)/8)/.20)^2-((z-.20)/.25)^2]\ {\rm Pa/m}.
$$

This is a heterogeneous force with fixed physical scales, without a crack tip.

### B1 · Uniform control

The separate recurrence uses $D=2$ m, $W=.30S$, $V=(B t_n+\kappa W/D-GB U_n/I)/(\beta+\kappa/D+\kappa/I)$, $t_m=B t_n+\kappa(W-V)/D$ and $U_m=B(U_n+hV)$. Reflect both histories. At fixed line resolution, timestep and order, maximum pointwise discrepancies from this solution over the whole history were

| Cells | Law | Speed (m/s) | Midpoint shear (Pa) | Local rate (s⁻¹) | Endpoint strain | Endpoint storage (J/m²) |
|---|---|---:|---:|---:|---:|---:|
| 16 × 8 | L | 1.34e−4 | .0530 | .00952 | .00521 | 1.87e−5 |
| 32 × 16 | L | 1.33e−5 | .0239 | .00255 | .00139 | 2.24e−6 |
| 64 × 32 | L | 9.28e−7 | .00770 | .000644 | .000352 | 1.66e−7 |
| 16 × 8 | R | 2.75e−4 | .0648 | .000516 | .000284 | 6.22e−5 |
| 32 × 16 | R | 2.20e−5 | .0262 | 4.12e−5 | 2.27e−5 | 4.97e−6 |
| 64 × 32 | R | 1.45e−6 | .00794 | 2.72e−6 | 1.50e−6 | 3.28e−7 |

The normal derivative of Q2 tangential velocity is piecewise linear in the normal coordinate. It cannot exactly follow a quartic profile. In particular the fine L uniform run still has a peak transverse stress range of .0127 Pa. A similar range elsewhere cannot establish a physical departure by itself.

### B2 and B3 · Nonuniform loading

At .5 m half-width, inspect the wave near the largest wall-speed gradient ($x=2.01$ m) and near maximum wall speed ($x=.01$ m). For the localized force use $x=4.36$ m near its steepest along-strike slope and $.01$ m far from the center. Positive shear and slip point in the $+x$ direction across increasing $z$. The largest transverse effect need not occur at the largest **along-strike** slope.

![Section histories](loading.png)

*Local law at both sampled sections. Speed and active-band shear range use stage times. Excess recoverable energy uses endpoints. The first point is the compatible zero state. Blue and orange overlap closely for line speed under the localized load. Vertical scales differ between loads.*

At the .984375 s midpoint the following maxima run over the normal direction at each foot. The last three columns in s⁻¹ are the magnitudes of the two signed terms and their sum. The sum is formed before taking a maximum.

| Case and x (m) | $V_h$ (m/s) | $V_{\rm int}-V_h$ (m/s) | Shear range (Pa) | Stress term | History term | Rate deviation |
|---|---:|---:|---:|---:|---:|---:|
| Wave 2.01 | .117655 | +3.80e−7 | .01233 | .02087 | .01994 | .000929 |
| Wave .01 | .145563 | −8.65e−5 | .63104 | 1.62443 | 1.55657 | .067858 |
| Localized 4.36 | .118128 | +5.29e−7 | .01573 | .05531 | .05397 | .001334 |
| Localized .01 | .117882 | +5.15e−8 | .01105 | .01949 | .01881 | .000695 |

The local identity holds using independently integrated $V_{\rm int}$ and $U_{{\rm int},n}$. The wave's maximum instantaneous projection mismatch falls from 9.77e−5 to 2.41e−5 m/s under joint refinement. Its rate deviation is still .0674 s⁻¹ on the separate normal refinement. An exact projected line balance would miss this distinction. With R, the shape holds directly and cohesive traction is uniform within 3.34e−16 Pa in the fine wave run. Its resolved shear varies by up to 1.04 Pa.

Counter-slip was measured as $\langle\max(0,-q\,\mathrm{sign}(V_{\rm int}))\rangle$, separately from $\langle|q|\rangle$ and signed slip. The maximum along-strike mean counter-slip in wave L is .0001662 m/s and the most negative local rate −.00963 s⁻¹. Corresponding narrow-band values are 6.68e−6 m/s and −.000622 s⁻¹. For localized L at .5 m they are 3.25e−6 m/s and −.000128 s⁻¹. These small signals occur even when signed totals are small. The corresponding restricted solutions have no transverse reversal.

### Work check

Totals over 2 s and the full 8 m line, J/m out of plane. Applied body work is included in external work. Endpoint storage starts at zero.

| Case | External | Body | Bulk gain | Cohesive gain | Viscous | Relaxation | Friction | Total slip work |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Wave L | 1.4727944 | 0 | .2336270 | .0735799 | .8674105 | .2076969 | .0904801 | .3717569 |
| Wave R | 1.4949502 | 0 | .2427871 | .0693820 | .8991849 | .1931558 | .0904404 | .3529782 |
| Localized L | .7854090 | .0061037 | .0864834 | .0676400 | .3546720 | .1884154 | .0881983 | .3442536 |
| Localized R | .7854087 | .0061016 | .0864849 | .0676391 | .3546760 | .1884111 | .0881975 | .3442478 |

Total slip work includes spring work and is shown for comparison only. All smooth runs had per-step pressure work below 1.28e−16 J/m, native versus line friction defects below 1.36e−16 J/m and constraint work below 6.13e−17 J/m. The largest full balance error was 9.93e−15 J/m. Conservation is consistent with different equilibrium fields and work.

## C · Separating width, compliance and resolution

The primary comparison holds $I=1.6$ m and $G/I=6.25$ Pa/m at both widths. Keeping the peak of $H$ fixed when halving $w$ would halve $I$ and double this spring stiffness. The narrow band has the same number of elements per half-width as the wider one. Body force and wall velocity remain fixed. See the [full direction-by-direction comparison](tables/refinement.csv) and [absolute and scaled gaps](tables/uncertainty.csv).

The comparison uses a conservative **sum of observed changes**, with no assumed convergence order or cancellation between laws. For example the wave speed gap .0001595 m/s at $w=.5$ m is smaller than the summed changes .001415 m/s. Bulk, line, time and integration contributions are .0000312, .000222, .001162 and below 6e−11 m/s. The temporal maximum comes from extrapolating to 2 s, while the gap peaks at the 1 s reporting time. For accumulated slip the line contribution dominates. The gap in resolved shear exceeds the summed changes by a factor 2.49 at .5 m but only .55 at .25 m. The velocity-field ratio 1.70 at .5 m is marginal. These are reasons to avoid declaring accuracy of the reduced law from line quantities alone.

An additional joint wave comparison doubled normal resolution and line elements and halved the timestep. It changed the four-time cohesive-energy gap from .00100269 to .00100241 J/m² and the rate gap from .021490 to .021500 s⁻¹. The maximum norm of the change in the **paired** speed difference was only 5.25e−7 m/s. This stability is encouraging, but the separate per-law changes above remain the uncertainty criterion. For the localized load the resolved-shear gap falls from .000861 to .000240 Pa and the energy gap from 2.23e−7 to 1.72e−7 J/m². Local excess energy under normal refinement is small but nonzero. At this resolution it cannot establish a resolved total-energy difference.

### Changing compliance on a fixed discretization

For the 32 × 16 wave test the table gives separate peaks over the trajectory. The last column measures distance to a separate R0 trajectory at the four matched times. The norm is the maximum spatial RMS difference.

| $m$ | L / R speed (m/s) | L / R peak absolute rate (s⁻¹) | L shear range (Pa) | L / R storage (J/m²) | L / R rate distance to R0 (s⁻¹) |
|---:|---:|---:|---:|---:|---:|
| 1 | .14886 / .14861 | .2887 / .2785 | .9245 | .01495 / .01397 | .09127 / .08860 |
| 4 | .23257 / .23117 | .4734 / .4332 | .7686 | .01070 / .008846 | .06534 / .03564 |
| 16 | .27282 / .26837 | .5995 / .5029 | .5684 | .004879 / .003041 | .09525 / .01062 |
| 64 | .28827 / .27958 | .7658 / .5239 | .3914 | .002260 / .000829 | .12669 / .002775 |

R0 has no previously loaded spring. For bounded $U$, $GU/I$ and $GU^2/(2I)$ tend to zero as $m$ increases. The measured R distances to R0 in speed, accumulated slip, rate, stress, stored energy and work all decrease for both loads. The L wave solution shows increasing counter-slip despite the falling shear range. The minimum local rate changes from −.01027 to −.60488 s⁻¹. The approximate 1-norm condition indicator for L varies from 5.02e5 to 5.13e5. This fixed-mesh experiment gives no continuum qualification of the weak-spring regime.

In the forced patch at 64, L has $q=(-.891595,1.165214)$ s⁻¹ and .01536 J/m² excess endpoint storage. Here the growth is independently exact. The rank loss at *exactly* zero remains a separate result.

## D · Profile limits

For $\ell=.25$ m, $w=2\ell$, $r=|z|/w$, the ideal AT1 phase is $(1-r)_+^2$. Near zero $1-\phi=r(2-r)$ and $H\sim1/(2r^2)$ at $m=1$. Removing $|z|<\delta$ yields $I\sim w^2/\delta$. The measured integral grows from 5.24545 m at $\delta=.03125$ m to 8182.35 m at $\delta=3.052\times10^{-5}$ m, with scaled product $I\delta/w^2=.99882$ at the last cutoff. No cap is applied.

| Shape on the same support | Integral | Peak (m⁻¹) | RMS width (m) | $\int\chi^2 dz$ (m⁻¹) |
|---|---:|---:|---:|---:|
| Bounded $3\phi/(4\ell)$ | 1 | 3 | .158114 | 1.800000 |
| Bounded $15(1-r^2)^2/(16w)$ | 1 | 1.875 | .188982 | 1.428571 |

The second moment of position gives RMS width. The square of the density gives the mechanical term multiplying $\kappa V$ in the restricted row. Matching support and integral does not match this term.

For an oblique boundary $z=w(x/(1\,{\rm m})-1)$ on a 2 m segment, the interior is below the cut. With numerical coordinates in metres prescribe $V=.12+.04x$ m/s and $t=.50+.10x+.05z/w$ Pa throughout both regions. Integrate $\chi,\chi^2,\chi V,\chi t,\chi Vt$ against each of the two Q1 tests. The odd term cancels on the full section. Comparing both partial integrals to independent polynomial moments gives

| Shape | Interior power (W/m) | Exterior power (W/m) | Completed power (W/m) |
|---|---:|---:|---:|
| Bounded AT1 | .11453333 | .08013333 | .19466667 |
| Bounded compliance | .11333333 | .08133333 | .19466667 |

Omitting the exterior failed every complete-profile test, including both power rows. The continuation is supplied data. The result cannot specify unknown free-surface or contact physics.
