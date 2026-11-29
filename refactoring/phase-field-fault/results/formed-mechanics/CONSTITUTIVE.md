# Mechanical reduction on one straight, formed plane

Take a plane with unit tangent **t** in the positive slip sense and unit normal **n**. Write `P = sym(t ⊗ n)`. Then `P:P = 1/2`, and the signed traction conjugate to engineering shear is `τ:P` in Pa. Take the same transported, spatial-frame deviatoric stress `τ₀`, physical compression, orientation and friction parameters for both evaluations. The equations below omit external background shear. The plane-strain deviator retains the out-of-plane stress in the growing energy and the out-of-plane trace correction in the mature deformation.

| Quantity | Mature endpoint | Growing midpoint |
|---|---|---|
| Time level | Full duration Δt, λ = exp(−G Δt/η), κ = η(1−λ) | Half duration h = Δt/2, B = 1/(1+h G/η). The endpoint of each native tensor is twice its stage value minus its transported parent. |
| Bulk stress before slip | T = λ τ₀ + 2κ dev D, where D is the rock strain rate | T = B[τ₀ + 2G dev E], where E is the half-step rock strain increment |
| Stress after slip | τ = T − 2κ χ V P | τ = T − 2G(a − B a₀)P. The engineering cohesive shear a = 2A:P is dimensionless. Its local rate is r = (a/B − a₀)/h in s⁻¹. |
| Bulk to fault | The Q1 test at label i samples ∫ Nᵢ χ (τ:P − f) dA. χ is normalized over the in-box normal in m⁻¹, and V in m/s is interpolated from adjacent labels. | A strip of length L supplies V = ∫ r dA/L. With transported parent, bulk iterate and stage phase fixed, the free rate and mobility from that integral determine the signed root V = Vfree − M f. |
| Fault to bulk and work | The local engineering slip rate is χ V. The stress contribution to momentum has negative virtual work on the internal side. On a straight uniform section, ∫ χ V f dA = ∫ V f ds in W per out-of-plane metre. The FE projection pairs the reverse and forward actions. | The same strip resistance f is applied to every native point. It changes r and hence the stress before assembly. f ∫ r dA = L f V has the same units. Friction is signed and irreversible work is nonnegative. |
| Age during the solve | Evaluate f and its speed derivative with accepted age held fixed. BP3 interpolates positive accepted age logarithmically. Update the accepted age once on acceptance. | Evaluate signed f at the half-step age obtained from the accepted age and trial speed. Its derivative includes the change of this age with speed; eliminate the coupled slope as f′/(1+M f′). Update endpoint history only after acceptance. |
| Energy when phase changes | The mature transfer takes the phase profile as given. | The phase row uses the derivative of the local cohesive storage, bulk/face fracture energy and the endpoint irreversibility constraint. The cohesive strain remains part of the transported history at formation. |

## Residual traction at fixed phase

Let H = m φ(1+φ)/(1−φ)², and let F = H/(1+H). Use 0 < φ < 1 and a parent A₀ aligned with this fixed plane. In exact arithmetic the midpoint response gives

```text
a = F (T:P + G B a₀ − f)/G
τ:P − f = G a/H
a − a₀ = h (r − (G/η)a)
```

The last two equations still apply after formation. In the continuous-time limit, at fixed H, the excess traction q = τ:P − f satisfies `q̇ + (G/η) q = (G/H) r`. The stored cohesive energy density is `G a²/(2H)` in Pa. For a straight band in uniform shear equilibrium with uniform f, q is constant across its normal. On integrating over that normal, with I = ∫ H dn in metres, the equation becomes `q̇ + (G/η)q = G V/I`. At steady positive sliding it predicts `q = η V/I`; for the mature normalized row the same uniform shear satisfies `q = 0`. Time refinement eliminates the difference between the exponential and rational updates for *intact rock*. It retains this storage term in sliding material. Suppressing the term on formation would discard energy and change both the coupled phase derivative and the mechanical constitutive relation.

## Point check including the phase derivatives

The unit case “Sliding on a fixed cohesive plane stores energy even at fixed phase” starts with φ = 0.25, m = 3, G = 10 Pa, η = 40 Pa s, h = 0.125 s, f = 2 Pa and a₀ = 0.04. The parent shear stress is 2.24 Pa. A half-step bulk shear component of 0.011125 drives r = 0.08 s⁻¹. The equations above predict a midpoint shear stress of **2.290909090909091 Pa**. At the recovered endpoint, the cohesive energy has increased by **0.0049366391184573 Pa**. The unit test compares this change with the work computed from the excess traction and the midpoint change in the recoverable shear.

At fixed parent and f the test also differences the returned stress and phase driving force in two independent directions. One changes only φ. The other changes only the bulk deviatoric increment, with xy = 0.2, xx = 0.05 and zz = −0.05. At centered step 10⁻⁵ the xy derivatives are −1.35757576 and +1.45454545 Pa respectively, and the driving-force derivatives are −0.19056994 and +0.52657484 Pa. These are checks of the material point operation. The separate assembled residual and ordinary-solver fixtures cover FE/MPI scatter, integration, acceptance and the response to loading.
