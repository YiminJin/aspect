# Stage 9B verification contract

Use a fresh symmetric elastic section [−4ℓ,4ℓ] with zero phase at the far ends. Prescribe U, the integral of engineering cohesive shear a. The initially intact lower bound is zero. The first positive phase is only a solver guess. Require the centered solution's **full** unreplaced residual to satisfy the obstacle, including rows at the center. No preferred damaged width or peak. Keep accepted phase fixed as a lower bound per step and publish only the converged solution. No time, viscosity, friction, pressure work or transport.

For Bernstein DGQ2 coefficients d, phase test vector N and the Stage 7 symmetric interior penalty operator K, use physical measures per unit fault area. In SI, G=10⁶ Pa, GII=1 J/m², c=1000 Pa, Kf=3GII/(8ℓ), m=2GKf/c². H=m d(1+d)/(1−d)², H′=m(1+3d)/(1−d)³, H″=6m(1+d)/(1−d)⁴. On support minimize Ga²/(2H) with the common multiplier t for U−∫a. Set a=0 at d=0 and retain the finite drive there.

~~~text
I = ∫H dz,  b = ∫N H′ dz,  t = GU/I,  a = Ht/G
δt = −t bᵀδd/I
R = Kf (∫N dz + Kd) − b t²/(2G)
J = Kf K − t²/(2G) ∫NNᵀ H″ dz + t²/(GI) bbᵀ .
~~~

The positive rank-one term is necessary for fixed slip. Check centered actions and the error when freezing t before continuation. K has volume 2ℓ²∫N′N′ᵀ dz and both consistent face fluxes with penalty 90·2ℓ²/Δz. Quantify energy with a separate integral including the faces.

## Targets set before FE comparisons

* Compare finite states against their own elastic predictions. Aim for absolute errors and estimated numerical changes below .01 in t/c and W/GII, and below 5% relative in the half-slip radius through D=.95. Apply the same radius target as a diagnostic beyond .95. Report changes of mesh, quadrature, continuation, starting iterate and reflection plane separately. No fit to a reference profile.
* Retain the Stage 7/8 iteration target 5e−10 for the maximum mass-scaled projected gradient and 1e−8 verification limit, with free and wrong-sign physical residuals below 1e−10 J/m². Exclude prescribed wall rows from the obstacle test. Require exact nondecreasing coefficients and d<1. No saturation handling.
* For algebra and operator replays use 1e−10 absolute plus 1e−9 relative in the stated units, absolute at zero. Check the force and energy in addition to projected gradients. Preserve any shortfall, including insufficient spatial resolution, and continue independent controls.
* Compare wall perturbations with the signed limiting coefficients within 1e−5. For the uniform patch target 1e−8 absolute in the tied strain and phase, and test the signs of both the first variation and the first nonzero term at the intact threshold.
