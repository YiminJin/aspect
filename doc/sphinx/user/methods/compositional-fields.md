(sec:methods:compositional-fields)=
# Compositional fields

The last of the basic equations, {math:numref}`eq:compositional`, describes the evolution of a set of variables $c_i(\mathbf x, t), i=1\ldots C$ that we typically call *compositional fields* and that we often aggregate into a vector $\mathfrak c$.

Compositional fields were originally intended to track what their name suggest, namely the chemical composition of the convecting medium. In this interpretation, the composition is a non-diffusive quantity that is simply advected along passively, i.e., it would satisfy the equation
```{math}
\begin{aligned}
  \frac{\partial \mathfrak c}{\partial t} + \mathbf u \cdot \nabla \mathfrak c = 0.
\end{aligned}
```
However, the compositional fields may also participate in determining the values of the various coefficients as discussed in {ref}`sec:methods:coefficients`, and in this sense the equation above describes a composition that is *passively advected*, but an *active participant* in the equations.

That said, over time compositional fields have shown to be a much more useful tool than originally intended.
For example, they can be used to track where material comes from and goes to (see {ref}`sec:cookbooks-composition`) and, if one allows for a reaction rate $\mathfrak q$ on the right hand side,
```{math}
\begin{aligned}
  \frac{\partial \mathfrak c}{\partial t} + \mathbf u \cdot \nabla \mathfrak c = \mathfrak q,
\end{aligned}
```
then one can also model interaction between species - for example to simulate phase changes where one compositional field, indicating a particular phase, transforms into another phase depending on pressure and temperature, or where several phases combine to other phases.
Another example of using a right hand side - quite outside what the original term *compositional field* was supposed to indicate - is to track the accumulation of finite strain, see {ref}`sec:cookbooks:finite_strain`.

In actual practice, one finds that it is often useful to allow $\mathfrak q$ to be a function that has both a smooth (say, continuous) in time component, and one that is singular in time (i.e., contains Dirac delta, or "impulse" functions).
Typical time integrators require the evaluation of the right hand side at specific points in time, but this would preclude the use of delta functions.
Consequently, the integrators in ASPECT only require material models to provide an *integrated* value $\int_t^{t+\Delta t} \mathfrak q(\tau) \; \text{d}\tau$ through the `reaction_term` output variable.
Implementations often approximate this as $\triangle t \cdot \mathfrak q(t)$, or similar formulas.

A second application for only providing integrated right hand sides comes from the fact that modeling reactions between different compositional fields often involves finding an equilibrium state between different fields because chemical reactions happen on a much faster time scale than transport.
In other words, one then often assumes that there is a $\mathfrak c^\ast(p,T)$ so that
```{math}
\begin{aligned}
  \mathfrak q(p,T,\varepsilon(\mathbf u),\mathfrak c^\ast(p,T)) = 0.
\end{aligned}
```
Consequently, the material model methods that deal with source terms for the compositional fields need to compute an *increment* $\Delta\mathfrak c$ to the previous value of the compositional fields so that the sum of the previous values and the increment equals $\mathfrak c^\ast$.
This corresponds to an *impulse change* in the compositions at every time step, as opposed to the usual approach of evaluating the right hand side term $\mathfrak q$ as a continuous function in time, which corresponds to a *rate*.

On the other hand, there are other uses of compositional fields that do not actually have anything to do with quantities that can be considered related to compositions.
For example, one may define a field that tracks the grain size of rocks.
If the strain rate is high, then the grain size decreases as the rocks break.
If the temperature is high enough, then grains heal and their size increases again.
Such "damage models" would then introduce a quantity $c(t)$ describing the "damage" to the material (here assumed to be described by a single scalar field) that satisfies an equation of the form
```{math}
\begin{aligned}
  \frac{\partial c}{\partial t} + \mathbf u \cdot \nabla c = q(T,c),
\end{aligned}
```
where in the simplest case (much simplified from real models) one could postulate
```{math}
\begin{aligned}
  q(T,c) =  A \dot\varepsilon - B \max\{T-T_{\text{healing}},0\} c.
\end{aligned}
```
Here, $\dot\varepsilon$ is the strain rate that causes damage; the first term then leads to growth of damage as strain continues to accumulate on the material.
The second term *decreases* the damage if the temperature is high enough.
One would then use this compositional field in the definition of the viscosity of the material: more damage means lower viscosity because the rocks are weaker.

In cases like this, there is only a single compositional field and it is not in permanent equilibrium.
Consequently, the increment implementations of material models in ASPECT need to compute is typically the rate $q(T,c)$ times the time step.
In other words, if you compute a reaction rate inside the material model you need to multiply it by the time step size before returning the value.

Compositional fields have proven to be surprisingly versatile tools to model all sorts of components of models that go beyond the simple Stokes plus temperature set of equations.
Play with them!

:::{note}
As has hopefully become clear from the discussion above, the term "compositional field" as used in ASPECT is by now mostly historic: These fields were meant to track chemical compositions, but are now used to track all sorts of other things as well, or in some cases track nothing at all and just be static fields that simply indicate where some features of the model are located. It is therefore useful to think of the term "compositional field" as a *technical term* in which the two words appear together, separate from the original meaning of the word "compositional".
:::

## Selecting an explicit advection method

Each entry in `Compositional field methods` applies to the corresponding field name.
For example, this input advances the companion with the ordinary implicit method
and the tracer with third-order strong-stability-preserving Runge–Kutta (SSPRK3).

```text
subsection Mesh refinement
  set Time steps between mesh refinement = 0
end
subsection Discretization
  set Composition polynomial degree = 2
  set Use discontinuous composition discretization = true
end
subsection Compositional fields
  set Number of fields = 2
  set Names of fields = companion, tracer
  set Compositional field methods = field, explicit DG SSPRK3
end
```

For a scalar, the explicit method uses the accepted Q2 velocity on a fixed,
conforming, nonperiodic Cartesian box in 2-D or 3-D. Generic and chemical tracers
use signed transport. A field of type `phase field` uses bounded quadratic Bernstein
transport. Prescribed inflow uses the selected boundary composition models at each stage time. Use a single-advection scheme with prescribed, single or iterated
Stokes velocity. Explicit fields require pure advection with zero reaction increments,
no prescribed DoFs and the ordinary composition limiter disabled. Operator splitting,
melt transport and ASPECT elasticity are unsupported in this configuration.

An empty method list defaults to `field`. A single entry applies to every composition.
When migrating an input that used `SSPRK3 fields = tracer`, remove that line and
set the methods in field order as in the two-field example above. If an override
used an empty name list to clear an inherited selection, set
`Compositional field methods = field` there to select implicit advection for every
field.

Both mature and growing faults use `Material model / Model name = phase field fault`.
Put the Maxwell parameters, resistance law and its coefficients under
`Material model / Phase field fault`. For a mature calculation specify the
trace geometry there. For a growing calculation specify the seed tip in metres,
tangent in degrees, and cohesion in Pa in the same subsection, then select
`midpoint fault phase` on one discontinuous quadratic field of type `phase field`.
The coupled mechanics and irreversible phase solve advances this field in the
single-advection, iterated Newton Stokes scheme.
Configure `Crack geometry = AT1` or `Crack geometry = CZM` on the same named composition under
the {ref}`Phase field <parameters:Phase_20field>` subsection. Older inputs may use
`Postprocess / Phase field surface energy` for the same four settings. Settings
provided in both locations must agree.
Both growing laws use the configured cohesion as the effective shear for homogeneous
intact onset. CZM selects the crack density $2d-d^2$ with the current cohesive
degradation and strip resistance. The crack law is part of each growing checkpoint.
The refinement marker uses the stationary profile half-width ($2\ell$ for AT1,
$\pi\ell/2$ for CZM), while the mechanical direction search samples a disk of
radius $2\ell$ for either law. AT2 has zero intact slope and cannot supply the
positive homogeneous onset specified by the growing fault material.

These parameters also select the functional for the optional energy postprocessor.
With an ordinary composition and no fault material, the postprocessor can measure
AT1, AT2 or CZM surface energy in two or three dimensions.

For a mature boundary-spanning trace, choose the mechanics with one top-level line:

```text
set Nonlinear solver scheme = single Advection, iterated Newton Stokes
```

This corrects rock velocity, pressure and vertex slip rates together, using
block AMG and the viscosity-weighted pressure mass preconditioner. To solve
the same input by Picard iteration, change that line to:

```text
set Nonlinear solver scheme = single Advection, iterated Stokes
```

Both schedules run one field stage per attempted timestep. For BP3, use

```text
subsection Compositional fields
  set Number of fields = 4
  set Names of fields = stress_xx, stress_yy, stress_xy, phase_field
  set Types of fields = stress, stress, stress, generic
  set Compositional field methods = explicit DG SSPRK3, explicit DG SSPRK3, explicit DG SSPRK3, static
end
subsection Boundary composition model
  set Fixed composition boundary indicators = left, right, bottom, top
  set List of model names = function
  subsection Function
    set Function expression = 0; 0; 0; 0
  end
end
```

Each stress field holds a component of the accepted plane-strain deviatoric
stress in Pa throughout the rock. BP3 stores perturbations relative to its
prescribed background. The material identifies xx, yy and xy by field name,
so the field solver transports all three together with the last accepted rock
velocity in any field order. The three fields use nodal DGQ2 and the tensor
operator supports hanging faces. On each face the accepted rock velocity
selects the upstream value at each quadrature point. Incoming rock takes its
stress from the named composition slots. Outgoing rock carries the interior
stress. A wall may contain both kinds of points. List every boundary that
can admit rock. An impermeable wall needs no entry. BP3 prescribes zero
incoming perturbation and adds its background shear and compression in the
fault balance. The
fault rotates the transported stress with the bulk-minus-slip spin before the
Maxwell and friction solve. The initial Stokes solve uses the initial stress
directly. Only the accepted endpoint is written to fields and checkpoints.

An advected interior trace uses Picard. Select `explicit DG SSPRK3` for its
fourth field of type `phase field` to transport phase with the bounded
Bernstein method. The same boundary composition model supplies phase and
stress in their declared slots. Each SSPRK3 substep samples the inlet at the
substep start, end and midpoint. The `function` model interprets these clocks
in the input's configured seconds or years. The `box` model supplies constant
per-face values. External models can implement `BoundaryComposition::StageTimeInterface`
to evaluate a specified clock, as the layered-column benchmark does. Ordinary
boundary queries keep the simulator clock for implicit fields.
The named visualization outputs `fault_tau_xx`, `fault_tau_yy` and
`fault_tau_xy` continue to report the accepted physical stress.
ASPECT's ordinary elasticity fields retain their `ve_stress_*` names.

To migrate the earlier transported BP3 input, make these two replacements,
and keep each initial condition paired with its field in the same order.

```diff
-  set Names of fields = fault_stress_xx, fault_stress_yy, fault_stress_xy, phase_field
+  set Names of fields = stress_xx, stress_yy, stress_xy, phase_field
-  set Compositional field methods = mature fault stress, mature fault stress, mature fault stress, static
+  set Compositional field methods = explicit DG SSPRK3, explicit DG SSPRK3, explicit DG SSPRK3, static
```

Use the new names in any named field selections or composition-output readers.
When resuming a mature checkpoint with the former component names, keep each
physical component in its original slot.

Growing faults use the same three stress fields. Select the coupled phase
formulation with the fourth composition in the granite example.

```text
subsection Compositional fields
  set Number of fields = 4
  set Names of fields = stress_xx, stress_yy, stress_xy, phase_field
  set Types of fields = stress, stress, stress, phase field
  set Compositional field methods = explicit DG SSPRK3, explicit DG SSPRK3, explicit DG SSPRK3, midpoint fault phase
end
```

For a prestressed granite seed, set the first three entries of the **initial
composition** expression to `0; 0; 52500004.2031734` (Pa) and keep the seed
profile in the fourth slot. At startup the midpoint solver samples these DG
polynomials at its native integration points and sets zz to −(xx + yy).
Recoverable cohesive strain starts at zero. To keep supplying the initial shear
on incoming rock, set the **boundary composition** function to
`0; 0; 52500004.2031734; 0` on `left, right`. Initial and incoming stresses
can be different. At each physical attempt the midpoint solve uses the
transported Cartesian history. The three DG fields add
storage while the correction still acts on velocity, pressure, phase and strip
resistance. Growth uses a small-deformation Cartesian Maxwell law without an
objective spin correction. Start a fresh calculation when migrating an older
native-only growing input and checkpoint. For a checkpoint already containing
the three transported stress fields, keep their slots and migrate the input.
Continuation uses the saved accepted stress. The retired material entries
`Initial deviatoric stress` and `Exterior parent stress` produce migration errors.

To migrate a no-advection mature input,
select one of the single-advection schemes above, set all three stress methods
and specify the physical inflow tensor. This changes its history on flows
that carry nonuniform stress.
