# Boundary-spanning mature-fault Newton operator

At a single attempted Maxwell interval the unknowns are the bulk Q2 velocity
and Q1 pressure, and the positive Q1 speeds at the material vertices.
Pressure in the section evaluation is in Pa. The accepted stress, friction
state and physical slip, FE phase, geometry, normal integrals, Maxwell
coefficient and timestep remain fixed throughout the correction and line
search. The physical stress and constitutive state advance at the ordinary
post-accept callback. The same section and stress residuals serve Picard.

## One force-balance row

At an owned Q8 bulk point let $N_i$ be the material hat value at its
association on the trace, $V_q=\sum_i N_i V_i$, and $\chi$ the normalized
inverse-width weight (1/m). Let $D$ be the symmetric part of the unit slip
dyad with the prescribed physical slip sense, $n$ the geometric normal,
$\kappa$ the effective Maxwell viscosity (Pa s), and $\tau^*$
the relaxed incoming deviatoric stress plus
$2\kappa\,\mathrm{dev}_3\,\varepsilon(u)$.
The 3-D deviator is evaluated in plane strain. With persistent shear loading
$T_b$, the point contributes to row $i$ of the residual (Pa m per unit
out-of-plane thickness):

$$
r_i = \sum_q J_q w_q\, \chi_q N_i
  [ T_b + D:\tau^* - \kappa\chi_q V_q - T(V_q,\sigma_q;\theta_n) ].
$$

The sum is over the bulk area. Exactly two adjacent material vertices receive
a contribution. The positive tridiagonal $K=-\partial r/\partial V$ contains
$\sum Jw\,\chi N_i N_j (\kappa\chi+T_V)$. The material returns both $T_V$ and
$T_\sigma$ at the same speed and incoming state as its traction. For
regularized RSF, $T_\sigma=a\,\mathrm{asinh}(z)$; radiation damping contributes
to $T_V$ only. The BP3 law selects its spatial RSF parameters and interpolates
its positive age in log space before calling this same material routine.

At fixed rates a physical Stokes direction gives
$\delta\tau=2\kappa\,\mathrm{dev}_3\,\varepsilon(\delta u)$ and raw resolved
$\delta\sigma=\delta p-n\cdot\delta\tau n$. For adiabatic prescribed
compression at fixed geometry, $\delta\sigma=0$. For a filtered resolved
pressure, the derivative uses precisely the residual's linear Neumann
projection. With $H=M+\ell_f^2 S$ the Q1 filter matrix, form
$h_i=\sum Jw\,\chi N_i\delta\sigma$ and solve $Hc=h$. Then

$$
G\,\delta x = \sum_q J_qw_q\,\chi_q N_i D:\delta\tau
             - M_{T_\sigma}c,\qquad
(M_{T_\sigma})_{ij}=\sum_q J_qw_q\,\chi_q N_i T_\sigma N_j .
$$

The filter stiffness uses the same one-sided vertex gradients, constant
exterior extensions and segment lengths as the existing traction projection.
With the filter disabled, $T_\sigma\delta\sigma$ enters the point integral
directly. With prescribed compression the second term vanishes.

## Return to momentum and condensation

The ordinary Stokes RHS includes minus the virtual work of the stress
offset. Consequently $B\,\delta V$ adds the **positive** work of
$2\kappa\chi D\sum N_j\delta V_j$. The Newton operator composes the same
Q8-to-DGQ2 projection matrix and DGQ2-to-Stokes-quadrature interpolation as
the assembled load. It then integrates the result against the symmetric
velocity test gradients with physical Stokes JxW. Slip gives no direct
continuity load. The linearized force and pressure couplings have different
roles; the filtered $G$ generally differs from $B^T$.

Write $b(V)-Ax$ for the assembled bulk residual with the prescribed boundary
lift, and $r$ for driving minus resistance. At an admissible iterate,

$$
(A-BK_F^{-1}G)\,\delta x=b(V)-Ax+BK_F^{-1}r,\qquad
\delta V=K_F^{-1}(r+G\,\delta x).
$$

Here $K_F^{-1}$ solves on free vertices and returns zero correction at an
active minimum-speed vertex. A negative or zero driving residual at the
minimum supplies a bound reaction. Positive driving releases the vertex.
The unrestricted one-sided derivative is still available at the bound.
The solver tests both returned residuals after imposing the trial rate floor.

The linearization stores small horizontal (bulk DoF) by vertical
(supported vertex) coupling blocks only on the owner of each contributing
cell. Krylov applications use ghosted, physically constrained velocity and
pressure perturbations; pressure is rescaled from Stokes solver units for the
section action. The section residual, tridiagonal factors and work vectors are
length O(number of vertices), replicated across ranks. The slip-to-bulk
transpose scatter uses the ordinary test constraints and a distributed
additive compression. No dense material-by-global-bulk matrix is assembled.

## Read in source order

```text
source/simulator/solver_schemes.cc
source/simulator/solver/mature_fault_newton.cc
include/aspect/reconstructed_fault/stokes_coupling.h
source/reconstructed_fault/stokes_coupling.cc
source/material_model/rheology/rate_and_state_friction.cc
source/simulator/assemblers/fault_stress.cc
```

The Stokes coordinator installs the candidate and assembles through
`FaultStressLoad`. On the section side read `sample_bulk`, `BulkPoint::add_balance`
and `linearize_newton` in that order. The Krylov operator consumes
`bulk_to_fault`, `solve_rates` and `add_slip_rhs`. A successful nonlinear
solve stages the returned rates for timestep control. `accept_step` projects
the physical stress and commits rate, slip and age after the repeat decision.

The pinned donor reference is commit `abbc9b0c0574` of pf-rsf-particle-free.
Its condensed rock solve, free-row elimination and recovery are in the two
source files below. The current operators use this branch's scalar
positive-speed material law, Q8 transfer, DG stress load and normal filter.

```text
../aspect-pf-rsf-particle-free/source/simulator/solver/reconstructed_fault_condensed_system.cc
../aspect-pf-rsf-particle-free/source/simulator/solver/reconstructed_fault_stokes.cc
```
