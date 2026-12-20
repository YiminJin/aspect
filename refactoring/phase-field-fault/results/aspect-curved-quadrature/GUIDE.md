# Proposed implementation guide insert for Stage 20C.1

## Test prescribed normal sections on a fixed mesh

This is a spatial verification plugin. Use the fixed box and the ordinary
initial-state signal, with advection and Stokes disabled and end time zero.
The nearest input examples are the static surface energy case and the
FE variable signal test. The plugin binds ASPECT's `FE_DGQBernstein<2>(2)`
to the static phase composition in edit_finite_element_variables. The
ordinary explicit DG SSPRK3 selector requires an advection solve. No
method advances this composition here.
Change the two box repetition counts together to refine the physical mesh.
The test provider varies the graph independently, including its reflection.

~~~text
benchmarks/phase_field_surface_energy/affine.prm
tests/signal_fem.cc
refactoring/phase-field-fault/results/aspect-curved-quadrature/case.prm
refactoring/phase-field-fault/results/aspect-curved-quadrature/normal_sections.h
refactoring/phase-field-fault/results/aspect-curved-quadrature/normal_sections.cc
refactoring/phase-field-fault/results/aspect-curved-quadrature/probe.cc
~~~

### Ownership and measures

The reusable part is NormalSections on the reconstructed-fault side. Its
test caller is Probe::run in Simulator::run's post_set_initial_state signal.
It reuses StationaryCuts::Grid, the straight rule as a control, and the
projected-vertex construction of the oblique strip generalized to varying
normals. StationaryLayout's line collector is private to material history.
Bulk reads owned cell vertices with the same product-grid checks. The
simulator supplies the actual mapping, shape functions, component indices
and DoF indices. No core or installed interface changes. A different
certified stationary graph changes the provider. Changing the surface
law changes the phase test, leaving the geometry independent of phase.

At each horizontal foot coordinate ξ the provider supplies Y, p = Y′,
Y″ in m, 1 and 1/m, joins, and a certified positive lower bound for J on
the prescribed box. With g = sqrt(1+p²), tangent (1,p)/g and upward
normal (-p,1)/g, X = (ξ,Y)+z n, κ = Y″/g³ and J = 1-κz.
At fixed y, z = g(y-Y), x = ξ-p(y-Y) and ∂x/∂ξ = g²J.
Here |Y| ≤ 16|α|L/30, |Y″| ≤ 32|α|sqrt(3)/(18L), L = 2.5ℓ,
ℓ = 0.0625 m and |α| ≤ 0.08. Hence
J ≥ 1-max|Y″|(4ℓ+max|Y|) > 0.595. The outer feet have p = 0,
so x covers the entire interval monotonically at every y. Monotonicity
makes each grid vertex's inverse unique. At α = 0.32 the upper boundary
already has J < 0 at b = (3-√3)/6 on the right. The test rejects the
uncertified map before building a rule. No determinant is reflected.

Keep x faces and joins, bisect each vertex inverse including the walls,
sort and split. At each Gauss foot, clip once to the box, sort physical
face crossings by signed distance and verify both endpoints in the
closure of the supporting Cartesian cell. The coincidence tolerance is
32 double epsilons times the sum of absolute box limits. This allows
several coordinate operations plus the final representable bisection
interval. This absolute resolution floor is independent of h. A diagonal through a vertex has two pieces. Shifting the origin by
1e-10 m preserves a third piece of length sqrt(2) 1e-10 m. A face ray
retains both cell numbers. The diagnostic reads the two DG traces
separately and ordinary assembly rejects such an ambiguous ray.

A fixed rule addresses a station by panel endpoints, both orders and
strike node, then a point by span and transverse node. The immutable
guide and mesh are part of this convention. The ragged lists retain
coordinates, offsets, frames, cell and quadrature data. The test builds
the prefix through ξ = 1.5ℓ using a provider prohibited from reading beyond
the join, appends the rest, then compares every record with a cold build.
Reversing the bend after that join must preserve the same prefix. A new
rule has new addresses. These checks address geometry alone.

Use ws = g wξ, wz in m and W = ws wz J in m². The affine cell map receives
W/|K| so FEValues::JxW applies |K| once. Inventory uses wz/J separately.
The conjugate area force is f/J² in Pa. The local tangent projection is
Z = 2 t·ε(u)n. Its Cartesian expansion is
[(1-p²)(u₁,y+u₂,x)+2p(u₂,y-u₁,x)]/(1+p²).
For each owned cell evaluate real Q2, Q1 and DG2 basis data. Scatter into
scratch global DoF vectors, reduce sums, then order rows by physical
coordinate or by cell and Bernstein index. Check the point occupancy
vector entrywise. No ghost contributions or wall constraints are applied.
All wall and pressure rows remain observable.

### Manufactured tests

Use SI numbers for x and y. The virtual displacement in m is
(x²+xy+0.6y, -0.7y²+0.35x²y+0.25x-0.2xy) and p_bulk/G = 1+x-2y.
The intact action divided by G is the Q8 integral of
2 ε(v):ε(u) - (2 div u/3 + p_bulk/G) div v - q div u.
The Q2 section load is -G Σ W A δZ, in N/m, tested also against that
virtual field in J/m. Use A = 0.001(0.45+1.2x-3.4y+2xy+1.3χ), where
χ is exactly one on cell (nx/4,1) and zero elsewhere. The impulse lives
on a separate scratch field, independent of damage. Check translation,
infinitesimal rotation, affine shear and unequal extension separately.

The phase test has zero phase, obstacle and resistance. All gradient
and jump terms vanish. The exact CartesianAT1 derivative at zero is
M = Kf h²/9 with Kf = 60000 Pa. Scatter -Kf Σ W N_i (G Z/c)² at
u = (Sy/G,0), G = 80/3 GPa, S = 82 MPa, c = 85 MPa. Divide by M
and add one to get the dimensionless margin. Test all nine functions,
x fastest, against section_basis and independent tensor polynomials.
The lower bound follows from N_i ≥ 0 and |cos(2θ)| ≤ 1. No entry or
damage decision is made. No clock, trial state, publication or restart.

For f = 1 MPa (0.25+sin(8ξ)) use two independent dimensionless variations.
One is 0.001 sin(1+17j+7i) for zero-based point j on strike node i.
The smooth one is 0.001(0.13+2x+4y+3xy). Check Σ ws f I(δA) against
Σ W (f/J²) δA in J/m. The independent reference integrates the smooth
area expression in Cartesian cells at orders 12 and 20 with a Newton
inverse, split at joins where p = 0. It also integrates the smooth line
expression directly in (ξ,y), with only the guide joins and no grid
crossings. No reference values reach ASPECT.

### Before a growth port

The straight solver's cache_cut_shapes uses segment zero and JxW/ds.
Growth::Problem groups permissions by x column and indexes modulo 4 ny.
SectionEquilibrium stores accepted point history using that fixed count.
The column rule, rectangular indexing, stress recovery plane, force and
inventory weights, border/tangent, work and restart addresses all need
review before a coupled port. A cheaper material label space needs a
specified work-conjugate transfer with independent tests of physical
inventory, signed work, discontinuous fields, capacity at entry and
persistent labels. Nothing here interpolates material history, selects
a direction or certifies any event sign close to zero.

~~~text
source/simulator/core.cc
source/simulator/introspection.cc
source/reconstructed_fault/stationary_cuts.cc
source/material_model/phase_field_fault/stationary_cut_history.cc
source/simulator/solver/stationary_cut_assembly.cc
source/simulator/solver/stationary_growth.cc
include/aspect/material_model/phase_field_fault/stationary_growth.h
source/phase_field/fracture_rows.cc
~~~
