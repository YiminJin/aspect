# A fixed straight obstacle control

**Local phase test only.** The [historical oblique seed](../../seed-equilibrium/README.md) at dd580c298 had a negative surface-only row before the first solve. Its loaded and clamped-wall fields could agree even while one step and two half steps disagreed. That mechanism and the midpoint bounds still matter. The retired strip solver, its seed, mesh and stored history are absent here. Current supplied-curve mechanics freezes phase production. The phase module supplies FractureRows, projected_gradient and CohesiveDegradation. There is no standalone production obstacle time driver that advances this coupled fault.

[Python](section.py) solves only a small test quadratic on the actual assembled rows. A [scratch addition](replay.inc) to the existing fracture row postprocessor applies the production residual, projected gradient and energy change independently to those stages. A separate physical-rectangle and face integral from the benchmark recomputes the operator, energies and midpoint work. No growth switch, accepted history edit or geometry reconstruction.

![Obstacle and drive controls](phase.png)

Normal slices on the h=.03125 m mesh. Left, a flank of the unadjusted zero-load tent vs the equilibrium control. Center, a manufactured strip load (shaded). Right, maximum differences between the endpoint Bernstein coefficients on the same mesh. Equality at the peak alone misses the edge change. Regenerate with `python3 "$g/6/plot.py"`.

## Equations and scope

Straight line y=.5 m in a 2 × 1 m box, natural exterior flux, no transport. Bernstein DGQ2 with interior penalty 10. AT1 with ℓ=.25 m, Gc=2 J/m², Kf=Gc/[(8/3)ℓ]=3 Pa. Let m be the integrated test functions in m², K the symmetric interior penalty matrix including 2ℓ², f the integrated prescribed Y/Kf. With coefficient vector d at the accepted clock, solve

~~~text
r = m + K z − f
d ≤ z ≤ (1+d)/2
z − clamp(z − r/m, d, (1+d)/2) = 0
d_next = 2 z − d
Γ(d) = Kf (m·d + d·K d / 2)
~~~

The static equilibrium seed instead minimizes Γ above the raw lower obstacle and below 1. Use that minimizer **as the initial field**. The raw tent is .05 + .30 max(0,1−|y−.5|/.25) sampled at Bernstein control positions. Its first stage can be the static minimizer, but reflection about it produces a different endpoint. With free active motion under zero forcing the quadratic midpoint identity allows a finite change of profile at unchanged energy.

For load controls use uniform equilibrium .2. Integrate a fixed manufactured drive over |y−.5| ≤ .125 m, splitting cut cells. Subcritical .8 Kf leaves the lower bound active. Supercritical 1.6 Kf produces an interior response. With a lower obstacle outside, the continuum active half-width is 1.6 × .125=.2 m, obtained from zero integrated residual. Integrating twice with zero slope at center and contact gives peak endpoint .2 + 2(.6)(1.6)(.125)²/(4ℓ²)=.32. Uniform 1.2 Kf everywhere tests upper saturation, then coincident bounds. Load work 5.76 J/m, change 4.8 J/m and signed obstacle contribution −.96 J/m. These prescribed loads are independent controls for the operator. They are not inferred from an evolving shear field.

One full application and two half applications compare a common nominal interval with unchanged load. No rate law enters this obstacle equation, so the first application is duration-independent. A second application changes the incoming lower obstacle. The difference tests sensitivity to subdivision. It cannot determine a physical propagation speed or establish temporal convergence.

## Results

[All cases](cases.csv) include row counts, energy, imposed work, signed remainder and both residuals. Each mesh has 15 replayed states. The raw minimum is the initial zero-drive derivative per integrated row mass, repeated as a mesh diagnostic. Pair differences are maxima over all coefficients. [Section samples](sections.csv) include both interface traces.

| h (m) | Raw min Pa | Zero-load raw growth | Zero-load pair Δ | Equilibrium Γ (J/m) | Supercritical full peak | Supercritical pair Δ |
|---:|---:|---:|---:|---:|---:|---:|
| .25 | +.30 |0|0|1.020000|.300000|.050000|
| .125 |−2.4|.050000|0|1.010000|.324929|.012876|
| .0625 |−7.8|.043785|.023230|1.006560|.318785|.035951|
| .03125 |−18.6|.044525|.017529|1.006552|.319525|.027589|

The coarsest mesh hides disequilibrium. At .125 m the two schedules agree despite .05 zero-load adjustment. The equilibrated seed changes by at most a few parts in 10¹⁵ in the schedule comparison, and the initial raw Γ is 1.02 J/m. On the finest grid supercritical full-step ΔΓ=.226859 J/m, equal to drive work to roundoff. Subcritical profiles remain unchanged. All endpoints satisfy irreversibility and both bounds.

Maximum absolute projected residual 2.46e−11 in independent quadrature, 2.27e−11 in production replay, against 1e−8 in this test. At full saturation the finest constant field produced a 1.17e−11 J/m absolute midpoint-work difference, exceeding an initial 2e−12 plus 1e−12 relative arithmetic check. It is a cancellation test of the SIPG constant null mode. Checked absolute endpoint and increment against exact 6 and 4.8 J/m, measured the discrepancy and scaled the arithmetic comparison by the absolute quadratic terms before cancellation. Maximum independent vs C++ energy discrepancy 9.48e−12 J/m. No production tolerance changed. ASPECT single-rank replay times .115, .215, .706 and 2.92 s, excluding the external obstacle calculation.

## Fixed recoverable shear

At fixed engineering shear a on existing support A:A=a²/2. With magnitude b=12, shear modulus G=10⁶ Pa,

~~~text
H = b φ (1+φ)/(1−φ)²                 H′ = b (1+3φ)/(1−φ)³
F = H/(1+H)                         ψ = G a²/(2H)
Y = −∂ψ/∂φ at fixed a = G a² H′/(2H²)
~~~

Use the actual degradation's storage and driving factor with force G a/F. Check against the closed forms and centered energy differences for φ=.005,.05,.2,.6,.95,.995 and a=−.005,0,+.005. The [54 measurements](derivatives.csv) give maximum relative defects 1.12e−6, 1.12e−8 and 5.85e−10 as the perturbation decreases from 10⁻³ to 10⁻⁵ times the distance to the nearest bound. Zero shear gives zero. Finite positive H only.

**First unresolved physical equation.** Specify the evolution of recoverable shear and its energy exchange when support appears or vanishes. At H→0 a fixed nonzero shear would have divergent storage. Assigning zero on a newly active point and unloading a disappearing point need a justified balance with bulk, fracture and dissipation, including signed slip. Deleting a loaded spring would lose energy. A local derivative on existing support cannot select this rule, establish connectivity, initialize frictional age or advance a material tip. Those decisions precede coupled growth. Fixed-support verification can continue independently.

## Reproduce

Use the overnight environment with the 4C executable and original pilot. Fresh scratch only. Assembly and replay run initialization at time zero. The test stages live in external text files. No event or seed checkpoint is involved.

~~~bash
bash "$g/6/build.sh" "$w"
bash "$g/6/rows.sh" "$w" assemble
mkdir "$w/phase-tables"
python3 -B "$g/6/section.py" "$w" "$w/phase-tables"
bash "$g/6/rows.sh" "$w" replay
python3 -B "$g/6/section.py" "$w" "$w/phase-tables" verify
python3 -B "$g/6/plot.py"
~~~
