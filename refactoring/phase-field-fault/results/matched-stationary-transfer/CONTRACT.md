# Discrete transfer contract

At one straight, tip-free material station use a unit of strike. The normal
coordinate r runs from −4ℓ to 4ℓ through both intact flanks. Cell i has
endpoints r₀+iδ and r₀+(i+1)δ, δ=ℓ/N. The rule gives ξ in (−1,1) and
physical dr=δw/2 in m. Map q to i·order+q. Discontinuous phase rows 3i+j
are the Bernstein coefficients left, middle, right in x=(1+ξ)/2. Preserve
both sides of every face including the center. Continuous Q2 displacement
nodes 2i+j share endpoints. All quantities below are SI per unit fault area.

## Before freezing

Use the 15D incoming and accepted coefficient vectors and their native t, A,
∑|δA| and ∑|δU|. At a sample take φ=N·D, H=mφ(1+φ)/(1−φ)² and F=H/(1+H).
Check zero resistance A=Ht/G, including exact A=0 at φ=0. The initial
engineering strain Z=t/G+A must be affine in each cell. The two stress
moments ⟨t⟩=T, ⟨ξt⟩=0 are equivalent to shared Q2 equilibrium with bottom
pinned and a free top. Integrate Z for the absolute virgin displacement.
Verify U=∫A dr, Δ=U+LT/G, ∫[t²/G+GA²/H]dr=TΔ and
∫[GA²/H+(t−T)²/G]dr=TU. The H=0 spring contributes zero. Relative
displacements, work and energy changes start at zero. Signed counters
start at A and U. The elastic history has no elapsed physical time.
Initialize age to 1 s for signed friction.

With Kf=60000 J/m³, ℓ=0.0625 m and penalty 90, retain every original row

    R(v) = ∫(Kf−H′ t²/(2G))v + 2Kfℓ² φ′v′ dr
         + 2Kfℓ² Σ [90 [φ][v]/δ − {φ′}[v] − {v′}[φ]] .

Jumps are left trace minus right trace, braces are averages. Include
H′(0)=m. Exclude only the two prescribed outer traces from the obstacle
checks. Keep |R| on free rows and max(0,−R) on lower rows below 1e−10
J/m². The projected defect |D−clip(D−R/(Kfδ/3),lower,1)| must be below
5e−10. Repeat with D as the obstacle for further damage. At fixed D and
prescribed U scaled by λ, R(λ)=R(0)−λ²[R(0)−R(1)]. Report both raw and
threshold crossings. No phase correction or clipping of physical rows.

## Frozen increments

Let Dᵤ differentiate shared Q2 displacement and W=diag(dr). For half duration h
and midpoint displacement increment z from one immutable accepted parent use

    g = F(t/G+A)−A,    c = ∫F/G dr,    B = Fᵀ W Dᵤ
    hV+c f = ∫g dr + Bz,    hq = g+F(Dᵤz−f/G)
    t₊ = t+2G(Dᵤz−hq),    A₊ = A+2hq,    f₊ = 2f−∫g dr/c .

Use signed A with age evaluated at h from the accepted age, updated at
2h from that same parent. The weakening bound uses ∫H/G dr. Test the
actual signed tangent against centered differences at fixed parent.
The interior mechanical rows use DᵤᵀW(t/G+Dᵤz−hq). Compare energy change
plus 2hfV to midpoint wall work. Require 2hfV=∫2f hq dr and integrate
absolute and signed increments separately. Publish only a successful
trial. For reversible f=0 use slip control with moving top and fixed
bottom. A negative row above the incoming maximum diagnoses suppressed
growth and must leave the frozen phase untouched.
