# Stage 13A · Fixed inclined band contract

Start at 07a431c3898210ebe0f5c8fa51aceb950145f6ed. The ordinary Simulator calls the cohesive midpoint system after transport. Its cache maps reference quadrature with JxW, associates history by cell and point, gathers a curve response, and scatters scaled momentum and pressure rows. The prescribed-curve material's Cartesian rule uses outer x and inner y indices. Its native block interpolator requires n² ordered samples. Never feed it a ragged set of normal segments. This private test replaces the spatial evaluator for an imposed trial, with no external load or equilibrium solve.

Use the continuous Q2 velocity and Q1 pressure blocks, z=h u in m, h=Δt/2 in s, π=p/G, fixed homogeneous walls and one pressure pin. The phase, geometry, frame and compression are fixed. On each affine cell γ(v)=t·∇v n+n·∇v t. Normalized patch rows are ∫fγ(v) dA with f in Pa and the separate bilinear action ∫Fγ(z)γ(v) dA. Compare every cell and assembled row before constraints. Test fields need not vanish on the boundary in the patch test.

For the imposed physical histories let E be the 3D deviator of the embedded plane strain. Form the intact whole-domain action

    ∫ [2 E(uₙ+z):E(v) + t₀/G γ(v) − π div v − p_test div z] dA

where uₙ here denotes cumulative displacement. Subtract ∫band [(aₙ−a₀)+h q]γ(v) dA once. The first part accounts for the accepted slip in parent stress, leaving exactly −∫h q γ(v) dA as the stage correction. The pressure and continuity coupling is the usual negative adjoint pair. A Dirichlet or gauge row has zero variation in the tested subspace.

For elastic B=1 and constant F=H/(1+H), native oriented stress τ (Pa) and recoverable engineering shear a start at 95 MPa and Hτ/G. With d=∫[F(τ/G+a)−a] dr, c=∫F/G dr, g=∫Fγ(z) dr, the compatible initial d is zero. Signed rates satisfy

    hW+c R(W,A_h(θ,W))=dℓ+gℓ
    T=P A_h(θ,W)
    hV+c R(V,T)=d+g
    hq=F(τ/G+a+γ(z)−R(V,T)/G)−a.

A uses the exact absolute-speed aging update with Dc=1 µm. R is signed A with radiation, using 70 MPa compression. W and V are m/s, q is s⁻¹. All trial evaluations and differences keep the accepted parent immutable. At fixed z vary the strain integrals, giving

    W′=gℓ′/[h+c(R_v+R_T A_v)], T′=P(A_v W′)
    V′=(g′−c R_T T′)/(h+c R_v), f′=R_v V′+R_T T′
    hq′=F[γ(z′)−f′/G].

Use the symmetric aging derivative at exact rest. On publication set τe=τ+2G(γ−hq), ae=a+2hq, dℓ,e=dℓ+2(gℓ−hW), θe=A₂ₕ(θ,W). Endpoint reaction is 2f−d/c. Check ∫hq dr=hV, ∫2hq f dA=∫2hV f ds, and the change in shear storage ∫[τ²/(2G)+Ga²/(2H)] dA against midpoint shear input minus this work, all per metre out of plane. A passive probe gets its own d and θ with no force or second work. At collocation start from matching histories, use identity P and test both values and derivatives.

Use independent polygon integrals and ray splitting on the same Q2 field before interpreting errors under mesh refinement. Distinguish spatial quadrature, interpolation of age and nonlinear return, FE field representation, and temporal subdivision. No transfer, movement, damage evolution or new production acceptance rule is being tested.
