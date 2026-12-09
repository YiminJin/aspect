# Finite slip on the prescribed translating 45° fault

## Preflight agreement and frozen design

Reviewed base `e27d3ed3e574e67e339e3ca3c8152262273e5f86` on `experiment/nodal-cohesive-friction`. The production executable, distributed Krylov tolerances and six-point rule come from this base. The benchmark adds the `finite-slip` load to the existing nodal pilot. Its static control uses zero rock, boundary and curve speed. The translating control uses 6 m/s for all three. Each has 64 × 32 cells, one 10 ms step, four free material vertices, frozen cohesive damage, G = 1 MPa, bulk viscosity 100 MPa s, dashpot impedance 30000 Pa s/m, and one thread per rank.

In material coordinates, the initial damage and engineering slip rate are 0.04(L+R) and 4(L−0.65R) s⁻¹. L and R are unit-peak tensor-product quadratic B-splines at (0.78125, 0.359375) and (1.0625, 0.640625) m, spaced internally at 1/16 and 1/32 m along x and y. The signed moment is the area integral of the Q1 material shape function times the local rate. The consistent arclength mass times the four reference speeds equals these moments. Quadrature splits both axes at the spline breaks and splits the Cartesian integration at the projections of all element knots. Orders 8 and 12 agree to 5.21e−18 m²/s in the moments and 2.23e−16 J/m in work. The independent coordinates, support ranges, line mass, signed rates and force-row integrals are in [preflight.json](preflight.json).

With h = 0.005 s and B = 1/(1+hG/η), the reference parent is p₀ = 2500/B + Gh r and a₀ = C(φ)(2500−Nᵀf)/(GB)−hr, where f = η_d V. Only the initialization uses the reference tractions. The ordinary solver determines its local rate and free nodal velocities. The resolved rigid stage is 2500 Pa, and the full-duration recoveries at midpoint receivers are p₁ = 5000−p₀ and a₁ = (2B−1)a₀+2Bh r. Material x is x−0.03 m at midpoint and x−0.06 m at endpoint in translation. The intact reservoir prescribes 2500.125 Pa resolved stress, zero damage and zero strain throughout, including the outgoing leg. Whole-domain errors include that trace and numerical tails.

For the Q2 representation bound, cellwise L² moments use split Gauss integration and extrema of the polynomial error on each piece. The y factors are represented to rounding error, and the two projected supports are disjoint. At shifts 0, 0.03 and 0.06 m the whole-domain bounds are 3.8e−10, 14.156 and 49.836 Pa. Deliberately using 0.06 m in place of 0.03 m in the analytic parent changes the native samples by up to 10544.27 Pa.

## Gates fixed before the first simulation

- Each signed nodal rate and step work must agree within 2%. Reference work is 0.402211779108324 J/m. Weak nodal resistance reactions, bulk versus nodal work, and the accepted slip increments use the existing pilot tolerances.
- At the rigid trial the physical Q2 x-bubble total and slip-term error must each be within 2% of the reference slip magnitude. The static slip term is −18.51759264 Pa m, and the translating term is −17.03618523 Pa m. In each case the Maxwell term has equal positive magnitude.
- For each arriving, rigid stage, recovered and published stress field, gate the maximum over all native receivers at 600 Pa and the physical-area-weighted RMS over the union of exact supports at 200 Pa. Save each lobe and the exterior as separate diagnostics.
- At the native receiver nearest (1.5,0.8) m, require the rigid arriving/stage/recovered values to agree with 2500.125/2500.000/2499.875 Pa within 0.01 Pa each. The moving incoming field compared offline with the endpoint departure must miss by more than 7000 Pa.
- Check ordered vertex IDs, node coordinates, segment membership and interpolation weights, mapped integration weights, constitutive identities on the actual incoming histories, and the fixed-history tangent. Frozen-damage centroid tolerance is 0.001 m, with initial x = 0.921875 m. Save shear-rate and engineering-strain errors for each material segment. Compare MPI outputs keyed by physical cell and quadrature index, or by material vertex.

## Reproduction

From the repository root, with the reviewed Release build and its MPI environment, use a fresh output directory.

```sh
export PATH=/opt/openmpi/5.0.6/bin:$PATH
export LD_LIBRARY_PATH=/opt/openmpi/5.0.6/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export OMPI_MCA_accelerator=null
bash refactoring/phase-field-fault/results/finite-slip-45/replay.sh \
  build-maxwell-curve/release /opt/openmpi/5.0.6/bin/mpiexec /tmp/aspect-finite-slip-45-replay
```
