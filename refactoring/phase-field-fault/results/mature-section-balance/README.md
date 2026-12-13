# Mature section balance

The tracked tree on `experiment/nodal-cohesive-friction` matched `a3185379c4b57f66ff5147ffdcdf84b25a0f46af`. Untracked plans and prior runs were left in place. [Reproduction](REPRODUCE.md) uses distinct run roots, freshly built plugins, Release, one thread per rank and sequential simulations on one or two ranks. The CMake build banner identifies configuration time. Use the hashes below for the tested binaries.

## Reading order (source inspection)

1. Follow `Simulator::solve_coupled_fault_newton` into `solve_mature_fault_newton` for current and trial merit. The supplied cohesive curve branches to `GrowingFault::advance_step` with signed station ages. Picard enters `prepare_iteration` and `check_convergence` on the Stokes signals.
2. Read `BulkPoint` and `SectionBalance` in the [header](../../../../include/aspect/simulator/solver/fault_stokes_coupling.h). [Sampling](../../../../source/simulator/solver/fault_stokes_coupling.cc) retains the true Q8 indices, removes prior projected interior slip and checks raw then filtered contact.
3. In [section assembly](../../../../source/simulator/solver/fault_section_balance.cc), follow `add_point` → `add_balance` → `sum`. The ordinary Stokes assembler and deal.II projection matrices supply bulk operations. Material vertex rows, midpoint age feedback and signed reactions belong to the fault. Picard freezes one bulk sample set. Newton reuses the resistance for the bulk derivative and composes Q8 → DGQ2 → Stokes.
4. `recover_endpoint` observes converged fields before the last spin and transport. `post_accept_timestep` invokes `accept_step` and publishes pending observations. Initialization measures directly there. Retries start from accepted history.

## Numerical checks

Across 22 mixed and floor frames we reconstructed Q1 weights from exported point data, advanced vertex ages for half the duration, integrated the stock or logarithmic law and checked the mass moments. Pressure and FE drivers check sampling separately.

| Maximum absolute difference | Observed | Allowed |
|---|---:|---:|
| Signed R including reactions (Pa m) | 1.67e−16 | 2e−14 + 1e−12 × magnitude |
| S (Pa m) | 6.66e−16 | same |
| Mechanical shear moments (Pa m) | 4.00e−15 | same |
| K columns 0, 1 at 1e−5 m/s (Pa s) | 8.64e−11, 7.30e−11 | 2e−11 + 1e−7 × magnitude |
| At 3e−6 m/s | 8.40e−12, 1.11e−10 | same |
| At 1e−6 m/s | 1.65e−11, 3.31e−10 | same |

These are centered differences of the independently integrated force at fixed parent and bulk fields. The native residual difference at 1e−6 m/s also passes the same mixed budget. At 0.0125 s on one rank, stock K01/K10 are 0.07050758/0.07034543 Pa s. The largest free relative force is 2.65e−13 (limit 1.01e−12) and the first imposed reaction is +0.34738525 Pa m. Subtracting 1 Pa s/m times speed again from the published shear in a temporary copy first fails the ID 0 moment at that step, 0.45598425 versus 0.47721432 Pa m, error −0.02123008 Pa m. On the floor case IDs 2 and 3 release after initialization. The retained ID 0 reaction starts at −0.00635577 Pa m.

The nonuniform curved Newton probe used 963 of 1,024 Q8 points (at least 466 per rank), so the rule cuts through cells. The filter changed compression by up to 0.0478229 Pa. Across velocity, pressure, slip, mixed, recovered and floor directions, the maximum momentum, continuity and section errors were 1.37e−11, 1.29e−13 and 1.70e−7 in the driver norms. All errors were below 0.149 times the per-action limit 3e−10 + 12 h² |action|. The adiabatic section pressure action was zero. The moving interior Picard check at step one kept indices 46, 47, 53, 54, 55, 61, 62 and 63 on cell 0_2:00. Hanging patch maxima over 213 rows and 756 DG coefficients include 2.05e−13 Pa m centered error and 7.57e−12 Pa published stress error (both limits 2e−10). Omitting the final spin fails xx coefficient 0 on that cell by 0.001071 Pa.

The Picard full and damped twins take six and five section corrections, respectively. The observed fraction is 0.757431876752 and the maximum increment error is 1.30e−14 m/s against the dense solve (3e−12 absolute budget). The blocked correction still fails. The original 8 m/s translation still fails at Picard startup before publication. Newton completes in 7 and 4 corrections. The 0.1 m/s split control succeeds on both paths.

With the small prescribed patch, 61 raw violations inside the region close under the 20 m filter. The worst accepted sample goes from −31.7383 to +47.7068 MPa. Releasing one endpoint rejects raw contact. Stronger tensile stress rejects filtered contact. Each rejection emits nine diagnostic rows and no accepted history. On both layouts recovery veto and timestep veto match clean accepted fields, clocks and observations after retries at 0.5 and about 0.8950221 s, respectively, then at 1 s. Resuming reproduces the last observation. Disabling recording leaves the fields unchanged.

## Support, scale and precision

A private relink of `5f204fed6` with the two-point test reproduced the old rejection on one and two ranks. The first bad classification was vertex 0 at D = T = 0 Pa and V = Vref = 1 m/s. It claimed missing support even though M = 0.5 m. The analytic values passed. The old guard failed 13 message checks in serial and 26 per rank across split and single-owner layouts. During verification the exception formatter wrapped three expected substrings. The permanent test reads `print_info` to check the diagnostic independent of wrapping.

For ξ on [0,1], integrating 1−ξ and ξ gives 1/2, either square gives 1/3 and their product gives 1/6. With unit width, κ = 1 Pa s, χ = 1/m and constant resistance, each supported row has M = 0.5 m and the determinant is 1/12 (Pa s)². The test uses 32 machine epsilons in the stated units for zeros, matrix entries and determinant, and relative bounds for nonzero forces and scales.

| D, T (Pa) | V, Vref (m/s) | R, S (Pa m) | Decision |
|---|---|---|---|
| 2, 1 | 1, 0 | 0, 1 | balanced |
| 2, 0.5 | 1, 0 | +0.25, 1 | relative error 0.25 |
| 0, 0 | 1, 1 | 0, 0 | supported, reject |
| 0, 0 | 2, 1 | −0.5, 0 | supported, reject |
| 0, 0 with χ = 0 | 1, 1 | 0, 0 | M = 0, reject |
| 1e−18, 0 | 1, 1 | +5e−19, 5e−19 | relative error 1 |

In the last row K times a uniform correction gives half that correction per vertex. The ideal 1e−18 m/s correction added to 1 m/s rounds back to 1. The next larger double is 2.22e−16 m/s away. Exact-zero acceptance would leave a nonzero relative error of one at the nearby small load. No new scale or acceptance rule is proposed.

An ordinary input can reach zero scale. With the benchmark linear dashpot set to zero impedance, zero applied shear and positive initial speed, **both** solvers reported vertex 0, M = 0.50000000000000022 m, R = −0.00023809523809523853 Pa m, S = 0 Pa m. These are the initial 0.001 m/s, χ = 1/m and stage viscosity (0.05 × 10) / (1 + 0.05 × 10 / 10) Pa s integrated over half the section. No tested stock or BP3 input reached either limit. By inspection regularized friction is positive at finite positive age, speed, compression and ordinary representable parameters. The tiny case uses a zero-strength law and a 1 m/s lift. BP3 supplies a 1e−9 m/s lift. Other plugins and underflow at extreme parameters remain unqualified.

## Matched runs

| Check | Baseline | Shared rows | Final |
|---|---:|---:|---:|
| Unit cases / assertions | 81 / 3312 | 81 / 3312 | 82 / 3394 |
| CTest passes / selected | 12 / 13 | 4 / 5 | 12 / 13 |
| Mixed driver, s | 12.713 | 12.629 | 12.841 |
| Coupled driver, s | 51.677 | 53.050 | 52.482 |
| Picard twins and blocked case, s | 12.194 | 12.435 | 12.303 |
| Hanging patch driver, s | 8.780 | 9.133 | 8.987 |

Wall times include launch, I/O, validation and expected failures. One run per driver per build, with some concurrent compilation. The four-driver total changed from 85.36 to 86.61 s (+1.5%). These measurements cannot resolve small performance differences.

The two-rank unit filter passed 159 assertions on each rank. All seven installed groups passed (layered, energy, energy MPI, ridge, pressure, signed curve and scalar transport). The single CTest failure throughout was `pressure_constraint`. At step zero minimum and average pressure differ from the checked reference by 2.5e−6 and 2.0e−6 Pa. The complete Numdiff failure matches after removing only run roots and `statistics.notime` matches byte for byte. The other five historical ordinary failures were outside this selection. Astyle 2.04 suggested the same lines before and after. The diff whitespace check passed.

The serial curved Newton run took 5, 4 and 3 corrections through 0.025 s. Last bulk residuals were 2.19e−16, 3.29e−17 and 4.47e−17 (goals 3.23e−14, 3.79e−14, 5.05e−14). The largest final free section norm was 3.73e−15 (goal 1e−12). Picard took 28, 13 and 13 iterations, ending at a relative bulk residual of 1.09e−13. Neither repeated a step. The forced Newton retry took 5, 4, 4 and 3 corrections, rejecting the first 0.025 s attempt and accepting two 0.0125 s steps.

Each candidate matched 667 baseline physical files byte for byte, including returned rows, coefficients, histories and observations. The comparison also matched 2,376 selected lines across 103 logs (iterations, attempts, residuals and contact outcomes). The one-rank curved runs gave these same GDB counts across the three builds.

| Route | Bulk samplings | Midpoint RSF calls | Whole-process MPI_Allreduce calls |
|---|---:|---:|---:|
| Newton | 18 | 14,445 | 17,166 |
| Picard | 60 | 289,863 | 37,375 |

By inspection the two existing validity reductions each carry one more unsigned flag. Force, diagonal, upper, lower and scale still reduce in that order. Only a zero global scale triggers a further support vector sum, with no new FE or friction evaluation. The counters measure calls only.

### Tested executables

Release SHA-256 values in baseline, `5f204fed67a850c09f71fe89e15036e09a09a117`, final source and installed order. The final source is the commit containing this report. A changed unit-test assertion required relinking after the first final build. The final suite and install used that relink.

~~~text
fbb06ba7f128b5c26c6bd7d6d09ec81f7cbd6a04dc96283d61f6e84b3c378d36
aeb2611bc416e6c488d0f6f470d090024becd9fc010a086d949b35e88088820c
40148d7a37db60a7e4a46b7466e5d45a8155e9d62db3d2e54addc5673014978c
dd5a5a392250694a201b4d995d257efa10cbed7d9050b1678ede27c577705181
~~~
