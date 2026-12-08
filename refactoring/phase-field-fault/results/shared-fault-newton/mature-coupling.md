# Mature section balance, backtracking and publication

The mature mechanics call in the Simulator sets the incoming nodal rates, assembles the constrained Stokes load, builds the block preconditioner and invokes `StokesSolver::solve_mature_fault_newton`. The shared driver tests two physical quantities. The bulk norm is the Euclidean norm of the free scaled Stokes residual. Its target includes the cancellation floor of 64 machine epsilons times the load norm. The section norm is the maximum absolute force residual divided by the local force scale over free rate vertices. Its target here is 1e−12. The mechanical system has no phase rows. A prescribed rate can carry a nonzero reaction.

For a Jacobian with bulk block A, slip-load derivative B, bulk-to-section derivative G and positive rate tangent K, the mature adapter solves `(A − B K⁻¹ G) dx = b(V) − Ax + B K⁻¹ r` and recovers `dV = K⁻¹(G dx + r)`. Both uses of the section imbalance r survive a zero bulk increment. The increment is zero at each prescribed rate and an active lower bound. Every trial uses the retained bulk and rates. Positive-duration acceptance of the material timestep publishes the returned rates, age, slip and endpoint stress.

## Work and accepted states

The serial five-node prescribed-rate run gave the following results on the reviewed baseline and shared driver. Each power-of-two line search started and stopped at fraction 1 on this input. The native timing output gave one initial Stokes assembly plus one per accepted correction. The constant positive 5 Pa compression keeps the trial admissible before assembly. ASPECT's Stokes residual postprocessor supplied the independent counts and Krylov histories of the condensed solves.

| Time (s) | Corrections | Attempted fractions | Condensed solves | Bulk/section evaluations | Final bulk / target | Final section / target |
|---:|---:|---|---:|---:|---|---|
| 0 | 5 | 1 × 5 | 5 | 6 | 8.80792e−17 / 2.58539e−12 | 1.60338e−13 / 1e−12 |
| 0.0125 | 3 | 1 × 3 | 3 | 4 | 1.88841e−16 / 2.0612e−14 | 3.12938e−14 / 1e−12 |
| 0.025 | 3 | 1 × 3 | 3 | 4 | 2.37799e−16 / 3.38338e−14 | 3.73608e−17 / 1e−12 |

At 12.5 ms the initial bulk and normalized section norms were 0.020612 and 0.01368. The independently integrated free section residual at the endpoint was at most 3.12734e−14 relative to its local force scale. The three prescribed reactions ranged from 0.317301 to 0.634511 Pa m. Free station 1 reached 0.21908174760620791 m/s, age 7.1118282797254988 s and cumulative slip 0.0027385218450775989 m. The baseline and candidate produced identical native output comparisons at all three times, including 144 bulk samples, five rates and their histories, traction data and work. Every printed intermediate Newton norm and the saved Krylov residual histories matched.

The full prescribed-node check covered one and two MPI ranks with Newton, one rank with Picard, a checkpoint continuation and rejection of the completed 25 ms attempt followed by two accepted 12.5 ms steps. The retry and checkpoint comparisons were exact at the common accepted times, including the 25 ms work of 0.0250974758825466 J/m. Only the three accepted times produced material exports. One/two-rank endpoint stress differed by at most 2.71e−16 Pa and work by 5.56e−17 J/m. Picard and Newton endpoint stress differed by at most 7.86e−15 Pa.

## Coupled action

On the dipping, filtered section the native probe measured 0.0907698 Pa m of initial imbalance and 0.0463337 Pa of normal-filter change. Every rank contributed at least 466 active Q8 points. With a centered perturbation of 1e−4, the recovered direction's force derivative differed from finite differences by at most 4.29e−10 Pa m on an action of 0.09077 Pa m. The probe checks cancellation of the original nonzero imbalance to 1e−12 times that imbalance. It also tested pure velocity, pressure, slip, mixed, and floor directions at 1e−3 and 1e−4, using the original tolerance of 3e−10 plus 12 h² times the action scale. The one-sided floor check used viable rate perturbations. Same-rank tables were byte identical across executables. The separate prescribed-node tangent included 0.000904266 Pa m from the element shared by a free node and a prescribed node. Omitting this contribution fails the existing finite-difference check. All prescribed increments were exactly zero.

## Strict mixed-wall startup

On the two-cell mixed-wall startup the first three accepted fractions were 1. The fourth accepted fraction was 2⁻¹³. Both executables took 42 accepted corrections, then exhausted all 25 fractions from 1 through 2⁻²⁴. The last retained bulk norm was 0.00344905 against 1.90476e−12 and the section norm was 0.00181104 against 1e−12. Code-level tracing at native Stokes assembly and rate installation matched every trial and every printed residual through failure. Neither executable published an endpoint.

The baseline made 596 Stokes assemblies and exited with its final rejected scratch rates. The shared driver made 597 assemblies. The extra assembly restored the retained rates (7.593086655468694, 9.8809420563268713) m/s and their Stokes load. The last rejected scratch rates were (7.5930866412312055, 9.8809420729411794) m/s. The accepted physical history was untouched throughout this failed initialization.

## Replay

Use the checkout root, one thread per MPI rank, a Release SDK and the midpoint qualification plugins. The trace and the native actions ran on one and two ranks, with the two processes sharing one physical CPU for both builds. The frozen executable SHA-256 was `0bb6ee1d1b7d9d0da2de33fb32935b0cb1ebb229e1bb7afe496954e00662d3c4`. The first shared-driver executable had SHA-256 `91200a7a827170073db346754be4e5ad4ccdbc16b99071bb5686d80dcce7159e`. The full replay, including the strict startup trace, passed again after linking the final unit tests, executable SHA-256 `f8f9eb08748b0ca3ad0eb4483fd0b52a7c872de54180440e530ebdefee6471c9`. Set `work` to a fresh directory and `base` and `candidate` to the two executable paths. The SDK variable here denotes the parent of the individual plugin build directories. Run the following commands in Bash.

```sh
checks=refactoring/phase-field-fault/results/shared-fault-newton
sdk=$PWD/build-maxwell-curve
base=$PWD/build-shared-fault-newton/baseline/aspect-release
candidate=$sdk/release/aspect-release
work=$PWD/build-shared-fault-newton-mature-replay
mkdir "$work"
export PATH=/opt/openmpi/5.0.6/bin:$PATH
export LD_LIBRARY_PATH=/opt/openmpi/5.0.6/lib:${LD_LIBRARY_PATH:-}
export OMPI_MCA_accelerator=null OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 DEAL_II_NUM_THREADS=1
cat > "$work/mpi" <<'MPI'
#!/usr/bin/env bash
set -eu
[[ $1 == -np && $2 == 2 ]]
shift 2
exec mpiexec --mca mpi_yield_when_idle 1 --bind-to none -np 2 taskset -c 12 "$@"
MPI
chmod +x "$work/mpi"
for side in baseline candidate; do
    exe=$base
    comparison=()
    if [[ $side == candidate ]]; then exe=$candidate; comparison=(--baseline "$work/baseline-work"); fi
    prefix="$work/$side-prefix"
    mkdir -p "$prefix/bin"
    ln -s "$exe" "$prefix/bin/aspect-release"
    ln -s "$PWD/benchmarks" "$PWD/data" "$prefix/"
    plugins=("$sdk/probe/libmature_newton_probe.release.so" "$sdk/bp3/libbp3_qd.release.so" "$sdk/layered/liblayered_moving_fault.release.so")
    taskset -c 12 python3 -B "$checks/mature.py" "$prefix" "${plugins[@]}" "$work/$side-work" --mpiexec "$work/mpi" "${comparison[@]}"
    taskset -c 12 python3 -B benchmarks/fixed_fault/coupled_newton/check_prescribed.py "$prefix" "${plugins[@]}" "$sdk/retry/libfixed_fault.release.so" "$work/$side-prescribed" --mpiexec "$work/mpi"
done
taskset -c 12 "$checks/trace-mature-failure.sh" "$base" "$candidate" "$sdk/parcel-probe/libparcel_probe.release.so" "$work/strict"
```

The last check uses GDB and the GNU/Linux x86-64 calling convention to count actual assemblies and inspect installed rates in the optimized executables. The mixed-wall plugin builds from the existing growing-fault transport benchmark.
