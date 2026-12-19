# ASPECT: The Advanced Solver for Planetary Evolution, Convection, and Tectonics.

A parallel, extensible finite element code.

## Overview
- ASPECT is a C++ CMake project
- unit tests are in /unit_tests/ and are implemented using the Catch2 framework; they are run via ``aspect --test`` (also wired as a ctest target)
- tests are in /tests/, can be run using ``ctest``. By default only a small subset runs; enable the full suite with ``make setup_tests``. Also see /doc/sphinx/user/extending/testing/running-tests.md
- use ``./aspect --validate parameter-file.prm`` to parse a parameter file and exit, reporting any syntax or parameter errors without running the simulation
- instructions for code formatting, use ``./contrib/utilities/indent`` at /CONTRIBUTING.md

## Layout
- ``source/`` and ``include/aspect/`` — paired implementation and headers
- ``tests/`` — integration / regression tests
- ``unit_tests/`` — unit tests
- ``cookbooks/`` — example programs / tutorials
- ``benchmarks/`` — similar, but for benchmarks
- ``doc/sphinx/`` — user documentation
- ``contrib/`` — vendored third-party code; do not casually edit

## Plugins
New physics is usually added as a plugin under matching directories in ``source/`` and ``include/aspect/``. See ``doc/sphinx/user/extending/write-a-plugin.md`` and ``doc/sphinx/user/extending/idea-of-plugins.md``.


<!-- phase-field-fault-refactor:begin -->
## Phase-field fault solver refactoring on ASPECT 3.1.0

For current capabilities and entry points use the [implementation guide](refactoring/phase-field-fault/IMPLEMENTATION.md). The [working record](refactoring/phase-field-fault/STATUS.md) records completed increments. On the experimental nodal branch, coupled cohesive mechanics requires a supplied curve. A finite seed can grow on a fixed full-depth horizontal guide with stationary elastic cuts. Transported cohesive curves and the other stationary providers retain frozen damage production. The stock seed solver, granite inputs and native partition checkpoints are historical at `9299265e0`. Earlier assignments and roadmap targets describe their own revisions.

### Scientific acceptance and design priorities

**Scientific correctness is a condition of acceptance.** State the discrete equations, admissible states, stage times, units, constraints and accepted-history update. Check an operation that affects the result against an independent reference. Agreement with an older executable establishes behavioral agreement. Localize a discrepancy with the equations before adopting the result.

**A production algorithm must be usable over its declared range.** Check numerical stability under relevant timestep and mesh changes, convergence under representative loads, bounded failure with clean recovery, and computational cost at matched physical accuracy. Count rejected attempts, full-system solves, time per simulated interval, and memory where scale matters. Repeated rejection of valid supported states or prohibitive cost requires a change in algorithm or an explicit qualification of support. Record these measurements early enough to inform the choice of algorithm. Increment 1 used the nested working-set iteration as its behavioral reference for fixed-row extraction. The subsequent combined-Newton increment evaluated the production algorithm.

Among candidates that meet those conditions:

1. **Prefer clear ownership, readability, generic use and modularity.** A new friction law should enter through the resistance interface. A different fault trace should enter through geometry and transfer. A change in phase-bound policy should reuse either fixed-row linear backend. Check one such substitution relevant to the current change. Keep a concrete implementation while one suffices.
2. **Use measurements to decide on further optimization.** Prefer the simpler implementation when cost and robustness are comparable. A substantial, reproducible improvement on the intended workload can justify added complexity in the module that owns it. Show the benefit and the test that protects it.
3. **Deliver the three paper applications through ordinary inputs and plugins.** These are a final capability target. Use them to test the general implementation. BP3 exercises a prescribed mature fault. Granite exercises evolving cohesive damage and friction. The regional subduction case exercises a prescribed curved mature fault with gravity, regional material properties and the selected pressure model. Provide a runnable configuration and a verified physical interval for each before paper-code closeout. Keep specimen names, station numbers and case constants in inputs, plugins or tests.

Name public operations so the caller can tell which entity they change and which data they use. Define project-specific quantities in the owning header. Preserve the user's uncommitted sources, configurations, outputs and checkpoints. Pin the actual implementation baseline, including relevant local changes. The historical donor, if present, is read-only evidence. Use separate destinations for baseline and candidate runs.

### Mathematical consistency and scientific traceability

- Treat the mathematical framework as an independently maintained specification. Never infer that an implemented equation is scientifically accepted merely because it exists in production code.

- Before changing a constitutive law, identify its governing equations, physical assumptions, independent variables, stored energy, dissipation, and limiting cases. Distinguish physical assumptions from numerical approximations and implementation choices.

- Maintain explicit correspondence between the mathematical framework, manuscript, implementation and independent verification cases. Report discrepancies before attempting to reconcile them.

- Distinguish author-approved decisions, proposed formulations and unresolved scientific questions. Never silently promote a proposal into an accepted modeling assumption.

- Treat solver unification as an architectural objective. Establish mathematical equivalence independently wherever equivalence is claimed.

- Prefer the simplest formulation that satisfies the physical and numerical requirements. Explain why a simpler alternative fails before introducing additional mathematical or software complexity.

- Write derivations and implementations so that the scientific author can reconstruct the reasoning without relying on conversation history.

### How to make a change

- For a solver-unification task, trace both production routes and their callers across the branch. Keep the ownership review branch-wide and limit implementation to the increment assigned by the author.
- Start at the ordinary Simulator call site and identify the owner of each persistent quantity. Let the material model evaluate a local response. Let the Simulator coordinate solves, retries and acceptance. Give geometry, FE operators and physical history the responsibilities described in the plan.
- Read the nearest release implementation and its callers before adding an interface. Reuse compatible variable declarations, assemblers, FE data, constraints, solver and output infrastructure. For a custom operation, name the actual upstream interface and the mathematical or lifetime mismatch. Keep common-core changes small and independently reviewable.
- Keep the accepted parent immutable throughout an attempt. Re-evaluation, Jacobian assembly, line search and output may execute more than once. Rebuild trials from the same parent and publish the converged fields together once the step is accepted. A retry with a new duration starts again from that parent.
- Write code in the style of its neighbors. Keep short function signatures on one line. When a declaration or definition needs wrapping, put one parameter per line and align parameter names where that makes the list easier to scan. In ASPECT declare_entry calls, start the description on a separate line and wrap long descriptions as in nearby material models. Read the checkout’s contribution rules, formatter configuration and PR template. Use Doxygen for public interfaces and non-obvious persistent state. Explain units, stress frame, stage factors, measures and collective calls at the point where a wrong interpretation changes the result. Keep related residual and derivative calculations easy to read together.
- Prefer a small public interface with visible data flow. A short top-level call that hides an entire second timestep driver fails review. An optional handler earns its place by owning a coherent resource or operation. Keep experimental selectors, environment hooks and run-specific names out of production interfaces.
- Before adding or retaining a file, class, or forwarding header, identify the responsibility it owns and its production callers. Keep a small operation with the existing owner when the separate file only forwards, duplicates a formula, or makes a reader follow an extra include. Keep a separate unit when it exposes an independently used contract, registers a plugin, isolates a real dependency, or contains a coherent operator. Review these choices across the final branch diff, including installed callers. File length alone does not decide placement.
- Preserve the ordinary ASPECT path when the feature is off. Keep fixes to the scientific method distinguishable from code movement and shared API changes. Keep worktree planning material separate from patches prepared for upstream review.
- For a change visible to an ASPECT user, begin with the smallest realistic .prm example and name the nearest existing ASPECT example to follow. Show what the scientist edits to change one physical assumption. Keep numerical implementation choices internal wherever the physics determines them. Put ordered spatial data in files with documented units and identity. Before handoff, read the example as a new user and trace each setting to the calculation it actually controls.

### Editing established ASPECT core

- Read the release implementation, its callers, and the closest existing extension point before changing shared simulator, parameter, assembly, or solver code. Prefer a small opt-in addition or dispatch call. Keep the numerical implementation with its owner and preserve existing defaults and the meaning of old parameter files.
- Retain existing upstream lines, comments, interfaces, and control flow wherever practical. Revise or remove them only for a concrete correctness or integration need. Avoid incidental renaming, reordering, formatting, and cleanup. A targeted edit or shared extraction is appropriate when an additive workaround would duplicate a solver or introduce a second owner of state.
- Review the final diff as if the author of each affected line were reviewing the patch. For each substantive core change, identify the release file/symbol, why the existing extension point was insufficient, the existing callers affected, and the regression that exercises their previous behavior. Distinguish changes to upstream ASPECT from refactoring code introduced on this branch. Keep an independently useful core change separately reviewable when practical.

### Phase-field fault architecture

The target is one coupled Newton driver with a growing cohesive formulation and an explicitly mature frictional specialization. The nonlinear driver owns bound classification and step selection. A linear backend solves for the rows and increments supplied by its caller. ASPECT owns physical-time scheduling and acceptance. The material owns accepted physical history. A previous active set is a numerical guess. Preserve this distinction on restart, rejection and mesh changes.

A mature frictional fault has prescribed phase and zero recoverable cohesive traction and storage. Its fault-rate floor and prescribed rates still apply. A cohesive fault can retain stored shear when damage production is frozen. Cohesive and mature faults use the implicit-midpoint Maxwell update. Both frictional routes evaluate age at the physical midpoint. Mature RSF advances the vertex ages at their trial rates before spatial interpolation. Signed cohesive RSF advances each material station at its interpolated rate. Keep these scientific choices explicit wherever they affect the residual and tangent.

- Phase-field laws, reference profiles and field operators must be usable without a reconstructed fault. Fault reconstruction consumes the bulk phase. Trace ownership, segment projection, normal integrals and slip transfer belong on the fault side. The ASPECT storage mechanism for a field does not decide who owns its physics.
- Document a constitutive choice where it is selected. Qualify crack geometry, energetic degradation and their coupled calibration separately. At handoff name the supported combinations and a test that would fail for an unsupported substitution. An observer comparing two exports must be paired with an independent check of the operation the paper example relies on.
- The fault owns its Maxwell update, stress history, stress contribution to Stokes and physical stress diagnostics. Fault cases run with ASPECT's original elasticity disabled. Use its generic Stokes assembly, material output base interfaces, FE infrastructure and compositional storage where their contracts match. All fault-specific physics remains independent of the original elasticity rheology, its stress conventions and its two output types.
- Give each public production type a durable physical or numerical responsibility. Match declaration and definition paths under `include/aspect/` and `source/`. At handoff, name its normal caller and the nearest release analogue. Keep global FE/MPI operations and accepted-state publication out of local constitutive evaluation.
- Trace each reused field or output to its consumer. Check units, stress frame, time level and weak form on an input where a wrong match changes the answer. Resolve coupled convergence before deciding to accept. Review the release-to-worktree diff and answer “Which production class or core edit exists only because of this test specimen?” Give the caller and the physical reason for each disputed edit.
- Start fresh-run controls from initial conditions in fresh directories. The prototype stationary checkpoints are retired. Exercise the qualified mature and prescribed cohesive curve restart formats as documented in the verification guide. In-memory retry always rebuilds from the same accepted parent. Preserve the donor as read-only scientific evidence.

### Working agreement

Finish the requested increment and present the code and evidence for review. Make routine implementation decisions locally. If a baseline disagrees with an independent check, locate the first failing equation, row and physical state. Isolate an unambiguous implementation defect for a separately reviewable fix. Bring a choice that changes the intended model or accepted discretization to the author. Continue independent work in either case. If an instruction would compromise the equations, obscure a significant failure or force a benchmark-specific rule, say so plainly, show the consequence and propose the smallest sound alternative.

At handoff, update the working record with the exact commands, results and next action. Show the normal call path, the equation and state owner, and the smallest representative public header and implementation a human should read. Keep the active design in one guide as code lands. Use the project's scoped tests and the checkout’s formatter. Default to four or fewer total local workers on the author's laptop and record the rank/thread layout for comparisons. Publishing changes or submitting cluster jobs requires a separate request.

Use the evidence suited to the question. For solver equivalence, give a compact table of corrections, true residuals, bound reactions and acceptance outcomes with their tolerances. For a physical or performance experiment whose result depends on a spatial pattern or trajectory, include a reproducible figure with units, caption and command.

When referring me to a local file, print its full path relative to the worktree root in a fenced text code block, one path per line. Use the actual path in the relevant worktree so I can distinguish the refactor from the donor. Put line numbers and explanations outside the block so I can copy the path directly into my editor. Omit clickable Markdown links for local files. Apply this rule to both progress updates and final replies.

### Architecture guidance

When changing a production interface or introducing a scientific concept, choose its owner from the mathematics, the ASPECT call path, and the accepted project roadmap. The first benchmark that exercises a concept is evidence about how to test it; it does not determine who owns it.

Before settling the interface, try one concrete change already named in the roadmap. Which files would a maintainer have to edit? Which modules would acquire a new dependency? If changing a phase law would require editing fault geometry, or removing the fault would remove a generally useful phase operation, revise the ownership in the current change.

Implement the behavior assigned to this increment. A small function or concrete type in the right module is sufficient until multiple behaviors justify a common interface. If the task suggests a design that conflicts with these principles, point out the conflict and use the simpler durable design when it preserves the assigned physics and scope.
<!-- phase-field-fault-refactor:end -->
