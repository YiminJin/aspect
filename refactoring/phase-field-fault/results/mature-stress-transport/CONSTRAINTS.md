# Strong prescriptions on stored mature stress

The field stage owns the xx, yy and xy DG coefficients throughout the physical step. A strong prescription on any of these fields conflicts with tensor transport and publication. The installed `0e45beecc` executable accepted the homogeneous case with `Prescribed solution = initial composition` on x < 0.51 m and wrote label tables at 0, 12.5 and 25 ms. The original input and log are in `build-mature-transport/admission/prescribed-before`.

The field stage in `1571296ec` checks the selected tensor components against ASPECT's current affine constraints at initialization and each attempted physical step. The scalar explicit field uses the same check for its own field. The ranks reduce the index of the first affected composition before reporting the error. Mesh, velocity and temperature constraints can coexist with unconstrained DG stress.

| Installed homogeneous 8 × 8 box | Accepted times on one rank | Accepted times on two ranks | Observation |
|---|---|---|---|
| Picard, composition prescribed in the bottom-left corner | None | None | Diagnosed prescribed DoFs on fault_stress_xx during initialization |
| Newton, same corner prescription activated at t > 0 | 0 s | 0 s | Diagnosed fault_stress_xx before transporting the parent for the first physical step |
| Picard, temperature prescribed to 301 K on the left half | 0, 0.0125 s | 0, 0.0125 s | The accepted maximum temperature was 301 K on both layouts |

The negative controls use x < 0.01 and y < 0.01 m, so a single corner of the 64-cell box carries the prescription. The two-rank logs recorded the exception on ranks 0 and 1 for both negatives. Each test checks the installed material's accepted label tables and statistics. The temperature control prescribes part of the domain so the ordinary temperature solve has free unknowns.

From the repository root, with separate fresh destinations and one numerical thread per rank:

```bash
I=$PWD/build-mature-transport/install
D=$PWD/build-mature-transport/admission
P=benchmarks/fixed_fault/check_stress_constraints.py
python3 -B "$P" "$I" "$D/guard-serial"
python3 -B "$P" "$I" "$D/guard-mpi" --ranks 2 --mpiexec /opt/openmpi/5.0.6/bin/mpiexec
```

The tool sets DEAL_II_NUM_THREADS, OMP_NUM_THREADS, OPENBLAS_NUM_THREADS and MKL_NUM_THREADS to one. The two-rank run used local MPI sockets.
