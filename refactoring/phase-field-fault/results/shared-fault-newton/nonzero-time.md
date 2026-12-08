# Stage prescriptions with a nonzero start

The growing stage-constraint fixture starts at 0.001 s and attempts two 0.005 s steps on one MPI rank with one thread, using the direct bordered solve. The pressure datum is $100+1000t$ Pa. The interior Q2 x-velocity prescription is $t/(0.005 × 4096)$ m/s. It acts on the node at $x=0.75$ m before 0.00375 s and on the node at $x=1.25$ m afterward. Both nodes lie at $y=0.5$ m. During the first attempt a query at the endpoint gives both a different node and a different value.

| Physical parent (s) | Midpoint (s) | Endpoint (s) | Interior x, stage / endpoint (m) | Stage / endpoint datum (Pa) | Stage / endpoint prescribed velocity (m/s) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.001 | 0.0035 | 0.006 | 0.75 / 1.25 | 103.5 / 106 | 0.0001708984375 / 0.00029296875 |
| 0.006 | 0.0085 | 0.011 | 1.25 / 1.25 | 108.5 / 111 | 0.0004150390625 / 0.000537109375 |

The benchmark checks the scaled midpoint rows in the growing operator, the ordinary ASPECT endpoint rows, and the published stage values. The absolute tolerances are 10⁻¹¹ Pa for the constrained datum, 2 × 10⁻¹⁷ m for its companion stage displacement row, 2 × 10⁻¹⁴ m/s for the corresponding endpoint velocity, 10⁻¹⁰ Pa and 10⁻¹³ m/s for the published datum and velocity. The initial strip history's default clock is zero. On the second attempt its accepted clock is 0.006 s.

Both binaries passed every prescribed row. Both took four accepted corrections in step 1, with five prescribed-row solves, six backtracks and two plane changes. In step 2 both took three corrections, four solves, five backtracks and zero plane changes. The baseline/candidate final mechanical and projected phase residuals were identical in step 1 at 9.75871 × 10⁻¹¹ and 1.84744 × 10⁻⁹. In step 2 the two mechanical residuals were 1.28224 × 10⁻¹⁸ and 1.28269 × 10⁻¹⁸, and the projected phase residuals were 6.55552 × 10⁻¹⁴ and 6.95520 × 10⁻¹⁴. The targets were 10⁻⁹ and 10⁻⁷, respectively.

The initialization and first accepted CSV records were byte-identical. The first numerical difference is the second boundary clock. In binary64, parent plus half a step gives 0.0085000000000000006 s and endpoint minus half a step gives 0.0084999999999999989 s. Both give exactly 108.5 Pa at the datum. The x-velocity in the first published FE row (cell `0_0:`, component 0, local 0) changes from 0.0035903125000000006 to 0.0035903124999999993 m/s, as predicted by the prescribed wall law. Over all native points the largest stress difference was 3.34 × 10⁻¹³ Pa. The largest FE phase difference was 5.55 × 10⁻¹⁷, the largest section rate difference was 3.47 × 10⁻¹⁸ m/s and the largest frictional work difference was 5.51 × 10⁻²¹ J/m. The existing comparison passed every field and accepted balance.

Run from the checkout root with fresh destinations. The benchmark applies one thread per rank. This replay pins successive runs to the same CPU.

```sh
export ASPECT_SOURCE_DIR="$PWD" OMPI_MCA_accelerator=null OPENBLAS_NUM_THREADS=1
bench=benchmarks/growing_fault
base=build-shared-fault-newton/baseline/aspect-release
candidate=build-maxwell-curve/release/aspect-release
plugin=build-maxwell-curve/growing/libgrowing_fault_checks.release.so
w=build-shared-fault-newton/nonzero-replay
taskset -c 12 python3 -B "$bench/check_stage_constraints.py" "$base" "$plugin" "$w/before" --group stage
taskset -c 12 python3 -B "$bench/check_stage_constraints.py" "$candidate" "$plugin" "$w/after" --group stage
python3 -B "$bench/check_linear_backends.py" compare "$w/before/nonzero-start/output" "$w/after/nonzero-start/output"
```
