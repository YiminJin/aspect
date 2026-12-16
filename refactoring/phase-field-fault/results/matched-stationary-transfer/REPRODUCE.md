# Stage 15E verification record

The reviewed and actual starting commit was `5cd784c072d26ff48333c075b2e5e03ad8f18a01` on `experiment/nodal-cohesive-friction`, YiminJin/aspect. There were no tracked edits and 153 existing untracked entries. The initial `git status --short -uall` had SHA-256 `999ff634cc66d4d418d6e6477d59130d81a4cebeebf49597373ee97d5c13ed44`. The assignment and optional companion had hashes `093593bfdb99fef9b79a6a7a05979b5fcee8a55eddb2ce601522ca12abdcdac4` and `04d6a8c83cbadd6b83f0d1ff1551e28b14726291d95b24365b77091fffb68b98`. Existing work was left in place.

## Commands

Run Bash from the worktree root. The complete script creates a fresh build root and prints its location. It contains both CMake recipes, process layout, precise inputs, validation, independent control, fresh and resumed runs and comparison commands. The optional companion is read only when present. The calculations use the committed 15D sources and archives independently of that script. Do not disable Python assertions.

~~~sh
bash refactoring/phase-field-fault/results/matched-stationary-transfer/verify.sh
~~~

For the measured run the fresh build root was the following ignored directory.

~~~text
build-15e-5cd784c07
~~~

These smaller commands rerun the linked and independent checks into fresh destinations with those binaries. The input directory and ASPECT plugin were created by the same recipes used in the complete script. The final invocation regenerates the figure directly from the committed data.

~~~sh
set -eu
export PATH=/opt/openmpi/5.0.6/bin:/opt/gcc/12.4.0/bin:$PATH
export LD_LIBRARY_PATH=/opt/openmpi/5.0.6/lib
export OMPI_MCA_accelerator=null OMPI_MCA_btl=self,tcp OMPI_MCA_mpi_yield_when_idle=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 DEAL_II_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export ASPECT_SOURCE_DIR=$PWD PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
unset PYTHONPATH ASPECT_GENERATE_REFERENCE_OUTPUT
t=$PWD/refactoring/phase-field-fault/results/matched-stationary-transfer
r=$PWD/build-15e-5cd784c07
w=$(mktemp -d /tmp/rf15e-XXXXXXXX)
export MPLCONFIGDIR=$w/mpl
python3 "$t/fixtures.py" "$w/input"
python3 "$t/wall_solution.py" "$w/input"
bash "$t/linked.sh" "$r" "$w/linked"
python3 "$t/check.py" "$w/input" "$w/linked" "$w/data"
python3 "$t/compare_sharp.py" "$r" "$w/data"
python3 "$t/figure.py" "$w"
diff -r "$t/data" "$w/data"
cmp "$t/transfer.png" "$w/transfer.png"
~~~

Use GCC 12.4, libquadmath, deal.II 9.6.2 and Open MPI 5.0.6. The measured Linux system had Python 3.14.7, NumPy 2.5.3, SciPy 1.18.1, gmpy2 2.3.2 and Matplotlib 3.11.2. NumPy long double must have more precision than double. All numerical threads were limited to one per process. MPI used one and two local ranks. Builds used two or three jobs, with at most four workers across concurrent tasks. There were no cluster jobs.

The complete recipe serializes the same checks for convenience. The measured runs used an incremental candidate build and a separate clean archive of the reviewed commit. The archive build stopped once at 44% with status 143 and resumed with `cmake --build "$r/review" --target aspect -j3`. No compiler error occurred. The first smoke comparison used the available 15B executable. Its embedded older revision led to rebuilding the exact baseline and repeating the comparison with two fresh plugins. The measured clean baseline and candidate executable hashes were `621c6ada23f780f123b56f0ab22bc3361c9f1ca1b782df6243491b68a38db380` and `9f839088ec0083cabad6eb6f128269b36e242f68f1bbfdb20c3736917d6b275b`. Build paths and revision labels can affect binary hashes.

## Reading the results

The fixture text format exists only in the test. It identifies the cell count, quadrature order, origin, cell width, G, m, ℓ, Kf, full penalty, U, T, travel and assigned age. The next records contain ξ and physical dr. For each cell the previous triple precedes the accepted triple, then t, A and cumulative absolute shear at each point. The signed shear equals A on the virgin loading history. The generator prints enough digits to round-trip the original binary values. Reflection generates both independently assembled traces at every face. Production receives typed, in-memory data only.

Each linked run uses the ordinary postprocessor registration to load the driver in ASPECT at time zero. The host mesh provides a communicator. It does not approximate the invariant mechanical problem. The local section derivative is obtained by solving two stress moments in each cell. For signed increments Newton solves a single wall-feedback equation in force. Each residual uses the production local compliance and signed return. For prescribed elastic U the wall reaction follows from the section moments. The independent sparse solver instead eliminates all shared displacement unknowns, then uses MPFR bisection on signed velocity with the fixed-wall compliance. A factor-of-two error in the half duration changes age, slip, rate and the work comparison.

The small verification driver gathers the physical parent for one-dimensional integration and inspection. Only owned cells supply normal moments and checkpoint records. On two ranks owner i mod 2 supplies cell i. Both ranks must contribute positive compliance. The signed solve is repeated identically on the two test ranks. Ordinary ASPECT distributes station solves separately. The test checks reserialization before every continuation. A changed ownership sum can differ in its last binary128 digits. The comparison parses all differing numbers with 113-bit significands before computing maxima.

The following tables are regenerated by the scripts, in order of use.

~~~text
refactoring/phase-field-fault/results/matched-stationary-transfer/data/initial.csv
refactoring/phase-field-fault/results/matched-stationary-transfer/data/equilibrium.csv
refactoring/phase-field-fault/results/matched-stationary-transfer/data/free_rows.csv
refactoring/phase-field-fault/results/matched-stationary-transfer/data/precision.csv
refactoring/phase-field-fault/results/matched-stationary-transfer/data/threshold.csv
refactoring/phase-field-fault/results/matched-stationary-transfer/data/reload.csv
refactoring/phase-field-fault/results/matched-stationary-transfer/data/history.csv
refactoring/phase-field-fault/results/matched-stationary-transfer/data/tangent.csv
refactoring/phase-field-fault/results/matched-stationary-transfer/data/restart.csv
refactoring/phase-field-fault/results/matched-stationary-transfer/data/sharp.csv
~~~

Names ending in 8 or 64 count cells per ℓ. The prefix `matched4_` specifies Q4. Other matched cases use Q8. `rule` denotes a change to Q4 at fixed Q8 coefficients. `converted` starts at the uniform solution with its original previous obstacle. `rounded` changes only the accepted coefficients. `uniform` retains the unconverted stress and shows the failed affine condition. In the initial table the uniform row supplies the input instead of a Q2 reconstruction for the last two difference columns.

Row numbers start at zero. An absent violation has index −1. The complete raw rows remain in each scratch output. Tags 100 and 101 mean unloaded and loaded before freezing. Step 0 follows serialization, 1–4 are the hold, 5–6 the signed reversal, and 7–9 a separate elastic path from step 0 without a physical clock. Signed station values in SI refer to the last midpoint except for endpoint age, slip, travel and cumulative work. All section energies are J/m². In the ASPECT square they are J/m.

For the style check, extract only the checkout's `indent_file` function and run it on copies of the changed C++ sources. This avoids touching unrelated files. All copies matched with Artistic Style 2.04.

~~~sh
export TMPDIR=$(mktemp -d)
astyle=$(command -v astyle)
eval "$(sed -n '/^indent_file() {/,/^}/p' contrib/utilities/indent)"
for file in $(git diff --name-only 5cd784c07 -- '*.cc' '*.h'); do
  copy=$TMPDIR/$(basename "$file")
  cp "$file" "$copy"
  indent_file "$copy"
  cmp "$file" "$copy"
done
git diff --check 5cd784c07
~~~
