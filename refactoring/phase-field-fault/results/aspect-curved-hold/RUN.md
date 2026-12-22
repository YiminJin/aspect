# Reproduction and restarts

Use the isolated experiment checkout. The original ASPECT sources,
the other experiments and their data are inputs. Run commands below
from the repository root in Bash. Use one rank, one thread and at
most two simultaneous single-thread jobs including compiles and
analyses. The sequence below can run serially. Supply a new
absolute directory on disk for t. The recorded machine uses the
GCC, Open MPI and deal.II paths in the environment file, UMFPACK
and little-endian 16-byte NumPy long double with a 64-bit
significand. Some timed solves require local MPI sockets.

```bash
set -eu
d=refactoring/phase-field-fault
v=$d/results/aspect-curved-hold
export t="$PWD/build-hold-reproduction"
source "$v/env.sh"
python3 "$v/prepare.py"
sed 's@/tmp/aspect-spread-check@"$TMPDIR"/aspect-spread-check@' "$s/check.sh" >"$t/preflight.sh"
bash "$t/preflight.sh"
bash "$v/build.sh"
```

The last command uses the existing 20C.2 Release recipe with
one build worker, the unchanged 20C.8 and 20C.9 private patches,
then the interval-power overlay. Only the files in t are patched.
If a build stops, resume CMake from the same objects. A visit to
the Python preparation script needs a fresh lib directory.

## Ramp closure and first hold

```bash
python3 -u "$v/hold_fe.py" blocks \
  coarse/01:archive/coarse/45:8050:32:equal \
  fine/01:archive/fine/45:8050:32:nested
python3 -u "$v/hold_fe.py" ramp 34 45
python3 -u "$v/verify_ramp.py"
python3 -u "$v/pilot.py"
python3 -u "$v/clocks.py" coarse/01:fine/01
python3 -u "$v/check_front.py" "$s/data/states/"{coarse,fine}/45/end.npz \
  "$t/"{coarse,fine}/01/end.npz
```

The replay requires exact agreement of the regenerated clocks,
histories, activation masks, reaction signs, retained full pairs and
all the old stage columns. One additional level of the clock test
makes the nominal internal time a full step boundary. The last
number before `equal` or `nested` is the number of nominal pairs.
Target times in these arguments are in nanoseconds. Only a
committed pair can start a new block.

```bash
python3 -u "$v/hold_fe.py" blocks \
  coarse/02:coarse/01:8500:36:equal fine/02:fine/01:8500:36:nested \
  coarse/03:coarse/02:9000:20:equal fine/03:fine/02:9000:20:nested
python3 -u "$v/trajectory.py" coarse coarse/{01,02,03}
python3 -u "$v/trajectory.py" fine fine/{01,02,03}
python3 -u "$v/clocks.py" coarse/02:fine/02 coarse/03:fine/03
python3 -u "$v/contrast.py" 3
python3 -u "$v/check_front.py" "$t/"{coarse,fine}/{02,03}/end.npz
```

## Private ASPECT

```bash
python3 -u "$v/native_hold.py" ramp 34 45
python3 -u "$v/native_hold.py" coarse 1 1 --previous ramp45
python3 -u "$v/native_hold.py" corner
```

The simulator receives the native committed bytes and a list of
times. The independent FE states are used **after** each run for
comparison. At the two late formations a second ASPECT replay
receives the original unsplit targets instead. An independent
search can choose a clock different by a floating-point increment.
The exact comparison on the prescribed grid stays separate.
The native program archives each accepted state and never requires
the Python trajectory to resume its own mechanics. The Python
audit additionally needs the previous work ledger.

## Independent preparation and spatial checks

The two early rejected advances below are part of the evidence.
The assertion checks whether all possible permissions gained
positive capacity. Verify that specific diagnostic before running
the shorter trials, keeping both original attempts intact.
If another environment selects a different bracket or support
set, preserve the difference before trying to continue.

```bash
python3 -u "$v/spatial.py" mesh48 4 6 1 3
if python3 -u "$v/spatial.py" mesh48 4 6 4 12; then
  echo 'This run did not reproduce the first mesh48 failure' >&2
  exit 1
fi
grep 'Unconsumed permission' "$t/mesh48/07/failure.txt"
python3 -u "$v/formation.py" mesh48/07 4 6
python3 -u "$v/formation.py" mesh48/07 4 6 mesh48/07b 4
python3 -u "$v/spatial.py" mesh48 4 6 8 12 --previous mesh48/07b
python3 -u "$v/trajectory.py" mesh48 mesh48/{10,11,12}
python3 -u "$v/check_front.py" "$t/mesh48/"{09,10,11,12}/end.npz

if python3 -u "$v/spatial.py" mesh36 3 6 1 12; then
  echo 'This run did not reproduce the first mesh36 failure' >&2
  exit 1
fi
grep 'Unconsumed permission' "$t/mesh36/04/failure.txt"
mv "$t/mesh36/04" "$t/mesh36/04a"
python3 -u "$v/formation.py" mesh36/04a 3 6
python3 -u "$v/formation.py" mesh36/04a 3 6 mesh36/04 4
python3 -u "$v/spatial.py" mesh36 3 6 5 12
python3 -u "$v/trajectory.py" mesh36 mesh36/{10,11,12}
python3 -u "$v/refinement.py" coarse fine mesh36 mesh48
```

## Nested and displaced observations

```bash
python3 -u "$v/window.py" cornerWindow coarse/01 0 3 --depth 3
python3 -u "$v/window.py" switchWindow coarse/01 18 6 --depth 3
python3 -u "$v/window.py" longerWindow coarse/03 1 5 --depth 3
```

The two integers select the number of preceding accepted pairs
in the named block and the number to repeat. The first check is
an exact re-solve of the original history over that window. Each
level of subdivision replaces each pair with two pairs. The
shifted comparison uses a separate offset partition on the same
support, also with a nested child.
