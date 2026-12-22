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

### Higher quadrature order

```bash
if python3 -u "$v/spatial.py" quad48 4 8 1 12; then
  echo 'This run did not reproduce the first quad48 failure' >&2
  exit 1
fi
grep 'Unconsumed permission' "$t/quad48/07/failure.txt"
python3 -u "$v/formation.py" quad48/07 4 8
python3 -u "$v/formation.py" quad48/07 4 8 quad48/07b 4
python3 -u "$v/spatial.py" quad48 4 8 8 12 --previous quad48/07b
python3 -u "$v/trajectory.py" quad48 quad48/{10,11,12}
python3 -u "$v/refinement.py" coarse fine mesh36 mesh48 quad48
```

Use the same additional outgoing target, expressed as a fraction
of the remaining interval, for the six-point and eight-point
calculations. At this event their incoming FE clocks and the
time of the low are identical.

## First extension

Run the 9–13 µs blocks until the recorded failure. The failed
target is 11,300 ns. The stage at the limit is inside that pair.
Keep 06a to reproduce the diagnostic and compare every record
in the accepted prefix.

```bash
if python3 -u "$v/hold_fe.py" blocks \
    coarse/04:coarse/03:10000:20:equal fine/04:fine/03:10000:20:nested \
    coarse/05:coarse/04:11000:20:equal fine/05:fine/04:11000:20:nested \
    coarse/06:coarse/05:12000:20:equal fine/06:fine/05:12000:20:nested; then
  echo 'This run did not reproduce the first Newton failure' >&2
  exit 1
fi
grep "ArithmeticError: ('Newton'" "$t/fine/06/failure.txt"
mv "$t/fine/06" "$t/fine/06a"
python3 -u "$v/limit.py" fine/06a 3
python3 -u "$v/restep.py" fine/06a fine/05 fine/06
python3 -u "$v/hold_fe.py" blocks \
  coarse/07:coarse/06:13000:20:equal fine/07:fine/06:13000:20:nested
python3 -u "$v/trajectory.py" coarse coarse/{01..07}
python3 -u "$v/trajectory.py" fine fine/{01..07}
python3 -u "$v/clocks.py" coarse/04:fine/04 coarse/05:fine/05 coarse/06:fine/06 coarse/07:fine/07
```

### Nested preparation and independent short hold

```bash
if python3 -u "$v/spatial.py" time48 4 6 1 12 --nested; then
  echo 'This run did not reproduce the first time48 failure' >&2
  exit 1
fi
grep 'Unconsumed permission' "$t/time48/07/failure.txt"
python3 -u "$v/formation.py" time48/07 4 6
python3 -u "$v/formation.py" time48/07 4 6 time48/07b 4
python3 -u "$v/spatial.py" time48 4 6 8 12 --previous time48/07b --nested
python3 -u "$v/trajectory.py" time48 time48/{10,11,12}
python3 -u "$v/refinement.py" coarse fine mesh36 mesh48 quad48 time48
python3 -u "$v/clocks.py" --n 4 mesh48/10:time48/10 mesh48/11:time48/11 mesh48/12:time48/12
```

The repair is relative to the **next nested** target, which is
earlier than the next six-point nominal endpoint. In each schedule
the retained pair at the low still carries the original grant.

### Native through the first passage and nominal continuation

```bash
python3 -u "$v/native_hold.py" coarse 2 7
python3 -u "$v/trajectory.py" native native/coarse{01,02,03,04,05,06,07}
extend_hold () {
  local j a b stop n
  local -a requests=() comparisons=()
  for ((j=$1; j<=$2; ++j)); do
    printf -v a '%02d' "$j"
    printf -v b '%02d' "$((j-1))"
    stop=$((13000+2000*(j-7)))
    n=16
    if ((j<=9)); then n=20; fi
    requests+=("coarse/$a:coarse/$b:$stop:$n:equal" "fine/$a:fine/$b:$stop:$n:nested")
    comparisons+=("coarse/$a:fine/$a")
  done
  python3 -u "$v/hold_fe.py" blocks "${requests[@]}"
  python3 -u "$v/trajectory.py" coarse $(printf 'coarse/%02d ' $(seq 1 "$2"))
  python3 -u "$v/trajectory.py" fine $(printf 'fine/%02d ' $(seq 1 "$2"))
  python3 -u "$v/clocks.py" "${comparisons[@]}"
}
extend_hold 8 11
```

### Finer mesh beyond the short hold

Each probe below is a separate branch. The first calculation
preserves the first 14 accepted pairs of the 10–11 µs block.
The last probe fails before accepting any new pair. Use Bash
to check the expected failure on each branch.

```bash
expect_newton_limit () {
  local label=$1
  shift
  if "$@"; then echo "Unexpected success in $label" >&2; return 1; fi
  grep "ArithmeticError: ('Newton'" "$t/$label/failure.txt"
}
expect_newton_limit mesh48/14 python3 -u "$v/spatial.py" mesh48 4 6 13 16
mv "$t/mesh48/14" "$t/mesh48/14a"
python3 -u "$v/limit.py" mesh48/14a 4
python3 -u "$v/limit.py" mesh48/14a 4 .125 .03125
PYTHONPATH="$v" expect_newton_limit probes/step32 python3 -u -c 'from hold_fe import *;o=ActivationPlane(6,6,n=4);start=state(o,"mesh48/14a");a=start[0][1].time;b=10700/1.e9;solve(o,"probes/step32",start,[a+(b-a)/32,b])'
PYTHONPATH="$v" expect_newton_limit probes/incoming python3 -u -c 'from hold_fe import *;from window import parent_at;o=ActivationPlane(6,6,n=4);start=parent_at(o,root/"mesh48/14a",13);a=start[0][1].time;b=10650/1.e9;solve(o,"probes/incoming",start,[(a+b)/2,b,10700/1.e9])'
PYTHONPATH="$v" expect_newton_limit probes/graded python3 -u -c 'from hold_fe import *;o=ActivationPlane(6,6,n=4);start=state(o,"mesh48/14a");a=start[0][1].time;b=10700/1.e9;solve(o,"probes/graded",start,[a+k*(b-a)/32 for k in (1,2,3,4,5,6,7,8,10,12,16,24,32)])'
PYTHONPATH="$v" expect_newton_limit probes/wide python3 -u -c 'from hold_fe import *;from window import parent_at;o=ActivationPlane(6,6,n=4);start=parent_at(o,root/"mesh48/14a",13);a=start[0][1].time;b=10650/1.e9;solve(o,"probes/wide",start,[10700/1.e9])'
```
