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
    if ((j==23)); then stop=44000; n=8; fi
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

The nested-from-rest schedule reaches the same last accepted
time before a failure at a different internal stage. The extra
initial guesses below are isolated tests with the original
physical acceptance conditions.

```bash
expect_newton_limit time48/14 python3 -u "$v/spatial.py" time48 4 6 13 16 --nested
mv "$t/time48/14" "$t/time48/14a"
expect_newton_limit probes/midpoint python3 -u "$v/initial_guess.py" mesh48/14a probes/midpoint
expect_newton_limit probes/secant python3 -u "$v/initial_guess.py" mesh48/14a probes/secant --fraction 0
python3 -u "$v/initial_guess.py" mesh48/14a probes/root --fraction -1
python3 -u "$v/initial_guess.py" mesh48/14a mesh48/14 --previous mesh48/13 --fraction -1
```

### Continuation on the two 48 × 32 schedules

The first nested retry recovers g and fails at e. Request a new
starting guess once per distinct stage only in the final test.
Keep the 27 accepted pairs of both failed runs. Compare both
stages of the continued histories at common physical times.

```bash
python3 -u "$v/spatial.py" mesh48 4 6 15 16
python3 -u "$v/trajectory.py" mesh48 mesh48/{10..16}
python3 -u "$v/check_front.py" "$t"/mesh48/{13..16}/end.npz
python3 -u "$v/trajectory.py" time48 time48/{10..13}
python3 -u "$v/clocks.py" --n 4 mesh48/13:time48/13
expect_newton_limit time48/14 python3 -u "$v/initial_guess.py" time48/14a time48/14 --previous time48/13 --fraction -1
mv "$t/time48/14" "$t/time48/14b"
python3 -u "$v/initial_guess.py" time48/14a time48/14 --previous time48/13 --fraction -1 --per-stage
python3 -u "$v/spatial.py" time48 4 6 15 16 --nested
python3 -u "$v/trajectory.py" time48 time48/{10..16}
python3 -u "$v/check_front.py" "$t"/time48/{13..16}/end.npz
python3 -u "$v/clocks.py" --n 4 mesh48/14:time48/14 mesh48/15:time48/15 mesh48/16:time48/16
```

### Testing the second marker

```bash
extend_hold 12 16
```

The 31 µs observation includes the first joint passage on
sections born after the stop. The independent review used the
data through here on the nominal histories and through 13 µs
on the native and mesh48 histories.

### End of the nominal hold and local timing tests

```bash
extend_hold 17 23
python3 -u "$v/window.py" entryWindow coarse/07 12 5 --depth 2
python3 -u "$v/window.py" lateWindow coarse/16 1 5 --depth 2
python3 -u "$v/window.py" outerWindow coarse/22 0 3 --initial coarse/21 --depth 2
```

All nominal times are at most 44 µs. The last window starts
from the committed pair at 41.00. Its last endpoint is before
the next formation. The other two windows start at 12.60 and
29.125, with the original accepted state at the specified step.

To investigate the largest time-grid traction discrepancy
use the separate replay starting at the ninth committed step
of block 21. That block includes a formation before the start
of the test, which adds an endpoint to the original target list.

```bash
expect_newton_limit peakWindow/even2 python3 -u "$v/window.py" peakWindow coarse/21 9 5 --depth 2
expect_newton_limit peakWindow/shift1 python3 -u "$v/window.py" peakWindow coarse/21 9 5 --depth 1
python3 -u "$v/limit.py" peakWindow/even2 3
python3 -u "$v/limit.py" peakWindow/shift1 3
python3 -u "$v/clocks.py" peakWindow/even0:peakWindow/shift0
python3 -u "$v/traction.py"
```

### Native comparison failure and independent formation

The prescribed native continuation includes every inserted low.
Block 15 reaches the native endpoint, then fails comparison on
the smaller positive reaction margin. Keep the output of this
calculation intact. It must **not** acquire a complete flag.
The diagnostic replays the grant, then starts again from the
same native state at 27 µs with the original targets alone.
Only the resulting independent native trajectory supplies the
29 µs restart in the following test. Its endpoint observations
are conditional on this search. There is no claim of passing
the prescribed-clock comparison over the entire interval.

```bash
if python3 -u "$v/native_hold.py" coarse 8 16; then
  echo 'The expected native half-margin failure was absent' >&2
  exit 1
fi
test ! -e "$t/native/coarse15/complete"
python3 -u "$v/hold_search.py"
python3 -u "$v/native_suffix.py"
python3 -u "$v/trajectory.py" native native/coarse{01..14} native/free-coarse15 native/coarse16
```

## Restart from retained evidence

The retained data tree has the same history and checkpoint
layout as the disk scratch tree. Use at most one copy of a
named run in one scratch tree. The archive contains every
complete block endpoint and its work ledger, plus selected
predecessors and formation witnesses. The compact start file
retains fields for cross-checks. Resume FE from the full
previous endpoint **and** ledger. For the native route supply
the compressed committed checkpoint after decompression.
Neither an observation table nor a partial trial suffices.

With an empty disk tree, source the environment, prepare the
independent codes and build the private executable as above.
A short combined restart check runs with

```bash
python3 -u "$v/cold_check.py" "$v/data" cold1
```

It compares two native steps from the serialized stop state and
re-locates the first post-stop formation from the FE checkpoint
at 8.05 µs. To continue the nominal FE observations independently
without ASPECT, copy a closed block's endpoint and ledger into a
new scratch subdirectory and provide that subdirectory as the
parent. For example, to observe another 50 ns starting at 13 µs
on the nested schedule use

```bash
mkdir -p "$t/restart"
cp "$v/data/fine/07/"{end,ledger}.npz "$t/restart/"
python3 -u "$v/hold_fe.py" blocks sample:restart:13050:1:nested
```

## Reduction and verification

In the original generation tree, close every named case before
reducing it. The following commands use the local primary outputs.
The first line fingerprints the actual compiled implementation
and independent copies. The preflight logs are read from the
disk temporary directory under the same t. The local timing
records and generated ZIP padding may vary between machines.

```bash
(cd "$t" && sha256sum fixed/replay/aspect seed/libfinite_seed.release.so seed/seed.prm fixed/replay/source/simulator/solver/{stationary_growth.cc,replay.h,trbdf2.h} lib/aspect-curved-replay/matched_stages.py lib/aspect-curved-spread/{advance,free_entry}.py lib/aspect-curved-trbdf2/{stages,audit_tr}.py lib/aspect-curved-activation/{activation_plane,precise_rays}.py) > "$t/private.sha256"
python3 -u "$v/retain.py"
python3 -u "$v/report.py" --input "$t/reduced" --output "$t/final/summary" --review
python3 -u "$v/search.py" "$t/reduced" "$t/search"
```

The complete retained archive in this checkout can also be
verified without a native build. Supply a **new** directory on
disk for the copied independent codes, comparison tables and
image. From the isolated repository root run

```bash
t="$PWD/build-hold-check" bash refactoring/phase-field-fault/results/aspect-curved-hold/check.sh
```

This checks the experiment and 20C.9 hashes, compares the
baseline logs, challenges connected fronts from the retained
stage fields, restores the packed histories, reassembles the
selected equation witnesses and reconstructs the time and
energy tables. It compares all CSV content after decompression,
the figure byte for byte and the late proposal and replay
observations. Use the full preflight above to regenerate the
other archived failures too. The review command runs the
independent table generator with the `--review` flag, which
also draws the annotated figure.

The generation tree uses a complete physical pair for each
intermediate endpoint. The retained package includes the end
of each block, formation witnesses and selected predecessors.
It keeps the live station arrays and both phase motion and
reaction signs at all recorded stages. For observation paths
the complete active DG coefficients at g and e permit new
phase thresholds to be tested. The station format stores the
ten value bytes of each extended number. The inherited archive
reader reverses the byte-plane and symmetry transforms exactly.
The reduction checks the values and sign bits after packing.
Never reset the integrated work when issuing a new block.

### Published restart locations

Paths below are relative to the experiment directory. The
earliest native stop checkpoint for the hold is
`data/native/ramp45/committed.bin.gz`. The latest continuous
native history ends at 31 µs in `data/native/coarse16`. Keep
`committed.bin.gz` with `accepted.txt.gz` and `ledger.npz`.
Its parent comes from `data/native/free-coarse15`, which
performed its own search. The prefix under `data/native/coarse15`
is evidence of the failed match. It is excluded from this path.
The last nested 36 × 24 FE checkpoint at 44 µs is the pair
`data/fine/23/end.npz` and `data/fine/23/ledger.npz`.
The current observation stops there.

After preparing a fresh tree, the two additional checks run
without a private ASPECT executable. Both are in the verification
command above.

```bash
python3 "$v/late_audit.py" > "$t/terminal.csv"
cmp "$v/verification/terminal.csv" "$t/terminal.csv"
python3 "$v/compliance.py" > "$t/compliance"
cmp "$v/verification/compliance" "$t/compliance"
```

The first uses no benchmark imports. It reintegrates the 330
native pairs in decimal arithmetic and checks 16 combinations
of endpoint and side. The second
reconstructs section 726 and separates coordinate rounding
from normal quadrature. The command for the complete archive
must also recover the failing reaction ratio at 28.594595 µs.
Absence of that failure is itself a verification error.

## Local disk use

The retained experiment occupies about 1.2 GiB. The separate
generation tree with the private build, compressed intermediates
and local checks occupies about 9 GiB at handoff. A fresh
archive verification used about 16 MiB of additional disk.
A full new generation needs substantially more room.

After closing blocks in the generation tree and completing
the dependent tests, these optional lossless reductions saved
1,376,429,324 bytes on 106 FE blocks and another 570,509,722
bytes on 30 native blocks. The scripts verify reconstruction
before removing the redundant pair files. The published archive
does not depend on those intermediate archives.

```bash
python3 -u "$s/pack_pairs.py" compact ramp/{34..45} coarse/{01..14} coarse/{16..23} fine/{01..20} fine/{22..23}
python3 -u "$s/pack_pairs.py" compact mesh36/{01..03} mesh36/{05..12} {mesh48,time48,quad48}/{01..06} {mesh48,time48,quad48}/{08..12} {mesh48,time48}/{13,15,16}
python3 "$s/compact.py" --pack-closed ramp{34..45} coarse{01..14} coarse16 free-coarse15 free-ramp41 free-ramp43
```

Only for rereading an intermediate pair in the original
generation tree, expand the desired block there. For example

```bash
python3 "$s/pack_pairs.py" expand fine/23
python3 "$s/compact.py" --expand coarse16
```

Use the published restart instructions above when starting
from the retained package.
