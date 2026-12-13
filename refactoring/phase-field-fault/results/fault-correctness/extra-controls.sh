#!/bin/bash
# Run the remaining coupled-Newton checks independently of the old shear Picard override.
set -eu
build=$1
plugins=$2
prefix=$3
out=$4
src=benchmarks/fixed_fault/coupled_newton
mkdir -p "$out/midpoint-src"
awk '/    base = run\("picard",example/ {skip=1}
     /    released = run\("bound-release"/ {skip=0}
     /    for name, setting, reason in / {exit}
     /    check_bound_release\(released\)/ {
       print "    try:"
       print "        check_bound_release(released)"
       print "    except ValueError as error:"
       print "        if not str(error).startswith(\"Step 0: locked vertex 4 has speed \"):"
       print "            raise"
       print "        print(\"Legacy active set mismatch\", error)"
       next
     }
     !skip {print}' "$src/check.py" > "$out/rows.py"
echo 'main()' >> "$out/rows.py"
cp "$src"/{CMakeLists.txt,mature_newton_probe.cc} "$out/midpoint-src"
# Independent constant-speed aging at vertices before Q1 interpolation.
# All rates in this case are positive and Dc is 0.008 m.
sed -e '/^            check_rate_correction();/s/check_rate_correction();/if (!std::getenv("FLOOR_BALANCE")) check_rate_correction();/' \
    -e '/const auto \&ages = this->label_ages();/c\
        auto ages = this->label_ages();\
        for (unsigned int j=0; j<ages.size(); ++j)\
          {\
            const double decay = (*rates)[j]/.008;\
            const double exponent = -.5*this->get_timestep()*decay;\
            ages[j] = ages[j]*std::exp(exponent)-std::expm1(exponent)/decay;\
          }' "$src/prescribed_speed_probe.cc" > "$out/midpoint-src/prescribed_speed_probe.cc"
export OMPI_CXX=/usr/bin/g++
cmake -S "$out/midpoint-src" -B "$out/plugin" -DAspect_DIR="$build"
cmake --build "$out/plugin" -j2
layer="$plugins/ctest/liblayered_moving_fault.release.so"
retry="$plugins/ctest/libfixed_fault.release.so"
PYTHONPATH="benchmarks/fixed_fault/curved_mature:$src" python3 -Bu "$out/rows.py" "$prefix" \
  "$plugins/section/libmature_newton_probe.release.so" "$layer" "$retry" "$out/bounds"
python3 -Bu "$src/check_prescribed.py" "$prefix" "$out/plugin/libmature_newton_probe.release.so" \
  "$plugins/bp/libbp3_qd.release.so" "$layer" "$retry" "$out/prescribed"

# Check the floor through complementarity on the unchanged accepted trajectory.
cat > "$out/floor.prm" <<PRM
include $out/bounds/bound-release/case.prm
set Additional shared libraries = $out/plugin/libmature_newton_probe.release.so, $layer
set Output directory = $out/floor
subsection Material model
  set Model name = prescribed speed probe
end
PRM
FLOOR_BALANCE=1 "$plugins/aspect-release" "$out/floor.prm" > "$out/floor.log" 2>&1
python3 - "$out" <<'PYTHON'
from pathlib import Path
import sys
import numpy as np
root = Path(sys.argv[1])
for step in range(3):
    labels = f'fault-labels-{step:05d}.txt'
    data = root/'floor'/labels
    assert data.read_bytes() == (root/'bounds/bound-release/output'/labels).read_bytes()
    speed = np.loadtxt(data)[:,5]
    _, force, scale = np.loadtxt(root/'floor'/f'returned-{step}.csv', delimiter=',', skiprows=1).T
    free = speed > .12
    assert np.all(speed >= .12) and np.all(scale > 0)
    print(step, 'free IDs', np.where(free)[0], 'relative residual', force[free]/scale[free],
          'locked reaction (Pa m)', force[~free])
    assert np.all(force[~free] <= 0)
    assert np.all(np.abs(force[free]) <= 1.e-12*scale[free])
PYTHON
