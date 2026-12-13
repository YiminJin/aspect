#!/usr/bin/env bash
# Throw only in a private copy of the accelerating patch observer. Compare
# accepted DG stress, phase, label rates, ages and slip at 0,5,7.5,10 seconds.
set -eu
sdk=$(realpath "$1")
b=$(realpath "$2")
out=$(realpath -m "$3")
mkdir -p "$out/src"
export ASPECT_SOURCE_DIR=$PWD OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 DEAL_II_NUM_THREADS=1 MKL_NUM_THREADS=1
patch=benchmarks/fixed_fault/midpoint_age
cp "$patch/CMakeLists.txt" "$out/src/"
cat > "$out/observer.inc" <<'CPP'
        this->coupling->post_stress_recovery.connect([this](const Transport::CellStress &)
        {
          this->get_pcout() << "Recovery at " << this->get_time() << " dt " << this->get_timestep() << std::endl;
          if (this->get_time()>5. && this->get_timestep()>3.75)
            throw ExcNonlinearSolverNoConvergence();
        });
        this->get_signals().post_accept_timestep.connect([this](const LinearAlgebra::BlockVector &fields)
        {
          std::ofstream out(this->get_output_directory()+"accepted.csv",std::ios::app);
          out << std::setprecision(17);
          for (const auto block : this->introspection().block_indices.compositional_fields)
            for (const auto i : fields.block(block).locally_owned_elements())
              out << this->get_time() << ',' << block << ',' << i << ',' << fields.block(block)[i] << '\n';
        });
CPP
sed -e '2i#include <aspect/simulator.h>' \
    -e "/PhaseFieldFault<dim>::initialize();/r $out/observer.inc" "$patch/patch.cc" > "$out/src/patch.cc"
cmake -S "$out/src" -B "$out/build" -DAspect_DIR="$b"
cmake --build "$out/build" -j1
for method in Newton Picard; do
  stokes="iterated Newton Stokes"
  if [[ $method == Picard ]]; then stokes="iterated Stokes"; fi
  for mode in clean retry; do
    d=$out/$method-$mode
    mkdir "$d"
    dt=5
    if [[ $mode == clean ]]; then dt='if(time<5,5,2.5)'; fi
    cat > "$d/case.prm" <<EOF
include $PWD/$patch/accelerating.prm
set Output directory = $d/output
set End time = 10
set Nonlinear solver scheme = single Advection, $stokes
set Additional shared libraries = $out/build/libmature_age_patch.release.so
set Nonlinear solver failure strategy = cut timestep size
subsection Time stepping
  subsection Function
    set Function expression = $dt
  end
end
EOF
    "$sdk/aspect-release" "$d/case.prm" > "$d/log" 2>&1
  done
  test "$(grep -c 'Recovery at 10 dt 5' "$out/$method-retry/log")" = 1
  test "$(grep -c 'Repeating the current time step' "$out/$method-retry/log")" = 1
  for file in accepted.csv age-patch.csv; do
    cmp "$out/$method-clean/output/$file" "$out/$method-retry/output/$file"
  done
  test "$(cut -d, -f1 "$out/$method-retry/output/accepted.csv" | uniq | xargs)" = '0 5 7.5 10'
done
