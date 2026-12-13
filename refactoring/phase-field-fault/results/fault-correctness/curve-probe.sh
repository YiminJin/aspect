#!/bin/bash
# Observe the history clock and geometry immediately after acceptance (also step 0).
set -eu
export OMPI_CXX=/usr/bin/g++
src=$2/pilot-src
mkdir -p "$src"
cp benchmarks/growing_fault/nodal_friction/{CMakeLists.txt,*.cc} "$src/"
cp benchmarks/growing_fault/linear_resistance.cc "$2/"
cat > "$src/clock.inc" <<'CPP'
              if (Utilities::MPI::this_mpi_process(this->get_mpi_communicator())==0)
                {
                  const auto &state=material.history();
                  const auto trace=curve_at(state.time);
                  std::ofstream out(this->get_output_directory()+"clock-"+std::to_string(step));
                  out << std::setprecision(17) << state.time << ' ' << state.step << '\n';
                  for (unsigned int i=0; i<trace.labels().size(); ++i)
                    out << trace.labels()[i].position << ' ' << state.vertex_slip.at(i) << '\n';
                  for (const double age : law.ages_in_seconds())
                    out << age << '\n';
                }
CPP
sed -i -e '/^              const auto \&law = material.friction();/r '"$src/clock.inc" \
       -e '/const double c=std::sqrt(.5);/i\        if (const auto *earliest=std::getenv("EARLIEST_CURVE"))\n          AssertThrow(time>=std::stod(earliest)-1.e-14,ExcMessage("Provider queried before accepted time."));' "$src/loaded.cc"
cmake -S "$src" -B "$2/pilot" -DAspect_DIR="$1"
cmake --build "$2/pilot" -j"${3:-1}"
