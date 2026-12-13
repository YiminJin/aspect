#!/bin/bash
# Compile private copies with the BP3 report restricted to the small patch.
set -eu
export OMPI_CXX=/usr/bin/g++
src=$2/compression-src
mkdir -p "$src"
cp benchmarks/bp3_qd_thrust/{CMakeLists.txt,*.cc,*.h} "$src/"
sed -i 's/junction\[0\]=20000\.;/junction[0]=20.207259421636902;/;s/surface_height-40000\.\*sine/surface_height-35./' "$src/historical_profile.cc"
sed -i 's/clock>=2997972000\./clock>0./;s/==5776/==3/;s/4000/0/g;s/4001/1/g;s/5775/2/g' "$src/event_profiles.cc"
sed -i 's/startup_cuts.cc/patch.cc/' "$src/CMakeLists.txt"
cat > "$src/check.inc" <<'CPP'
        this->coupling->post_stress_recovery.connect([this](const Transport::CellStress &)
        {
          const auto &observer = dynamic_cast<const FaultCompressionObserver<dim> &>(
                                   *FaultLoadingReference<dim>::get(this->get_boundary_velocity_manager()));
          if (Utilities::MPI::this_mpi_process(this->get_mpi_communicator())==0)
            {
              std::ofstream out(this->get_output_directory()+"recoveries",std::ios::app);
              out << std::setprecision(17) << "attempt " << this->get_time() << ' ' << this->get_timestep() << '\n'
                  << observer.accepted_compression();
            }
          if (std::getenv("VETO_RECOVERY") && this->get_timestep()>.75)
            {
              this->get_pcout() << "Test veto after traction measurement" << std::endl;
              throw ExcNonlinearSolverNoConvergence();
            }
        });
        this->get_signals().post_accept_timestep.connect([this](const LinearAlgebra::BlockVector &fields)
        {
          const auto rank = Utilities::MPI::this_mpi_process(this->get_mpi_communicator());
          std::ofstream out(this->get_output_directory()+"fields"+std::to_string(rank),std::ios::app);
          out << std::setprecision(17);
          for (const auto block : this->introspection().block_indices.compositional_fields)
            for (const auto i : fields.block(block).locally_owned_elements())
              out << this->get_time() << ' ' << block << ' ' << i << ' ' << fields.block(block)[i] << '\n';
        });
CPP
sed -e '2i#include <aspect/simulator.h>\n#include <aspect/simulator/solver/fault_compression_observer.h>\n#include <aspect/reconstructed_fault/loading_reference.h>' \
    -e "/PhaseFieldFault<dim>::initialize();/r $src/check.inc" \
    -e 's/this->section_tractions()\[2\].at(i)/(this->section_tractions()[2].empty() ? 0. : this->section_tractions()[2].at(i))/' \
    benchmarks/fixed_fault/midpoint_age/patch.cc > "$src/patch.cc"
cmake -S "$src" -B "$2/compression" -DAspect_DIR="$1"
cmake --build "$2/compression" -j"${3:-2}"
