/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#include <aspect/material_model/phase_field_fault.h>
#include <aspect/postprocess/interface.h>
#include <aspect/simulator.h>
#include <aspect/simulator/solver/phase_field_fault_assembly.h>

namespace aspect::Postprocess
{
  namespace
  {
    using System = GrowingFault::FaultStageSystem;

    // A nonsingular free 2x2 block whose exact correction is about 4.5e8.
    // Its double-precision components live on a lattice too coarse to satisfy
    // d_i + d_j = -0.13 to the free-load tolerance. A separate, exactly
    // prescribed large value makes the augmented relative residual tiny.
    void underresolved_direct_correction(const System &system)
    {
      AssertThrow(!system.distributed, ExcMessage("The free-row test needs the direct solver."));
      const auto i = system.phase_begin, j = i+1, k = i+2;
      System::Evaluation evaluation;
      evaluation.residual = system.stage_vector();
      std::map<System::Index,double> fixed;
      for (const auto row : system.owned)
        {
          evaluation.jacobian[ {row,row}] = 1.;
          if (system.fixed.count(row))
            fixed[row] = 0.;
          if (row == k)
            fixed[row] = 1.e6;
          if (row == i || row == j)
            {
              evaluation.residual[row] = row == i ? .13 : -.29;
              evaluation.jacobian[ {row,row == i ? j : i}] = 1.;
              if (row == j)
                evaluation.jacobian[ {j,j}] += std::ldexp(1.,-30);
            }
        }
      evaluation.residual.update_ghost_values();
      system.solve_prescribed_rows(evaluation, fixed);
    }
  }

  template <int dim>
  class MidpointFailureCheck : public Interface<dim>, public SimulatorAccess<dim>
  {
    public:
      static void declare_parameters(ParameterHandler &prm)
      {
        prm.enter_subsection("Postprocess");
        prm.enter_subsection("Midpoint failure check");
        prm.declare_entry("Failure", "point trial", Patterns::Selection("point trial|point parent|direct residual"),
                          "The first attempted step exercises a rejected trial, invalid parent, or unresolved direct free row.");
        prm.leave_subsection();
        prm.leave_subsection();
      }

      void parse_parameters(ParameterHandler &prm) override
      {
        failure = prm.get({"Postprocess", "Midpoint failure check"}, "Failure");
      }

      void initialize() override
      {
        if constexpr (dim == 2)
          this->get_signals().post_advection_solver.connect([this](const SimulatorAccess<2> &sim,
                                                                   const bool temperature,
                                                                   const unsigned int field,
                                                                   const SolverControl &)
          {
            if (exercised || temperature || field != sim.introspection().compositional_index_for_name("stress_xx")
                || sim.get_timestep_number() != 1)
              return;
            exercised = true;
            const auto &material = dynamic_cast<const MaterialModel::PhaseFieldFault<2> &>(sim.get_material_model()).strip_history();
            System system(sim, material, sim.get_solution());
            system.freeze_direction_neighborhood();
            const unsigned int rank = Utilities::MPI::this_mpi_process(system.comm);
            const unsigned int ranks = Utilities::MPI::n_mpi_processes(system.comm);
            const unsigned int source = ranks - 1;
            const bool invalid_parent = failure == "point parent";
            std::exception_ptr exception;
            unsigned int rejected = 0;
            try
              {
                if (failure == "direct residual")
                  underresolved_direct_correction(system);
                else
                  {
                    auto trial = system.initial;
                    if (rank == source)
                      {
                        auto &cell = system.cells.begin()->second;
                        if (invalid_parent)
                          cell.points.front().incoming_phase = -1.;
                        else
                          for (const auto row : cell.indices)
                            if (row >= system.phase_begin)
                              trial[row] = -1.;
                      }
                    trial.update_ghost_values();
                    system.assemble_stage(trial, invalid_parent ? System::EvaluationMode::candidate_recovery
                                          : System::EvaluationMode::residual);
                  }
              }
            catch (const ExcNonlinearSolverNoConvergence &)
              {
                rejected = !invalid_parent;
                exception = std::current_exception();
              }
            catch (const std::exception &error)
              {
                const std::string report = error.what();
                rejected = invalid_parent && report.find("Invalid accepted phase") != std::string::npos
                           && report.find("failed on rank " + std::to_string(source)) != std::string::npos;
                exception = std::current_exception();
              }
            const auto count = Utilities::MPI::sum(rejected, system.comm);
            AssertThrow(count == ranks, ExcMessage("Ranks disagreed on the midpoint failure or a failed correction was accepted."));
            sim.get_pcout() << "   Midpoint failure check " << failure << " on " << count << " ranks." << std::endl;
            // Exercise the ordinary Simulator's timestep-failure policy.
            std::rethrow_exception(exception);
          });
      }

      std::pair<std::string,std::string> execute(TableHandler &) override
      {
        return {};
      }

    private:
      std::string failure;
      bool exercised = false;
  };

  ASPECT_REGISTER_POSTPROCESSOR(MidpointFailureCheck,"midpoint failure check",
                                "Exercise collective midpoint failure types during the first attempted step.")
}
