/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#include <aspect/initial_composition/interface.h>
#include <aspect/material_model/phase_field_fault.h>
#include <aspect/material_model/phase_field_fault/strip_material_history.h>
#include <aspect/postprocess/interface.h>
#include <aspect/simulator_signals.h>

#include <fstream>

namespace aspect::InitialComposition
{
  template <int dim>
  class PolynomialFaultStress : public Interface<dim>, public SimulatorAccess<dim>
  {
    public:
      double initial_composition(const Point<dim> &point, const unsigned int field) const override
      {
        const auto &name = this->introspection().name_for_compositional_index(field);
        const double x = point[0], y = point[1];
        if (name == "stress_xx")
          return -4. + .3*x + .4*y + .5*y*y;
        if (name == "stress_yy")
          {
            // The final mesh resolves this piecewise quadratic. Prolonging
            // only the initial coarse polynomial would give a different field.
            const double right = std::max(0.,x-.5);
            return 2. + .2*x - .7*y + .25*x*x + .4*right*right;
          }
        if (name == "stress_xy")
          return 8. + .7*x - .3*y;
        AssertThrow(name == "phase_field", ExcInternalError());
        return .2;
      }
  };
  ASPECT_REGISTER_INITIAL_COMPOSITION_MODEL(PolynomialFaultStress, "polynomial fault stress",
                                            "Signed Cartesian Q2 stress components in Pa and a constant phase.")
}

namespace aspect::Postprocess
{
  template <int dim>
  class InitialFaultStress : public Interface<dim>, public SimulatorAccess<dim>
  {
    public:
      void initialize() override
      {
        if constexpr (dim == 2)
          this->get_signals().post_advection_solver.connect(
            [this](const SimulatorAccess<dim> &, const bool temperature, const unsigned int field, const SolverControl &)
          {
            if (temperature || this->introspection().name_for_compositional_index(field) != "stress_yy")
              return;
            write_parent("parent");
          });
      }

      std::pair<std::string,std::string> execute(TableHandler &) override
      {
        if constexpr (dim == 2)
          if (this->get_parameters().skip_solvers_on_initial_refinement && this->get_timestep_number() == 0)
            write_parent("initial-output");
        return {};
      }

    private:
      void write_parent(const std::string &prefix) const
      {
        if constexpr (dim == 2)
          {
            const auto &fault = dynamic_cast<const MaterialModel::PhaseFieldFault<dim> &>(this->get_material_model());
            const auto step = this->get_timestep_number();
            if (step > (fault.uses_coupled_phase_mechanics() ? 1u : 0u))
              return;
            const auto &mesh = this->get_triangulation();
            const auto rank = Utilities::MPI::this_mpi_process(this->get_mpi_communicator());
            std::ofstream out(this->get_output_directory() + prefix + "-" + std::to_string(step) + "-" +
                              std::to_string(mesh.n_global_active_cells()) + "-r" + std::to_string(rank) + ".csv");
            out << "cell,q,x,y,xx,yy,xy,zz,cohesive_norm\n" << std::setprecision(17);
            for (const auto &cell : this->get_dof_handler().active_cell_iterators())
              if (cell->is_locally_owned())
                {
                  const QGauss<dim> stokes_rule(3);
                  const auto &rule = fault.uses_coupled_phase_mechanics() ?
                                     fault.strip_history().sections().cells.at(cell->id()).quadrature : stokes_rule;
                  for (unsigned int q=0; q<rule.size(); ++q)
                    {
                      const auto x = this->get_mapping().transform_unit_to_real_cell(cell,rule.point(q));
                      out << cell->id() << ',' << q << ',' << x[0] << ',' << x[1];
                      if (fault.uses_coupled_phase_mechanics())
                        {
                          const auto &material = fault.strip_history();
                          // At initialization read native state. At the first physical step
                          // read the arriving parcel which will enter the midpoint solve.
                          const auto &parent = step == 0 ?
                                               static_cast<const GrowingFault::MaxwellState &>(material.history().cells.at(cell->id())[q]) :
                                               material.transported_parent(cell->id())[q];
                          out << ',' << parent.stress[0][0] << ',' << parent.stress[1][1] << ','
                              << parent.stress[0][1] << ',' << parent.stress[2][2] << ',' << parent.cohesive_strain.norm();
                        }
                      else
                        {
                          // Isolate the mature Stokes parent's contribution by setting the
                          // test-point slip weight (phase) and the viscous strain rate to zero.
                          const auto parent = fault.stage_stress(cell,x,0.,SymmetricTensor<2,dim>());
                          out << ',' << parent[0][0] << ',' << parent[1][1] << ',' << parent[0][1] << ",,";
                        }
                      out << '\n';
                    }
                }
            AssertThrow(out.good(),ExcMessage("Unable to write the initial stress samples."));
          }
      }
  };
  ASPECT_REGISTER_POSTPROCESSOR(InitialFaultStress, "initial fault stress samples",
                                "Read the numerical parents after the tensor composition stage and before mechanics.")
}
