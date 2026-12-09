/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#include <aspect/material_model/phase_field_fault.h>
#include <aspect/material_model/phase_field_fault/strip_material_history.h>
#include <aspect/postprocess/interface.h>
#include <aspect/simulator_signals.h>
#include <deal.II/fe/fe_tools.h>

namespace aspect::Postprocess
{
  namespace
  {
    void record_parent(const SimulatorAccess<2> &sim, const std::string &cell, const unsigned int q, const std::string &file)
    {
      const auto &material = dynamic_cast<const MaterialModel::PhaseFieldFault<2> &>(sim.get_material_model()).strip_history();
      const auto &intro = sim.introspection();
      const std::array<unsigned int,3> fields = {{
          intro.compositional_index_for_name("stress_xx"),
          intro.compositional_index_for_name("stress_yy"),
          intro.compositional_index_for_name("stress_xy")
        }
      };
      const auto &element = sim.get_fe().base_element(intro.base_elements.compositional_fields[fields[0]]);
      Transport::CellStress input;
      for (const auto &[id,cut] : material.sections().cells)
        {
          const auto &history = material.history().cells.at(id);
          std::vector<SymmetricTensor<2,2>> native(history.size());
          for (unsigned int i=0; i<history.size(); ++i)
            for (unsigned int j=0; j<2; ++j)
              for (unsigned int k=j; k<2; ++k)
                native[i][j][k] = history[i].cohesive_strain[j][k];
          FullMatrix<double> projection(element.n_dofs_per_cell(),native.size());
          FETools::compute_projection_from_quadrature_points_matrix(element,QGauss<2>(3),cut.quadrature,projection);
          input[id].resize(element.n_dofs_per_cell());
          FETools::compute_projection_from_quadrature_points(projection,native,input[id]);
        }
      auto delta = input;
      // Replay the spatial operation on a copy. The original prepared native
      // parent below is read directly from the production material.
      const Transport::StressInflow exterior = [](const auto, const auto &, const double, Vector<double> &v)
      {
        v = 0.;
        return true;
      };
      Transport::advect_stress(sim, fields, sim.get_old_solution(), exterior,
                               sim.get_time()-sim.get_timestep(), sim.get_timestep(), &delta);

      for (const auto &[id, rule] : material.sections().cells)
        if (id.to_string() == cell)
          {
            const auto &point = rule.quadrature.point(q);
            const auto sample = [&](const Transport::CellStress &field)
            {
              SymmetricTensor<2,2> value;
              for (unsigned int j=0; j<element.n_dofs_per_cell(); ++j)
                value += field.at(id)[j] * element.shape_value(j,point);
              return value;
            };
            const auto &strip = material.history().sections.at(rule.section[q]);
            const auto plane = material.sections().shear(strip.angle);
            std::ofstream out(sim.get_output_directory()+file);
            out << "component,accepted,resolved,increment,incoming,plane,incoming_phase,incoming_signed_shear\n" << std::setprecision(17);
            for (const auto &[i,j] :
                 {
                   std::pair {0,0}, std::pair {1,1}, std::pair {0,1}
                 })
              out << i << j << ',' << material.history().cells.at(id).at(q).cohesive_strain[i][j] << ','
                  << sample(input)[i][j] << ',' << sample(delta)[i][j] << ','
                  << material.transported_parent(id).at(q).cohesive_strain[i][j] << ',' << plane[i][j] << ',' << material.transported_parent(id)[q].phase << ','
                  << material.transported_parent(id)[q].signed_shear << '\n';
            out.close();
            AssertThrow(!out.fail(), ExcMessage("Cannot write the receiving point."));
          }
    }
  }

  template <int dim>
  class CohesiveParentProbe : public Interface<dim>, public SimulatorAccess<dim>
  {
    public:
      void initialize() override
      {
        if constexpr (dim == 2)
          this->get_signals().post_nonlinear_solver.connect([this](const SolverControl &)
          {
            if (this->get_timestep_number() == 2)
              record_parent(*this,"18_0:",14,"interior-parent.csv");
            if (this->get_timestep_number() == 3)
              record_parent(*this,"10_0:",5,"cohesive-parent.csv");
          });
      }

      std::pair<std::string,std::string> execute(TableHandler &) override
      {
        return {};
      }
  };

  ASPECT_REGISTER_POSTPROCESSOR(CohesiveParentProbe, "cohesive parent probe",
                                "Read the prepared native parent and replay the DG increment at the specified receiver.")
}
