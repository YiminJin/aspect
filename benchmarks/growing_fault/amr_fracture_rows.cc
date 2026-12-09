/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#include <aspect/phase_field/fracture_rows.h>
#include <aspect/postprocess/interface.h>
#include <fstream>

namespace aspect::Postprocess
{
  /** Exercise the discrete surface law on the same Bernstein mesh for all
   * three geometries. The Python reference integrates physical rectangles
   * and interface pieces independently from the production rows. */
  template <int dim>
  class GrowingFractureRows : public Interface<dim>, public SimulatorAccess<dim>
  {
    public:
      std::pair<std::string,std::string> execute(TableHandler &) override
      {
        if constexpr (dim == 2)
          {
            const auto &model = this->get_parameters().surface_energy_model;
            const auto field = this->introspection().compositional_index_for_name(model.composition);
            const auto component = this->introspection().component_indices.compositional_fields[field];
            const auto block = this->introspection().block_indices.compositional_fields[field];
            const auto offset = this->get_solution().get_block_indices().block_start(block);
            const auto &fe = this->get_fe();
            const auto rank = Utilities::MPI::this_mpi_process(this->get_mpi_communicator());
            const auto path = this->get_output_directory() + "fracture-rows-"
                              + Utilities::int_to_string(this->get_timestep_number(),4)
                              + "-r" + std::to_string(rank) + ".txt";
            std::ofstream out(path);
            out << std::setprecision(17);
            out << "scale " << model.length_scale << ' ' << this->get_parameters().phase_discontinuous_penalty
                << ' ' << model.fracture_energy << '\n';

            // The tiny patch uses full vectors so both traces of partition
            // faces can be assigned from their physical cell coordinates.
            const auto n = this->get_solution().block(block).size();
            Vector<double> incoming(n), endpoint(n), stage(n), direction(n), affine(n), x(n);
            std::vector<types::global_dof_index> indices(fe.n_dofs_per_cell());
            for (const auto &cell : this->get_dof_handler().active_cell_iterators())
              if (!cell->is_artificial())
                {
                  const auto box = cell->bounding_box().get_boundary_points();
                  if (cell->is_locally_owned())
                    out << "cell " << cell->id() << ' ' << box.first << ' ' << box.second;
                  cell->get_dof_indices(indices);
                  for (unsigned int j=0; j<9; ++j)
                    {
                      const auto i = indices[fe.component_to_system_index(component,j)] - offset;
                      incoming[i] = .24 + .11*std::cos(2.1*box.first[0] + 3.4*box.second[1] + .83*j);
                      direction[i] = .4*std::sin(box.second[0] - 2.7*box.first[1] + .64*j);
                      endpoint[i] = incoming[i] + .1 + .1*direction[i];
                      stage[i] = .5*(incoming[i]+endpoint[i]);
                      x[i] = box.first[0] + .5*(j%3)*(box.second[0]-box.first[0]);
                      affine[i] = (1.+x[i])/4.;
                      if (cell->is_locally_owned())
                        out << ' ' << i;
                    }
                  if (cell->is_locally_owned())
                    out << '\n';
                }

            const std::array<std::string,3> laws = {{"AT1", "CZM", "AT2"}};
            for (const auto &law : laws)
              {
                const PhaseField::SurfaceEnergyModel surface
                {
                  PhaseField::CrackGeometry::select(law),
                             model.composition,model.fracture_energy,model.length_scale
                };
                const PhaseField::FractureRows rows(*this,field,surface);
                if (law == model.geometry.name())
                  {
                    for (const auto &[i,mass] : rows.mass)
                      out << "mass " << i << ' ' << mass << '\n';
                    for (const auto &[ij,value] : rows.stiffness)
                      if (value != 0.)
                        out << "stiffness " << ij.first << ' ' << ij.second << ' ' << value << '\n';
                  }

                Vector<double> residual(n), action(n), affine_residual(n), affine_action(n);
                PhaseField::FractureRows::Matrix tangent;
                rows.add_residual_and_tangent(stage,residual,&tangent);
                rows.add_residual_and_tangent(affine,affine_residual);
                for (const auto &[ij,value] : tangent)
                  {
                    action[ij.first] += value*direction[ij.second];
                    affine_action[ij.first] += value*x[ij.second];
                  }
                Vector<double> minus(stage), plus(stage), r_minus(n), r_plus(n);
                const double epsilon = 1.e-4;
                minus.add(-epsilon,direction);
                plus.add(epsilon,direction);
                rows.add_residual_and_tangent(minus,r_minus);
                rows.add_residual_and_tangent(plus,r_plus);
                for (const auto &[i,mass] : rows.mass)
                  out << "row " << law << ' ' << i << ' ' << residual[i] << ' ' << action[i]
                      << ' ' << r_minus[i] << ' ' << r_plus[i] << ' ' << affine_residual[i]
                      << ' ' << affine_action[i] << '\n';

                const double Kf = surface.fracture_energy/(surface.geometry.normalization()*surface.length_scale);
                double e0 = 0., e1 = 0., change = 0., affine_energy = 0., from_zero = 0.;
                const Vector<double> zero(n);
                rows.add_energy_and_change(incoming,zero,Kf,e0,from_zero);
                rows.add_energy_and_change(endpoint,incoming,Kf,e1,change);
                rows.add_energy_and_change(affine,zero,Kf,affine_energy,from_zero);
                out << "energy " << law << ' ' << e0 << ' ' << e1 << ' ' << change << ' ' << affine_energy << '\n';
              }
            out.close();
            AssertThrow(Utilities::MPI::min(static_cast<unsigned int>(!out.fail()),this->get_mpi_communicator()),
                        ExcMessage("Could not write the fracture row diagnostic."));
          }
        return {"",""};
      }
  };

  ASPECT_REGISTER_POSTPROCESSOR(GrowingFractureRows, "growing fracture rows",
                                "Export discrete crack surface residuals, tangents and energies on a small Cartesian mesh.")
}
