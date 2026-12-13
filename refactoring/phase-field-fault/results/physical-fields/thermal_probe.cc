// Test only. Observe the production assemblers before constraint elimination.
#include <aspect/simulator.h>
#include <aspect/simulator/assemblers/advection.h>
#include <aspect/simulator_signals.h>
#include <fstream>
#include <iomanip>

namespace aspect::Assemblers
{
  namespace
  {
    using Scratch = internal::Assembly::Scratch::AdvectionSystem<2>;
    using Data = internal::Assembly::CopyData::AdvectionSystem<2>;

    // Each file has one owner. Run with one thread per MPI rank.
    std::ofstream records(const SimulatorAccess<2> &sim, const std::string &name)
    {
      const auto rank = Utilities::MPI::this_mpi_process(sim.get_mpi_communicator());
      std::ofstream out(sim.get_output_directory()+name+"-"+std::to_string(rank),std::ios::app);
      AssertThrow(out,ExcIO());
      out << std::setprecision(17);
      return out;
    }

    class Volume : public AdvectionSystem<2>
    {
      public:
        void execute(internal::Assembly::Scratch::ScratchBase<2> &base,
                     internal::Assembly::CopyData::CopyDataBase<2> &copy) const override
        {
          AdvectionSystem<2>::execute(base,copy);
          const auto &s = dynamic_cast<Scratch &>(base);
          const auto &d = dynamic_cast<Data &>(copy);
          if (get_timestep_number()==0)
            return;
          const auto center = s.cell->center();
          const auto &values = s.finite_element_values;
          const auto &inputs = s.material_model_inputs;
          const auto &outputs = s.material_model_outputs;
          const double capacity = outputs.densities[0]*outputs.specific_heat[0];
          const auto &element = get_fe().base_element(introspection().base_elements.temperature);
          const auto &points = element.get_unit_support_points();
          // The cell-center Q2 test function vanishes on the boundary.
          // For linear T its integrated diffusive term is zero.
          for (unsigned int i=0; i<points.size(); ++i)
            if (points[i].distance(Point<2>(.5,.5))<1.e-12)
              {
                double balance = d.local_rhs(i);
                for (unsigned int j=0; j<points.size(); ++j)
                  {
                    const auto x = get_mapping().transform_unit_to_real_cell(s.cell,points[j]);
                    balance -= d.local_matrix(i,j)*(300.+x[0]);
                  }
                records(*this,"volume") << get_timestep_number() << ' ' << center << ' '
                                        << balance/(capacity*get_timestep()) << ' '
                                        << s.artificial_viscosity << ' ' << capacity << '\n';
              }
          if (std::abs(center[1]-46.875)<.01)
            {
              auto out = records(*this,"samples");
              for (unsigned int q=0; q<values.n_quadrature_points; ++q)
                out << get_timestep_number() << ' ' << values.quadrature_point(q) << ' '
                    << s.current_velocity_values[q] << ' ' << inputs.velocity[q] << ' '
                    << inputs.strain_rate[q][0][0] << '\n';
            }
          // Test the actual fixed-temperature constraints, away from corners.
          if (!s.advection_field->is_discontinuous(introspection()))
            for (unsigned int i=0; i<points.size(); ++i)
              {
                const auto x = get_mapping().transform_unit_to_real_cell(s.cell,points[i]);
                if ((x[1]==125. && points[i][0]==.5) || (x[0]==187.5 && points[i][1]==.5))
                  records(*this,"wall") << get_timestep_number() << ' ' << x << ' '
                                        << get_current_constraints().is_constrained(d.local_dof_indices[i]) << '\n';
              }
        }

        std::vector<double> compute_residual(internal::Assembly::Scratch::ScratchBase<2> &base) const override
        {
          const auto residual = AdvectionSystem<2>::compute_residual(base);
          const auto &s = dynamic_cast<Scratch &>(base);
          if (get_timestep_number()==2 && std::abs(s.material_model_inputs.current_cell->center()[1]-46.875)<.01)
            {
              auto out = records(*this,"history");
              for (unsigned int q=0; q<residual.size(); ++q)
                out << s.finite_element_values.quadrature_point(q) << ' '
                    << s.old_velocity_values[q] << ' ' << s.old_old_velocity_values[q] << ' '
                    << s.material_model_inputs.velocity[q] << ' ' << s.current_velocity_values[q] << ' '
                    << s.old_field_values[q]-s.old_old_field_values[q] << ' '
                    << (s.old_field_grads[q]+s.old_old_field_grads[q])*.5 << ' '
                    << residual[q]/(s.material_model_outputs.densities[q]*s.material_model_outputs.specific_heat[q]) << '\n';
            }
          return residual;
        }
    };

    class Boundary : public AdvectionSystemBoundaryFace<2>
    {
      public:
        void execute(internal::Assembly::Scratch::ScratchBase<2> &base,
                     internal::Assembly::CopyData::CopyDataBase<2> &copy) const override
        {
          const auto &s = dynamic_cast<Scratch &>(base);
          const auto &d = dynamic_cast<Data &>(copy);
          const auto matrix = d.local_matrix;
          const auto rhs = d.local_rhs;
          AdvectionSystemBoundaryFace<2>::execute(base,copy);
          if (get_timestep_number()!=1 || s.cell->face(s.face_number)->center()[0]!=187.5)
            return;
          double source = 0.;
          for (unsigned int i=0; i<rhs.size(); ++i)
            {
              source += d.local_rhs(i)-rhs(i);
              for (unsigned int j=0; j<rhs.size(); ++j)
                source -= 300.*(d.local_matrix(i,j)-matrix(i,j));
            }
          const auto &out = s.face_material_model_outputs;
          records(*this,"inlet") << s.cell->center() << ' '
                                 << source/(out.densities[0]*out.specific_heat[0]*get_timestep()) << '\n';
        }
    };

    class Interior : public AdvectionSystemInteriorFace<2>
    {
      public:
        void execute(internal::Assembly::Scratch::ScratchBase<2> &base,
                     internal::Assembly::CopyData::CopyDataBase<2> &copy) const override
        {
          const auto &s = dynamic_cast<Scratch &>(base);
          const auto &d = dynamic_cast<Data &>(copy);
          const auto matrix = d.local_matrix;
          AdvectionSystemInteriorFace<2>::execute(base,copy);
          if (get_timestep_number()!=1)
            return;
          const auto k = nth_interface_matrix<2>(get_fe().reference_cell(),s.face_number);
          if (!d.assembled_matrices[k])
            return;
          const auto neighbor = s.cell->neighbor(s.face_number);
          // Apply the four blocks to the two distinct traces of a 10 K jump.
          double here = 0., there = 0.;
          for (unsigned int i=0; i<matrix.m(); ++i)
            for (unsigned int j=0; j<matrix.n(); ++j)
              {
                here -= 300.*(d.local_matrix(i,j)-matrix(i,j))+310.*d.local_matrices_int_ext[k](i,j);
                there -= 300.*d.local_matrices_ext_int[k](i,j)+310.*d.local_matrices_ext_ext[k](i,j);
              }
          const auto &out = s.face_material_model_outputs;
          const double scale = out.densities[0]*out.specific_heat[0]*get_timestep();
          records(*this,"jump") << s.cell->center() << ' ' << neighbor->center() << ' '
                                << here/scale << ' ' << there/scale << ' ' << neighbor->subdomain_id() << ' '
                                << s.neighbor_face_material_model_inputs.velocity.front() << '\n';
        }
    };
  }

  template <int dim>
  void connect_thermal_probe(SimulatorSignals<dim> &signals)
  {
    if constexpr (dim==2)
      signals.set_assemblers.connect([](const SimulatorAccess<dim> &, Manager<dim> &assemblers)
      {
        for (auto &a : assemblers.advection_system[0])
          if (dynamic_cast<AdvectionSystem<2> *>(a.get()))
            a = std::make_unique<Volume>();
        for (auto &a : assemblers.advection_system_on_boundary_face[0])
          if (dynamic_cast<AdvectionSystemBoundaryFace<2> *>(a.get()))
            a = std::make_unique<Boundary>();
        for (auto &a : assemblers.advection_system_on_interior_face[0])
          if (dynamic_cast<AdvectionSystemInteriorFace<2> *>(a.get()))
            a = std::make_unique<Interior>();
      });
  }
}

ASPECT_REGISTER_SIGNALS_CONNECTOR(aspect::Assemblers::connect_thermal_probe<2>,
                                  aspect::Assemblers::connect_thermal_probe<3>)
