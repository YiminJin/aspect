/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#include <aspect/postprocess/interface.h>
#include <aspect/simulator/solver/dg_transport.h>
#include <fstream>
#include <iomanip>

namespace aspect::Postprocess
{
  namespace
  {
    enum class Profile
    {
      smooth, pulse, constant, polynomial, incoming_jump
    };

    class IncomingStress : public Function<2>
    {
      public:
        IncomingStress(const Profile profile, const Tensor<1,2> &velocity)
          : Function<2>(3), profile(profile), velocity(velocity) {}

        double value(const Point<2> &point, const unsigned int c) const override
        {
          const Point<2> p = point - this->get_time()*velocity;
          const std::array<double,3> amplitude = {{1000.,-400.,700.}};
          switch (profile)
            {
              case Profile::smooth:
                if (c == 0)
                  return 1000.*std::exp(-std::pow((p[0]-.35)/.16,2)-std::pow((p[1]-.49)/.18,2));
                if (c == 1)
                  return -400.*std::cos(2.*numbers::PI*p[0])*std::cos(numbers::PI*p[1]);
                return 700.*std::sin(numbers::PI*(p[0]+p[1]))*std::cos(numbers::PI*p[0]);
              case Profile::pulse:
                return amplitude[c]*(p[0]<.25 ? 0. : p[0]<.5 ? 1. : p[0]<.75 ? -1. : 0.);
              case Profile::constant:
                return amplitude[c];
              case Profile::polynomial:
                return amplitude[c]*(1.+p[0]*p[1]+2.*p[1]*p[1]);
              case Profile::incoming_jump:
                return amplitude[c]*(p[0]<.5 ? (p[1]<.5 ? .3 : 1.) : 0.);
            }
          AssertThrow(false,ExcInternalError());
          return 0.;
        }

      private:
        const Profile profile;
        const Tensor<1,2> velocity;
    };

    void sample(const SimulatorAccess<2> &sim,
                const Profile             profile,
                const std::string        &name,
                const Tensor<1,2>        &speed,
                const double              duration,
                const unsigned int        intervals = 1)
    {
      const auto &intro = sim.introspection();
      const std::array<unsigned int,3> fields = {{
          intro.compositional_index_for_name("tau_xx"),
          intro.compositional_index_for_name("tau_yy"),intro.compositional_index_for_name("tau_xy")
        }
      };
      const auto &system = sim.get_fe();
      const auto &dg = system.base_element(intro.base_elements.compositional_fields[fields[0]]);
      const auto comm = sim.get_mpi_communicator();
      const auto &sets = intro.index_sets;
      LinearAlgebra::BlockVector owned, accepted;
      owned.reinit(sets.system_partitioning,comm);
      accepted.reinit(sets.system_partitioning,sets.system_relevant_partitioning,comm);
      IncomingStress exterior(profile,speed);
      std::vector<types::global_dof_index> indices(system.n_dofs_per_cell());
      for (const auto &cell : sim.get_dof_handler().active_cell_iterators())
        if (cell->is_locally_owned())
          {
            cell->get_dof_indices(indices);
            for (unsigned int i=0; i<indices.size(); ++i)
              if (sim.get_dof_handler().locally_owned_dofs().is_element(indices[i]))
                {
                  const auto component = system.system_to_component_index(i).first;
                  for (unsigned int d=0; d<2; ++d)
                    if (component == intro.component_indices.velocities[d])
                      owned[indices[i]] = speed[d];
                  for (unsigned int c=0; c<fields.size(); ++c)
                    if (component == intro.component_indices.compositional_fields[fields[c]])
                      {
                        // The pulse and the subface step have two distinct traces at
                        // a cell boundary. Use the owning cell's side of each jump.
                        const auto p = profile == Profile::pulse || profile == Profile::incoming_jump ?
                                       cell->center() : sim.get_mapping().transform_unit_to_real_cell(cell,system.unit_support_point(i));
                        owned[indices[i]] = exterior.value(p,c);
                      }
                }
          }
      owned.compress(VectorOperation::insert);
      accepted = owned;
      const Transport::StressInflow inflow = [&](types::boundary_id, const Point<2> &point, double time, Vector<double> &values)
      {
        exterior.set_time(time);
        exterior.vector_value(point, values);
        return true;
      };
      const double dt = duration/intervals;
      auto transported = Transport::advect_stress(sim,fields,accepted,inflow,0.,dt);
      for (unsigned int k=1; k<intervals; ++k)
        {
          // The donor pulse uses a smaller timestep on the same fixed grid.
          // Carry all three returned coefficients to the next interval's input.
          for (const auto &cell : sim.get_dof_handler().active_cell_iterators())
            if (cell->is_locally_owned())
              {
                cell->get_dof_indices(indices);
                for (unsigned int c=0; c<fields.size(); ++c)
                  for (unsigned int i=0; i<dg.n_dofs_per_cell(); ++i)
                    {
                      const auto field = intro.component_indices.compositional_fields[fields[c]];
                      owned[indices[system.component_to_system_index(field,i)]] = transported.at(cell->id())[i].access_raw_entry(c);
                    }
              }
          owned.compress(VectorOperation::insert);
          accepted = owned;
          transported = Transport::advect_stress(sim,fields,accepted,inflow,k*dt,dt);
        }
      std::ofstream stream(sim.get_output_directory()+name+'-'+std::to_string(Utilities::MPI::this_mpi_process(comm))+".csv");
      stream << std::setprecision(17) << "cell,i,x,y,xx,yy,xy\n";
      for (const auto &cell : sim.get_dof_handler().active_cell_iterators())
        if (cell->is_locally_owned())
          for (unsigned int i=0; i<dg.n_dofs_per_cell(); ++i)
            {
              const auto p = sim.get_mapping().transform_unit_to_real_cell(cell,dg.unit_support_point(i));
              const auto &stress = transported.at(cell->id())[i];
              stream << cell->id() << ',' << i << ',' << p[0] << ',' << p[1] << ','
                     << stress[0][0] << ',' << stress[1][1] << ',' << stress[0][1] << '\n';
            }
    }
  }

  template <int dim>
  class StressTranslation : public Interface<dim>, public SimulatorAccess<dim>
  {
    public:
      static void declare_parameters(ParameterHandler &prm)
      {
        prm.enter_subsection("Postprocess");
        prm.declare_entry("Stress pulse fixture intervals", "1", Patterns::Integer(1),
                          "Number of equal physical intervals for the manufactured PF4 signed pulse.");
        prm.leave_subsection();
      }

      void parse_parameters(ParameterHandler &prm) override
      {
        prm.enter_subsection("Postprocess");
        intervals = prm.get_integer("Stress pulse fixture intervals");
        prm.leave_subsection();
      }

      std::pair<std::string,std::string> execute(TableHandler &) override
      {
        if constexpr (dim == 2)
          {
            const Tensor<1,2> speed({.4,.2}), horizontal({.4,0.});
            if (intervals > 1)
              sample(*this,Profile::pulse,"pulse-donor",horizontal,.2,intervals);
            else if (this->get_triangulation().has_hanging_nodes())
              {
                sample(*this,Profile::polynomial,"to-coarse",horizontal,.2);
                sample(*this,Profile::polynomial,"to-fine",-horizontal,.2);
                sample(*this,Profile::incoming_jump,"half-jump",horizontal,.00001);
                sample(*this,Profile::incoming_jump,"jump",horizontal,.00002);
              }
            else
              {
                sample(*this,Profile::smooth,"forward",speed,.2);
                sample(*this,Profile::smooth,"reverse",-speed,.2);
                sample(*this,Profile::constant,"constant",speed,.2);
                sample(*this,Profile::pulse,"pulse",horizontal,.2);
              }
          }
        else
          AssertThrow(false,ExcMessage("The stress translation probe uses plane-strain tensors."));
        return {"Spatial stress samples", "written"};
      }

    private:
      unsigned int intervals = 1;
  };
  ASPECT_REGISTER_POSTPROCESSOR(StressTranslation,"stress translation samples",
                                "Record all owned native stress coefficients after a manufactured DG translation.")
}
