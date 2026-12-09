/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#include <aspect/postprocess/interface.h>
#include <aspect/simulator/solver/dg_transport.h>
#include <aspect/simulator_signals.h>

namespace aspect::Postprocess
{
  template <int dim>
  class OrderedDamageFlux : public Interface<dim>, public SimulatorAccess<dim>
  {
    public:
      void initialize() override
      {
        if constexpr (dim==2)
          this->get_signals().post_advection_solver.connect(
            [this](const SimulatorAccess<2> &sim, const bool temperature, const unsigned int field, const SolverControl &)
          {
            if (!temperature && this->get_timestep_number()==1 &&
                field==sim.introspection().compositional_index_for_name("stress_xx"))
              check_flux(sim);
          });
      }

      std::pair<std::string,std::string> execute(TableHandler &) override
      {
        return {};
      }

    private:
      static void check_flux(const SimulatorAccess<2> &sim)
      {
        const auto &intro=sim.introspection();
        const auto phase=intro.compositional_index_for_name("phase_field");
        const auto component=intro.component_indices.compositional_fields[phase];
        const auto block=intro.block_indices.compositional_fields[phase];
        const auto &parent=sim.get_old_solution();
        const auto &fe=sim.get_fe();
        const auto comm=sim.get_mpi_communicator();
        LinearAlgebra::BlockVector inherited(parent), recovered(parent), frozen(parent), end(parent);
        LinearAlgebra::Vector b(intro.index_sets.system_partitioning[block],comm), total(b);
        std::vector<types::global_dof_index> ids(fe.n_dofs_per_cell());
        for (const auto &cell:sim.get_dof_handler().active_cell_iterators())
          if (cell->is_locally_owned())
            {
              cell->get_dof_indices(ids);
              for (unsigned int j=0; j<9; ++j)
                {
                  const double x=cell->vertex(0)[0]+.5*(j%3)*(cell->vertex(1)[0]-cell->vertex(0)[0]);
                  double old=.4+.15*x, production=.3-.06*x;
                  // Discontinuous interior histories include a saturated cell
                  // and a neighboring band with zero production. Their domains
                  // of dependence do not reach the outlet during this leg.
                  if (cell->center()[0]>=.25 && cell->center()[0]<.5)
                    {
                      old=.96;
                      production=.04;
                    }
                  else if (cell->center()[0]>=.5 && cell->center()[0]<.75)
                    {
                      old=.05;
                      production=0.;
                    }
                  const auto i=ids[fe.component_to_system_index(component,j)]-parent.get_block_indices().block_start(block);
                  b[i]=old;
                  total[i]=old+production;
                }
            }
        b.compress(VectorOperation::insert);
        total.compress(VectorOperation::insert);
        inherited.block(block)=b;
        recovered.block(block)=total;
        const double h=.005, distance=6.*h;
        const Transport::ScalarInflow<2> inflow=[](const auto, const auto &, const double t)
        {
          return .4-.15*6.*t;
        };
        Transport::advect_phase_with_production(sim,phase,inflow,inherited,inherited,0.,h,frozen);
        Transport::advect_phase_with_production(sim,phase,inflow,inherited,recovered,0.,h,end);
        double db=0.,dp=0.,least=1.,largest=0.;
        for (const auto &cell:sim.get_dof_handler().active_cell_iterators())
          if (cell->is_locally_owned())
            {
              cell->get_dof_indices(ids);
              for (unsigned int j=0; j<9; ++j)
                {
                  const auto i=ids[fe.component_to_system_index(component,j)];
                  const double prod=end[i]-frozen[i];
                  db+=(frozen[i]-inherited[i])*cell->measure()/9.;
                  dp+=(prod-(recovered[i]-inherited[i]))*cell->measure()/9.;
                  least=std::min(least,prod);
                  largest=std::max(largest,static_cast<double>(end[i]));
                }
            }
        db=Utilities::MPI::sum(db,comm);
        dp=Utilities::MPI::sum(dp,comm);
        least=Utilities::MPI::min(least,comm);
        largest=Utilities::MPI::max(largest,comm);
        // Integral of (inlet - outlet) times speed over the leg (m²).
        // The outlet samples x=2-6t and the reservoir has zero new production.
        const double expected_b=-.3*distance, expected_p=-distance*(.18+.03*distance);
        sim.get_pcout()<<std::setprecision(16)<<"Ordered damage flux: inherited "<<db<<", production "<<dp
                       <<", expected "<<expected_b<<' '<<expected_p<<" m^2; minimum production "<<least
                       <<", maximum total "<<largest<<std::endl;
        AssertThrow(std::abs(db-expected_b)<1e-12 && std::abs(dp-expected_p)<1e-12 &&
                    least>=-1e-13 && largest<=1.+1e-13,ExcMessage("Ordered transport failed the open-boundary balance."));
      }
  };

  ASPECT_REGISTER_POSTPROCESSOR(OrderedDamageFlux,"ordered damage flux","Check the outgoing phase transfer against integrated reservoir flux.")
}
