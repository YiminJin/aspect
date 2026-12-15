/* Private ASPECT material for a stationary straight shear band. */
#include <aspect/material_model/phase_field_fault.h>
#include <aspect/material_model/phase_field_fault/cohesive_curve_history.h>
#include <aspect/material_model/phase_field_fault/prescribed_cohesive_curve.h>
#include <aspect/simulator_signals.h>
#include <fstream>
#include <iomanip>

namespace aspect::MaterialModel
{
  template <int dim>
  class StraightBand : public PhaseFieldFault<dim>, public GrowingFault::PrescribedCohesiveCurve
  {
    public:
      static void declare_parameters(ParameterHandler &) {}
      void parse_parameters(ParameterHandler &prm) override
      {
        this->parse_fault_parameters(prm,true);
        unsigned int columns;
        std::ifstream in("case.txt");
        in >> columns >> edges;
        AssertThrow(in && edges>0,ExcInternalError());
      }

      MaterialFaultTrace<2> curve_at(const double) const override
      {
        std::vector<Point<2>> vertices;
        for (unsigned int i=0; i<=edges; ++i)
          vertices.emplace_back(.125+.75*i/edges,.25);
        MaterialFaultTrace<2> curve;
        curve.initialize({0.,0.}, {1.,.5},vertices,0.,.25,true);
        return curve;
      }

      void stage_curve_endpoint(const Vector<double> &,const std::vector<Point<2>> &,
                                const GrowingFault::History &) const override
      {}

      void initialize() override
      {
        if constexpr (dim==2)
          {
            PhaseFieldFault<dim>::initialize();
            this->get_signals().post_accept_timestep.connect([this](LinearAlgebra::BlockVector &solution)
            {
              if (this->get_timestep_number()==0)
                initialize_band(solution);
              else
                record_acceptance();
            });
          }
      }

    private:
      unsigned int edges=0;

      void initialize_band(LinearAlgebra::BlockVector &solution)
      {
        const auto &material=this->cohesive_history();
        auto &history=const_cast<GrowingFault::History &>(material.history());
        auto &law=const_cast<Rheology::FaultResistance &>(material.friction());
        std::vector<double> ages;
        for (const auto &label:law.curve_stations())
          ages.push_back(1.+.4*std::sin(10.*numbers::PI*(label.first_vertex+label.xi)/edges));
        law.restore_state(ages);

        const auto &intro=this->introspection();
        const auto &fe=this->get_fe();
        const auto field=material.phase_field();
        const auto block=intro.block_indices.compositional_fields[field];
        const auto component=intro.component_indices.compositional_fields[field];
        const auto offset=solution.get_block_indices().block_start(block);
        LinearAlgebra::Vector phase(intro.index_sets.system_partitioning[block],this->get_mpi_communicator());
        std::vector<types::global_dof_index> ids(fe.n_dofs_per_cell());
        for (const auto &cell:this->get_dof_handler().active_cell_iterators())
          if (cell->is_locally_owned())
            {
              const auto center=cell->center();
              const double d=std::abs(center[0]-.5)<.375 && std::abs(center[1]-.25)<.0625 ? .25 : 0.;
              cell->get_dof_indices(ids);
              for (unsigned int i=0; i<9; ++i)
                phase[ids[fe.component_to_system_index(component,i)]-offset]=d;
              const double H=2.*(80.e9/3)*6.e4/(85.e6*85.e6)*d*(1.+d)/((1.-d)*(1.-d));
              for (auto &point:history.cells.at(cell->id()))
                {
                  point.stress[0][1]=95.e6;
                  point.cohesive_strain[0][1]=.5*H*95.e6/(80.e9/3);
                }
            }
        phase.compress(VectorOperation::insert);
        solution.block(block)=phase;
      }

      void record_acceptance() const
      {
        const auto &material=this->cohesive_history();
        const auto &accepted=material.history();
        const auto rank=Utilities::MPI::this_mpi_process(this->get_mpi_communicator());
        const auto suffix=std::to_string(accepted.step)+"-"+std::to_string(rank)+".txt";
        std::ofstream ages("ages-"+suffix);
        for (const double age:material.friction().ages_in_seconds())
          ages << std::setprecision(17) << age << '\n';
        std::ofstream state("state-"+suffix);
        state << std::setprecision(17);
        for (const auto &cell:this->get_dof_handler().active_cell_iterators())
          if (cell->is_locally_owned())
            {
              state << cell->center()[0] << ' ' << cell->center()[1];
              for (const auto &p:accepted.cells.at(cell->id()))
                state << ' ' << p.stress[0][1] << ' ' << 2.*p.cohesive_strain[0][1]
                      << ' ' << p.signed_shear << ' ' << p.absolute_shear;
              state << '\n';
            }
        if (rank==0)
          {
            const auto &b=material.balance();
            std::ofstream("accepted.txt",std::ios::app) << std::setprecision(17)
                                                        << accepted.step << ' ' << accepted.time << ' ' << this->get_timestep() << ' ' << b.iterations
                                                        << ' ' << b.mechanical << ' ' << b.kkt << ' ' << b.friction_work << ' ' << b.adjoint_defect
                                                        << ' ' << b.storage_change << ' ' << b.prescribed_velocity_work << ' ' << b.phase_work << '\n';
          }
      }
  };
  ASPECT_REGISTER_MATERIAL_MODEL(StraightBand,"straight band","Stationary compatible straight fault.")
}
