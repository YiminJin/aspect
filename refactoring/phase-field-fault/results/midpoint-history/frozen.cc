/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#include <aspect/material_model/phase_field_fault.h>
#include <aspect/material_model/phase_field_fault/cohesive_curve_history.h>
#include <aspect/material_model/phase_field_fault/prescribed_cohesive_curve.h>
#include <aspect/material_model/phase_field_fault/stress_fields.h>
#include <aspect/boundary_velocity/interface.h>
#include <aspect/simulator_signals.h>
#include <fstream>
#include <iomanip>

namespace aspect
{
  namespace
  {
    constexpr unsigned int layers = 256;
    constexpr double dy = .5/layers;
    unsigned int layer(const double y)
    {
      return std::min(layers-1,static_cast<unsigned int>(std::max(0.,std::floor(y/dy))));
    }
  }

  namespace BoundaryVelocity
  {
    // Traces of the independent continuous Q2 displacement solution.
    template <int dim>
    class SideTrace : public StageTimeInterface<dim>, public SimulatorAccess<dim>
    {
      public:
        Tensor<1,dim> boundary_velocity(const types::boundary_id id,const Point<dim> &p) const override
        {
          return boundary_velocity_at_time(id,p,this->get_time());
        }
        Tensor<1,dim> boundary_velocity_at_time(const types::boundary_id,const Point<dim> &p,const double time) const override
        {
          static const auto values = []()
          {
            std::ifstream in("side.txt");
            std::vector<double> data(2*layers+1);
            for (auto &value : data)
              in >> value;
            AssertThrow(in.good(),ExcInternalError());
            return data;
          }();
          const unsigned int k = layer(p[1]);
          const double y=p[1]/dy-k;
          Tensor<1,dim> v;
          if (time>0.)
            v[0] = ((1.-y)*(1.-2.*y)*values[2*k]+4.*y*(1.-y)*values[2*k+1]+y*(2.*y-1.)*values[2*k+2])
                   *(time<=.25 ? 1. : -1.);
          return v;
        }
    };
    ASPECT_REGISTER_BOUNDARY_VELOCITY_MODEL(SideTrace,"section side trace","Private Q2 side trace.")
  }

  namespace MaterialModel
  {
    template <int dim>
    class Hold : public PhaseFieldFault<dim>, public GrowingFault::PrescribedCohesiveCurve
    {
      public:
        static void declare_parameters(ParameterHandler &) {}
        void parse_parameters(ParameterHandler &prm) override
        {
          this->parse_fault_parameters(prm,true);
        }
        MaterialFaultTrace<2> curve_at(const double) const override
        {
          MaterialFaultTrace<2> curve;
          curve.initialize({0.,0.}, {.015625,.5}, {{1.e-14,.25},{.015625-1.e-14,.25}},0.,.25,true);
          return curve;
        }
        void stage_curve_endpoint(const Vector<double> &rates,const std::vector<Point<2>> &,
                                  const GrowingFault::History &endpoint) const override
        {
          raw=endpoint;
          rate=rates;
        }
        void initialize() override
        {
          if constexpr (dim==2)
            {
              PhaseFieldFault<dim>::initialize();
              this->get_signals().post_accept_timestep.connect([this](LinearAlgebra::BlockVector &solution)
              {
                if (this->get_timestep_number()==0)
                  inject(solution);
                else
                  report();
              });
            }
        }
      private:
        mutable GrowingFault::History raw;
        mutable Vector<double> rate;

        void inject(LinearAlgebra::BlockVector &solution)
        {
          const auto &intro=this->introspection();
          const auto &fe=this->get_fe();
          const auto &material=this->cohesive_history();
          auto &history=const_cast<GrowingFault::History &>(material.history());
          const auto field=material.phase_field();
          const auto block=intro.block_indices.compositional_fields[field];
          const auto offset=solution.get_block_indices().block_start(block);
          LinearAlgebra::Vector phase(intro.index_sets.system_partitioning[block],this->get_mpi_communicator());
          std::vector<types::global_dof_index> ids(fe.n_dofs_per_cell());
          std::ifstream in("parent.txt");
          std::vector<double> d(3*layers),t(3*layers),a(8*layers),signed_sum(a.size()),absolute_sum(a.size());
          for (auto *v :
               {
                 &d,&t,&a,&signed_sum,&absolute_sum
               })
            for (auto &value : *v)
              in >> value;
          AssertThrow(in.good(),ExcInternalError());
          std::map<CellId,std::vector<GrowingFault::Stress>> stress;
          for (const auto &cell:this->get_dof_handler().active_cell_iterators())
            if (cell->is_locally_owned())
              {
                const auto k=layer(cell->center()[1]);
                cell->get_dof_indices(ids);
                auto &local=stress[cell->id()];
                local.resize(9);
                for (unsigned int i=0; i<9; ++i)
                  {
                    phase[ids[fe.component_to_system_index(intro.component_indices.compositional_fields[field],i)]-offset]=d[3*k+i/3];
                    const auto &element=fe.base_element(intro.base_elements.compositional_fields[2]);
                    local[i][0][1]=t[3*k+std::lround(2.*element.unit_support_point(i)[1])];
                  }
                auto &points=history.cells.at(cell->id());
                AssertThrow(points.size()==64,ExcInternalError());
                for (unsigned int q=0; q<points.size(); ++q)
                  {
                    const auto j=8*k+q%8;
                    points[q].cohesive_strain[0][1]=.5*a[j];
                    points[q].signed_shear=signed_sum[j];
                    points[q].absolute_shear=absolute_sum[j];
                    const double y=material.native_quadrature(cell->id()).point(q)[1];
                    points[q].stress[0][1]=(1.-y)*(1.-2.*y)*t[3*k]+4.*y*(1.-y)*t[3*k+1]+y*(2.*y-1.)*t[3*k+2];
                  }
              }
          phase.compress(VectorOperation::insert);
          solution.block(block)=phase;
          write_fault_stress_fields<dim>(*this, {{0,1,2}},solution,[&](const auto &cell)->const auto &
          {
            return stress.at(cell->id());
          });
        }

        void report() const
        {
          const auto &material=this->cohesive_history();
          const auto &accepted=material.history();
          const auto rank=Utilities::MPI::this_mpi_process(this->get_mpi_communicator());
          std::ofstream out("step-"+std::to_string(this->get_timestep_number())+"-"+std::to_string(rank)+".txt");
          out << std::setprecision(17) << this->get_time() << ' ' << this->get_timestep()
              << ' ' << rate[0] << ' ' << rate[1] << ' ' << accepted.vertex_rates[0] << ' ' << accepted.vertex_slip[0]
              << ' ' << accepted.vertex_tractions[0] << ' '
              << (material.friction().state().empty() ? 0. : material.friction().ages_in_seconds().front()) << '\n';
          for (const auto &cell:this->get_dof_handler().active_cell_iterators())
            if (cell->is_locally_owned())
              {
                const auto id=cell->id();
                const auto &rule=material.native_quadrature(id);
                for (unsigned int q=0; q<rule.size(); ++q)
                  {
                    out << layer(cell->center()[1]) << ' ' << q%8 << ' ' << cell->measure()*rule.weight(q);
                    const auto emit=[&](const auto &p)
                    {
                      out << ' ' << p.stress[0][1] << ' ' << 2.*p.cohesive_strain[0][1]
                          << ' ' << p.signed_shear << ' ' << p.absolute_shear;
                    };
                    emit(material.transported_parent(id)[q]);
                    emit(raw.cells.at(id)[q]);
                    emit(accepted.cells.at(id)[q]);
                    out << '\n';
                  }
              }
        }
    };
    ASPECT_REGISTER_MATERIAL_MODEL(Hold,"history hold","Frozen phase with an injected native endpoint.")
  }
}
