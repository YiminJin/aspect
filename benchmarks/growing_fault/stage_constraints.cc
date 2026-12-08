/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#include <aspect/boundary_velocity/interface.h>
#include <aspect/geometry_model/interface.h>
#include <aspect/material_model/phase_field_fault.h>
#include <aspect/postprocess/interface.h>
#include <aspect/simulator/solver/phase_field_fault_assembly.h>
#include <aspect/simulator_signals.h>

namespace aspect::BoundaryVelocity
{
  /** An external explicit-time wall in SI units. Its y component must be masked. */
  template <int dim>
  class StageRamp : public StageTimeInterface<dim>, public SimulatorAccess<dim>
  {
    public:
      Tensor<1,dim> boundary_velocity (const types::boundary_id id, const Point<dim> &p) const override
      {
        return boundary_velocity_at_time(id,p,this->get_time());
      }
      Tensor<1,dim> boundary_velocity_at_time (const types::boundary_id, const Point<dim> &, const double t) const override
      {
        Tensor<1,dim> v;
        v[0]=1.e-4*(1.+t/.005);
        v[1]=-.0069;
        return v;
      }
  };
  ASPECT_REGISTER_BOUNDARY_VELOCITY_MODEL(StageRamp,"test stage ramp","A time-dependent SI velocity for the stage-load regression.")

  template <int dim>
  class EndpointOnlyWall : public Interface<dim>
  {
    public:
      Tensor<1,dim> boundary_velocity(const types::boundary_id, const Point<dim> &) const override
      {
        return {};
      }
  };
  ASPECT_REGISTER_BOUNDARY_VELOCITY_MODEL(EndpointOnlyWall,"test ordinary wall","Exercise a wall model with only the ordinary velocity interface.")
}

namespace aspect::Postprocess
{
  namespace
  {
    using Index = types::global_dof_index;

    template <class Visit>
    void visit_velocity_dofs(const SimulatorAccess<2> &sim, const Visit &visit)
    {
      const auto &fe=sim.get_fe();
      const auto &velocity=fe.base_element(sim.introspection().base_elements.velocities);
      std::vector<Index> ids(fe.n_dofs_per_cell());
      std::set<Index> visited;
      for (const auto &cell:sim.get_dof_handler().active_cell_iterators())
        if (!cell->is_artificial())
          {
            cell->get_dof_indices(ids);
            for (unsigned int j=0; j<ids.size(); ++j)
              {
                const unsigned int component=fe.system_to_component_index(j).first;
                if (component>1 || !visited.insert(ids[j]).second)
                  continue;
                const auto &unit=velocity.unit_support_point(fe.system_to_base_index(j).second);
                visit(ids[j],component,sim.get_mapping().transform_unit_to_real_cell(cell,unit));
              }
          }
    }

    void set_test_prescriptions(const SimulatorAccess<2> &sim, const double time, AffineConstraints<double> &constraints)
    {
      const auto prescribe=[&](const Index i,const double value)
      {
        if (constraints.can_store_line(i))
          {
            constraints.add_line(i);
            constraints.set_inhomogeneity(i,value);
          }
      };
      // Pa in ASPECT. The stage operator divides by G.
      prescribe(sim.introspection().system_dofs_per_block[0],100.+1000.*time);
      visit_velocity_dofs(sim,[&](const Index i,const unsigned int c,const Point<2> &p)
      {
        if (c==1 && (p[0]==0. || p[0]==2. || p[1]==0. || p[1]==1.))
          prescribe(i,0.);
        if (c==0 && p.distance(Point<2>(1.,1.))<1.e-10)
          prescribe(i,.0002*time/.005);
      });
    }

    void check_attempt(const SimulatorAccess<2> &sim)
    {
      const auto &manager=sim.get_boundary_velocity_manager();
      const double endpoint=sim.get_time(), h=sim.get_timestep()/2., midpoint=endpoint-h;
      const auto left=sim.get_geometry_model().translate_symbolic_boundary_name_to_id("left");
      const Point<2> p(0.,.25);
      const auto expected=[&](const double time)
      {
        // One parsed depth-based ramp (depth = .75 m here) plus one external model.
        return ((1.+.75)/1024.)*(time/.005)+1.e-4*(1.+time/.005);
      };
      const auto check=[&](const Tensor<1,2> &v,const double t)
      {
        AssertThrow(std::abs(v[0]-expected(t))<2.e-14 && v[1]==0.,ExcMessage("Wrong explicit/ordinary wall clock, depth, sum, units or component mask."));
      };
      const auto at_midpoint=manager.stage_time_boundary_velocity(midpoint);
      const auto at_quarter=manager.stage_time_boundary_velocity(midpoint-h/2.);
      check(manager.boundary_velocity(left,p),endpoint);
      check(at_midpoint(left,p),midpoint);
      check(manager.boundary_velocity(left,p),endpoint);
      check(at_quarter(left,p),midpoint-h/2.);
      check(at_midpoint(left,p),midpoint);
      check(manager.boundary_velocity(left,p),endpoint);
      const auto &material=dynamic_cast<const MaterialModel::PhaseFieldFault<2>&>(sim.get_material_model()).strip_history();
      GrowingFault::FaultStageSystem system(sim,material,sim.get_solution());
      const auto &ordinary=sim.get_current_constraints();
      unsigned int verified=0,wrong=0;
      const auto datum=system.nv;
      if (system.owned.is_element(datum))
        {
          wrong |= !system.fixed.count(datum) || std::abs(system.fixed.at(datum)*system.G-(100.+1000.*midpoint))>1.e-11;
          wrong |= !ordinary.is_constrained(datum) || std::abs(ordinary.get_inhomogeneity(datum)-(100.+1000.*endpoint))>1.e-11;
          ++verified;
        }
      visit_velocity_dofs(sim,[&](const Index i,const unsigned int c,const Point<2> &point)
      {
        if (c!=0 || !system.owned.is_element(i))
          return;
        const bool override=point.distance(Point<2>(1.,1.))<1.e-10;
        const bool first=point.distance(Point<2>(.75,.5))<1.e-10;
        const bool second=point.distance(Point<2>(1.25,.5))<1.e-10;
        if (!override && !first && !second)
          return;
        const auto selected=[&](const double time)
        {
          return override || ((time<.00375)==first);
        };
        const auto value=[&](const double time)
        {
          return (override?.0002:1./4096.)*time/.005;
        };
        wrong |= system.fixed.count(i)!=selected(midpoint) || ordinary.is_constrained(i)!=selected(endpoint);
        if (selected(midpoint) && system.fixed.count(i))
          wrong |= std::abs(system.fixed.at(i)-h*value(midpoint))>2.e-17;
        if (selected(endpoint) && ordinary.is_constrained(i))
          wrong |= std::abs(ordinary.get_inhomogeneity(i)-value(endpoint))>2.e-14;
        ++verified;
      });
      AssertThrow(Utilities::MPI::sum(verified,system.comm)==4 && Utilities::MPI::max(wrong,system.comm)==0,
                  ExcMessage("Wrong stage wall override, moving interior actuator, pressure datum or ordinary endpoint."));
      sim.get_pcout()<<"   Stage prescription check: parent "<<material.history().time<<", endpoint "<<endpoint
                     <<", midpoint "<<midpoint<<", active interior x "<<(midpoint<.00375?.75:1.25)
                     <<", datum "<<100.+1000.*midpoint<<" Pa."<<std::endl;
    }

    void check_published(const SimulatorAccess<2> &sim)
    {
      const double midpoint=sim.get_time()-sim.get_timestep()/2.;
      const auto &solution=sim.get_solution();
      const auto datum=sim.introspection().system_dofs_per_block[0];
      unsigned int checked=0,wrong=0;
      if (solution.locally_owned_elements().is_element(datum))
        {
          wrong |= std::abs(solution[datum]-(100.+1000.*midpoint))>1.e-10;
          ++checked;
        }
      visit_velocity_dofs(sim,[&](const Index i,const unsigned int c,const Point<2> &p)
      {
        if (c!=0 || !solution.locally_owned_elements().is_element(i))
          return;
        const bool override=p.distance(Point<2>(1.,1.))<1.e-10;
        const bool actuator=p.distance(Point<2>(midpoint<.00375?.75:1.25,.5))<1.e-10;
        if (override || actuator)
          {
            wrong |= std::abs(solution[i]-(override?.0002:1./4096.)*midpoint/.005)>1.e-13;
            ++checked;
          }
      });
      const auto comm=sim.get_mpi_communicator();
      AssertThrow(Utilities::MPI::sum(checked,comm)==3 && Utilities::MPI::max(wrong,comm)==0,
                  ExcMessage("The published midpoint wall, internal actuator or pressure datum differs from its physical value."));
    }
  }

  template <int dim>
  class StageConstraintsCheck : public Interface<dim>, public SimulatorAccess<dim>
  {
    public:
      void initialize() override
      {
        if constexpr (dim==2)
          {
            this->get_signals().post_constraints_creation_at_time.connect(&set_test_prescriptions);
            this->get_signals().post_advection_solver.connect([this](const SimulatorAccess<2> &sim,const bool temperature,
                                                                     const unsigned int field,const SolverControl &)
            {
              if (!temperature && this->get_timestep_number()>0 && field==sim.introspection().compositional_index_for_name("stress_xx"))
                check_attempt(sim);
            });
          }
      }
      std::pair<std::string,std::string> execute(TableHandler &) override
      {
        if constexpr (dim==2)
          if (this->get_timestep_number()>0)
            check_published(*this);
        return {};
      }
  };
  ASPECT_REGISTER_POSTPROCESSOR(StageConstraintsCheck,"midpoint stage prescriptions","Check prescribed midpoint and ordinary endpoint data on each attempt.")

  /** A legacy hook which changes an endpoint datum. The stage cannot
   * recover this prescription or its time from the closed constraint. */
  template <int dim>
  class EndpointDatumCheck : public Interface<dim>, public SimulatorAccess<dim>
  {
    public:
      void initialize() override
      {
        this->get_signals().post_constraints_creation.connect([](const SimulatorAccess<dim> &sim,
                                                                 AffineConstraints<double> &constraints)
        {
          const auto row=sim.introspection().system_dofs_per_block[0];
          if (constraints.can_store_line(row))
            {
              constraints.add_line(row);
              constraints.set_inhomogeneity(row,100.+1000.*sim.get_time());
            }
        });
      }
      std::pair<std::string,std::string> execute(TableHandler &) override
      {
        return {};
      }
  };
  ASPECT_REGISTER_POSTPROCESSOR(EndpointDatumCheck,"test endpoint datum","Exercise a legacy hook which sets an endpoint pressure datum.")

  template <int dim>
  class SphericalStageWallCheck : public Interface<dim>, public SimulatorAccess<dim>
  {
    public:
      std::pair<std::string,std::string> execute(TableHandler &) override
      {
        if constexpr (dim==2)
          {
            const auto &manager=this->get_boundary_velocity_manager();
            const auto outer=this->get_geometry_model().translate_symbolic_boundary_name_to_id("outer");
            const Point<2> p(.6*6336000.,.8*6336000.);
            const double phi=std::atan2(.8,.6);
            const auto check=[&](const Tensor<1,2> &v,const double years)
            {
              const double vr=std::sin(4.*phi), vt=std::sin(2.*phi)+years;
              AssertThrow(std::abs(v[0]*year_in_seconds-(.6*vr-.8*vt))<2.e-14 &&
                          std::abs(v[1]*year_in_seconds-(.8*vr+.6*vt))<2.e-14,
                          ExcMessage("Spherical stage coordinates, basis or year conversion differs from the Cartesian reference."));
            };
            check(manager.boundary_velocity(outer,p),this->get_time()/year_in_seconds);
            for (const double years :
            {
              2.,.25,2.
            })
            {
              check(manager.stage_time_boundary_velocity(years*year_in_seconds)(outer,p),years);
              check(manager.boundary_velocity(outer,p),this->get_time()/year_in_seconds);
            }
            this->get_pcout()<<"   Spherical wall clock and vector basis verified."<<std::endl;
          }
        return {};
      }
  };
  ASPECT_REGISTER_POSTPROCESSOR(SphericalStageWallCheck,"test spherical stage wall","Check explicit-time spherical vector components in an ordinary Stokes case.")
}
