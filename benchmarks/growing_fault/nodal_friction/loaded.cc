/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#include <aspect/material_model/phase_field_fault.h>
#include <aspect/material_model/phase_field_fault/prescribed_cohesive_curve.h>
#include <aspect/simulator/solver/phase_field_fault_assembly.h>
#include <aspect/simulator_signals.h>
#include <aspect/material_model/rheology/curve_rate_state.h>
#include <deal.II/base/quadrature_lib.h>
#include <fstream>

namespace aspect::MaterialModel
{
  namespace
  {
    /** Stateless nonlinear control. With rates in m/s the odd polynomial
     * gives traction in Pa. Three Gauss points integrate N R exactly. */
    class CubicResistance final : public Rheology::FaultResistance
    {
      public:
        std::string name() const override
        {
          return "cubic pilot resistance";
        }
        std::vector<double> parameters() const override
        {
          return {linear, cubic};
        }
        void initialize(const unsigned int vertices) override
        {
          const QGauss<1> line(3);
          stations.clear();
          for (unsigned int i=0; i+1<vertices; ++i)
            for (unsigned int q=0; q<line.size(); ++q)
              stations.push_back({{i, line.point(q)[0]}, line.weight(q)});
        }
        const std::vector<CurveStation> &curve_stations() const override
        {
          return stations;
        }
        Rheology::FaultTraction at_signed_rate(unsigned int, double rate, double, double) const override
        {
          return response(rate);
        }
        Rheology::FaultTraction at_speed(unsigned int, double, double speed, double) const override
        {
          return response(speed);
        }
      private:
        static constexpr double linear = 3.e4, cubic = 1.e6;
        static Rheology::FaultTraction response(const double rate)
        {
          const double nonlinear_impedance = cubic*rate*rate;
          return {rate *(linear + nonlinear_impedance), linear + 3.*nonlinear_impedance, 0.};
        }
        std::vector<CurveStation> stations;
    };

    std::unique_ptr<Rheology::FaultResistance> create_cubic(const ParameterHandler &, Rheology::FaultResistance::Route)
    {
      return std::make_unique<CubicResistance>();
    }

    const auto registered_cubic =
    (Rheology::FaultResistance::register_law("cubic pilot resistance", [](ParameterHandler &) {}, create_cubic), true);
  }

  template <int dim>
  class LoadedNodalFault : public PhaseFieldFault<dim>, public GrowingFault::PrescribedCohesiveCurve
  {
    public:
      static void declare_parameters(ParameterHandler &prm)
      {
        prm.enter_subsection("Nodal pilot");
        prm.declare_entry("Write projection samples","false",Patterns::Bool(),
                          "Export the unprojected Maxwell tensor in Pa at each material point.");
        prm.declare_entry("Smooth profile","false",Patterns::Bool(),
                          "Use compact C3 bumps for the midpoint timing check.");
        prm.declare_entry("Finite slip spline","false",Patterns::Bool(),
                          "Use the compact quadratic splines for the finite-slip 45 degree benchmark.");
        prm.declare_entry("Translation velocity","0",Patterns::Double(),"Horizontal velocity in m/s.");
        prm.declare_entry("Start from recovered midpoint","false",Patterns::Bool(),
                          "Initialize the independent outgoing transport control with exact recovered histories.");
        prm.declare_entry("Slip amplitude","4",Patterns::Double(),"Initial signed loading amplitude in inverse seconds.");
        prm.declare_entry("Initial conjugate","0,0,0,0",Patterns::List(Patterns::Double(),4,4),
                          "Four independent material-frame tractions in Pa used only to manufacture initial strain.");
        prm.leave_subsection();
      }
      void parse_parameters(ParameterHandler &prm) override
      {
        this->parse_fault_parameters(prm,true);
        const auto &law=this->cohesive_history().friction();
        rsf=dynamic_cast<const Rheology::CurveRateState *>(&law);
        prm.enter_subsection("Nodal pilot");
        write_projection_samples=prm.get_bool("Write projection samples");
        smooth=prm.get_bool("Smooth profile");
        finite_slip=prm.get_bool("Finite slip spline");
        velocity=prm.get_double("Translation velocity");
        recovered_source=prm.get_bool("Start from recovered midpoint");
        amplitude=prm.get_double("Slip amplitude");
        initial_force=Utilities::string_to_double(Utilities::split_string_list(prm.get("Initial conjugate")));
        prm.leave_subsection();
      }
      MaterialFaultTrace<2> curve_at(const double time) const override
      {
        const double c=std::sqrt(.5);
        std::vector<Point<2>> vertices;
        for (const double s :
        {
          0.,.20,.50,.80
        })
        vertices.emplace_back(.613+(time+(recovered_source ? .5*this->get_parameters().maximum_first_time_step : 0.))*velocity+c*s,.197+c*s);
        MaterialFaultTrace<2> curve;
        curve.initialize(Point<2>(),Point<2>(2.,1.),vertices,0.,.105,true);
        return curve;
      }
      void stage_curve_endpoint(const Vector<double>          &rates,
                                const std::vector<Point<2>>   &stations,
                                const GrowingFault::History   &endpoint) const override
      {
        trial=rates;
        midpoint=stations;
        if (rsf) parent_age=rsf->ages_in_seconds();
        raw=endpoint.cells;
      }

      void initialize() override
      {
        if constexpr (dim==2)
          {
            // Publish diagnostics only when ASPECT accepts this candidate.
            PhaseFieldFault<dim>::initialize();
            this->get_signals().post_accept_timestep.connect([this](LinearAlgebra::BlockVector &solution)
            {
              const auto step=this->get_timestep_number();
              const auto &material=this->cohesive_history();
              const auto &law = material.friction();
              if (law.linear_impedance())
                AssertThrow(law.state().empty() && law.ages_in_seconds().empty(), ExcMessage("The pilot dashpot must be stateless."));
              const auto &intro=this->introspection();
              const auto &system=this->get_fe();
              if (step==0)
                {
                  auto &history=const_cast<GrowingFault::History &>(material.history());
                  LinearAlgebra::Vector u(intro.index_sets.system_partitioning[0],this->get_mpi_communicator());
                  std::vector<types::global_dof_index> ids(system.n_dofs_per_cell());
                  GrowingFault::Stress plane;
                  plane[0][0]=-.5;
                  plane[1][1]=.5;
                  const std::array<double,4> knots= {{0.,.20,.50,.80}};
                  const double h=.5*this->get_parameters().maximum_first_time_step;
                  const double B=1./(1.+h*1.e6/(smooth ? 1.e28 : 1.e8));
                  for (const auto &cell:this->get_dof_handler().active_cell_iterators())
                    if (cell->is_locally_owned())
                      {
                        cell->get_dof_indices(ids);
                        for (unsigned int i=0; i<ids.size(); ++i)
                          if (system.system_to_component_index(i).first==intro.component_indices.velocities[0] &&
                              u.locally_owned_elements().is_element(ids[i])) u[ids[i]]=velocity;
                        const auto &rule=material.native_quadrature(cell->id());
                        FEValues<2> fe(this->get_mapping(),system,rule,update_values|update_quadrature_points);
                        fe.reinit(cell);
                        std::vector<double> phi(rule.size());
                        fe[intro.extractors.compositional_fields[material.phase_field()]].get_function_values(solution,phi);
                        for (unsigned int q=0; q<rule.size(); ++q)
                          {
                            auto x=fe.quadrature_point(q);
                            if (recovered_source) x[0]-=h*velocity;
                            const auto hat=[&](const double cx,const double cy)
                            {
                              if (finite_slip)
                                {
                                  const auto spline=[](const double distance)
                                  {
                                    const double z=std::abs(distance);
                                    return z<=.5 ? 1.-4.*z*z/3. : (2./3.)*std::pow(std::max(0.,1.5-z),2);
                                  };
                                  return spline(16.*(x[0]-cx))*spline(32.*(x[1]-cy));
                                }
                              if (smooth)
                                {
                                  const double dx=16.*(x[0]-cx), dy=16.*(x[1]-cy);
                                  return std::pow(std::max(0.,1.-dx*dx)*std::max(0.,1.-dy*dy),4);
                                }
                              return std::max(0.,1.-16.*std::abs(x[0]-cx))*std::max(0.,1.-16.*std::abs(x[1]-cy));
                            };
                            const double r=amplitude*(finite_slip ? hat(.78125,.359375)-.65*hat(1.0625,.640625) :
                                                      hat(.8125,.375)-.65*hat(1.0625,.625));
                            const double s=(x[0]-.613+x[1]-.197)/std::sqrt(2.);
                            const unsigned int j=s<knots[1] ? 0 : s<knots[2] ? 1 : 2;
                            const double xi=std::clamp((s-knots[j])/(knots[j+1]-knots[j]),0.,1.);
                            const double f=initial_force[j]+xi*(initial_force[j+1]-initial_force[j]);
                            const double C=PhaseField::excess_compliance(GrowingFault::physical_phase(phi[q]),material.maxwell().m);
                            const double stage_stress=std::copysign(2500.,amplitude)+(smooth ? 1200.*(x[0]+x[1]-1.5) : 0.);
                            const double a=C*(stage_stress-f)/(1.e6*B)-h*r;
                            history.cells.at(cell->id())[q].cohesive_strain=(recovered_source ? (2.*B-1.)*a+2.*B*h*r : a)*plane;
                          }
                      }
                  u.compress(VectorOperation::insert);
                  solution.block(0)=u;
                }
              else
                {
                  const auto &accepted=material.history();
                  const auto rank=Utilities::MPI::this_mpi_process(this->get_mpi_communicator());
                  std::ofstream file(this->get_output_directory()+"returned-"+std::to_string(step)+"-"+std::to_string(rank)+".csv");
                  const auto plane=this->plane(curve_at(this->get_time()-.5*this->get_timestep()));
                  file<<"cell,q,returned_tau,returned_a,signed_shear\n"<<std::setprecision(17);
                  for (const auto &[id,points]:raw)
                    for (unsigned int q=0; q<points.size(); ++q)
                      file<<id<<','<<q<<','<<points[q].stress *plane<<','<<2.*(points[q].cohesive_strain*plane)<<','<<points[q].signed_shear<<'\n';
                  if (write_projection_samples)
                    {
                      std::ofstream samples(this->get_output_directory()+"projection-"+std::to_string(step)+"-"+std::to_string(rank)+".csv");
                      samples << "cell,q,xx,yy,xy,zz\n" << std::setprecision(17);
                      for (const auto &[id,points] : raw)
                        for (unsigned int q=0; q<points.size(); ++q)
                          {
                            const auto &stress = points[q].stress;
                            samples << id << ',' << q << ',' << stress[0][0] << ',' << stress[1][1]
                                    << ',' << stress[0][1] << ',' << stress[2][2] << '\n';
                          }
                    }
                  raw.clear();
                  const auto end=curve_at(this->get_time());
                  if (Utilities::MPI::this_mpi_process(this->get_mpi_communicator())==0)
                    {
                      if (rsf)
                        {
                          std::ofstream ages(this->get_output_directory()+"ages-"+std::to_string(step)+".csv");
                          ages<<"element,xi,weight,pressure,rate,parent,midpoint,endpoint,traction,slope\n"<<std::setprecision(17);
                          for (unsigned int i=0; i<parent_age.size(); ++i)
                            {
                              const auto &station=rsf->curve_stations()[i];
                              const double v=station.interpolate(trial), h=.5*this->get_timestep(), p=material.curve_compression();
                              const auto response=rsf->response(v,parent_age[i],h,p);
                              ages<<station.first_vertex<<','<<station.xi<<','<<station.weight<<','<<p<<','<<v<<','<<parent_age[i]<<','
                                  <<rsf->predict_age(v,parent_age[i],h)<<','<<rsf->ages_in_seconds()[i]<<','
                                  <<response.traction<<','<<response.speed_derivative<<'\n';
                            }
                        }
                      std::ofstream out(this->get_output_directory()+"nodes-"+std::to_string(step)+".csv");
                      out << "id,xm,ym,x1,y1,V,f,slip\n" << std::setprecision(17);
                      for (unsigned int i=0; i<trial.size(); ++i)
                        out<<i<<','<<midpoint[i][0]<<','<<midpoint[i][1]<<','
                           <<end.labels()[i].position[0]<<','<<end.labels()[i].position[1]<<','
                           <<trial[i]<<','<<accepted.vertex_tractions[i]<<','<<accepted.vertex_slip[i]<<'\n';
                    }
                }
            });
            this->get_signals().post_advection_solver.connect([this](const SimulatorAccess<2> &sim,
                                                                     const bool temperature, const unsigned int field,
                                                                     const SolverControl &)
            {
              if (!temperature && field==sim.introspection().compositional_index_for_name("stress_xx") && this->get_timestep_number()==1)
                audit(sim);
            });
          }
      }

    private:
      // At the unperturbed trial use the same physical assembly as Newton.
      // The manufactured continuum solution is rigid velocity and constant
      // midpoint stress. This test records its local and global discrete defects.
      void audit(const SimulatorAccess<2> &sim) const
      {
        using System=GrowingFault::CohesiveFaultSystem;
        const auto &material=dynamic_cast<const PhaseFieldFault<2> &>(sim.get_material_model()).cohesive_history();
        System op(sim,material,sim.get_solution());
        const auto &fields=op.initial_fields;
        const auto base=op.assemble(fields,System::EvaluationMode::linearization);
        const auto recovered=op.assemble(fields,System::EvaluationMode::endpoint_recovery);
        const unsigned int rank=Utilities::MPI::this_mpi_process(op.comm);
        std::ofstream out(sim.get_output_directory()+"trial-"+std::to_string(rank)+".csv");
        out<<"cell,q,x,y,area,phi,parent_tau,parent_a,rate,returned_tau,returned_a";
        if (finite_slip) out<<",node_left,xi";
        out<<'\n'<<std::setprecision(17);
        const auto midpoint_curve=curve_at(sim.get_time()-op.h);
        const auto plane=this->plane(midpoint_curve);
        for (const auto &[id,cell]:op.cells)
          for (unsigned int q=0; q<cell.points.size(); ++q)
            {
              const auto &p=cell.points[q];
              const auto &old=this->cohesive_history().transported_parent(id)[q];
              const auto &end=recovered.trial_history.cells.at(id)[q];
              out << id<<','<<q<<','<<p.position[0]<<','<<p.position[1]<<','<<p.area<<','<<p.incoming_phase<<','<<old.stress *plane<<','
                  <<2.*(old.cohesive_strain*plane)<<','<<(end.signed_shear-old.signed_shear)/(2.*op.h)<<','
                  <<end.stress *plane<<','<<2.*(end.cohesive_strain*plane);
              if (finite_slip)
                {
                  const auto foot=midpoint_curve.project(p.position);
                  out<<','<<(foot.active ? static_cast<int>(foot.first_vertex) : -1)<<','<<foot.xi;
                }
              out<<'\n';
            }

        // Original physical x-momentum bubble row in the cell cut by node 1.
        // The assembled residual includes pressure, both Maxwell terms and the
        // complete nonlocal response. The cell bubble has no face trace.
        const auto knot=curve_at(sim.get_time()-op.h).labels()[1].position;
        for (const auto &cell:sim.get_dof_handler().active_cell_iterators())
          if (cell->is_locally_owned() && cell->bounding_box().point_inside(knot))
            {
              const auto &fe=sim.get_fe();
              std::vector<types::global_dof_index> ids(fe.n_dofs_per_cell());
              cell->get_dof_indices(ids);
              const auto component=sim.introspection().component_indices.velocities[0];
              const auto &element=fe.base_element(fe.component_to_base_index(component).first);
              for (unsigned int j=0; j<element.n_dofs_per_cell(); ++j)
                if (element.unit_support_point(j)==Point<2>(.5,.5))
                  {
                    const auto row=ids[fe.component_to_system_index(component,j)];
                    std::ofstream file(sim.get_output_directory()+"knot-momentum.csv");
                    file<<"cell,row,x0,y0,dx,dy,residual_Pa_m\n"<<std::setprecision(17)
                        <<cell->id()<<','<<row<<','<<cell->vertex(0)[0]<<','<<cell->vertex(0)[1]<<','
                        <<cell->vertex(3)[0]-cell->vertex(0)[0]<<','<<cell->vertex(3)[1]-cell->vertex(0)[1]<<','
                        <<op.G *base.residual[row]<<'\n';
                  }
            }

        auto direction=op.midpoint_vector(),action=op.midpoint_vector();
        auto band=op.midpoint_vector();
        const auto &law = material.friction();
        const bool nonlinear = !law.linear_impedance();
        if (nonlinear)
          {
            for (const auto &[id,cell] : op.cells)
              if (std::any_of(cell.points.begin(),cell.points.end(),[](const auto &p)
              {
                return p.incoming_phase>1.e-6;
              }))
            for (const auto row : cell.indices)
              if (row<op.nv) band[row]+=1.;
            op.finish_assembly(band);
          }
        for (const auto i:op.owned)
          if (i<op.nv && !op.fixed.count(i) && (!nonlinear || band[i]>0.)) direction[i]=1.e-4*std::cos(.3+i);
        direction.update_ghost_values();
        std::vector<double> df(op.friction_dofs);
        for (const auto &[ij,a]:base.jacobian)
          if (ij.first>=op.n) df[ij.first-op.n]-=a*direction[ij.second];
        Utilities::MPI::sum(df,op.comm,df);
        for (const auto &[ij,a]:base.jacobian)
          if (ij.first<op.n)
            action[ij.first]+=a*(ij.second>=op.n?df[ij.second-op.n]:direction[ij.second]);
        op.finish_assembly(action);
        const std::vector<double> sweep = nonlinear ? std::vector<double> {.01,.001,.0001,.00001,.000001} :
                                          std::vector<double> {.01,.001};
        unsigned int resolved=0;
        for (const double eps : sweep)
          {
            auto plus=fields,minus=fields;
            for (const auto i:op.owned)
              {
                plus[i]+=eps*direction[i];
                minus[i]-=eps*direction[i];
              }
            plus.update_ghost_values();
            minus.update_ghost_values();
            const auto rp=op.assemble(plus,System::EvaluationMode::residual);
            const auto rm=op.assemble(minus,System::EvaluationMode::residual);
            double error=0.,scale=0.;
            for (const auto i:op.owned)
              if (i<op.nv && !op.fixed.count(i))
                {
                  error+=std::pow((rp.residual[i]-rm.residual[i])/(2.*eps)-action[i],2);
                  scale+=action[i]*action[i];
                }
            const double relative=std::sqrt(Utilities::MPI::sum(error,op.comm)/Utilities::MPI::sum(scale,op.comm));
            sim.get_pcout()<<"Nodal momentum tangent, epsilon "<<eps<<", relative error "<<relative<<std::endl;
            if (relative<1.e-7) ++resolved;
            if (!nonlinear) AssertThrow(relative<1.e-7,ExcMessage("Condensed nodal momentum tangent mismatch."));
          }
        AssertThrow(resolved>=2,ExcMessage("Condensed nodal momentum tangent mismatch."));
        if (nonlinear && rank==0)
          {
            const auto &v=recovered.nodal_rates;
            Vector<double> dv(v.size()), Q, Qp, Qm, action(v.size());
            FullMatrix<double> H;
            const auto curve=curve_at(sim.get_time()-op.h);
            for (unsigned int i=0; i<4; ++i) dv[i]=.05*std::array<double,4> {{.37,-.62,.41,.55}} [i];
            const auto integrate=[&](const auto &velocity,auto &load)
            {
              GrowingFault::NodalCohesiveTransfer::integrate_resistance(curve, law, velocity, op.h, material.curve_compression(), load, H);
            };
            integrate(v,Q);
            H.vmult(action,dv);
            std::ofstream file(sim.get_output_directory()+"curve-tangent.csv");
            file<<"epsilon,relative_error\n"<<std::setprecision(17);
            for (const auto eps:sweep)
              {
                auto vp=v,vm=v;
                vp.add(eps,dv);
                vm.add(-eps,dv);
                integrate(vp,Qp);
                integrate(vm,Qm);
                Qp-=Qm;
                Qp*=.5/eps;
                Qp-=action;
                file<<eps<<','<<Qp.l2_norm()/action.l2_norm()<<'\n';
              }
          }
      }
      const Rheology::CurveRateState *rsf=nullptr;
      mutable std::vector<double> parent_age;
      bool write_projection_samples=false;
      bool recovered_source=false, smooth=false, finite_slip=false;
      double velocity=0.,amplitude=0.;
      std::vector<double> initial_force;
      mutable std::vector<Point<2>> midpoint;
      mutable Vector<double> trial;
      mutable std::map<CellId,std::vector<GrowingFault::PointHistory>> raw;
  };
  ASPECT_REGISTER_MATERIAL_MODEL(LoadedNodalFault,"loaded nodal cohesive fault","Manufactured translating straight cohesive fault.")
}

#include <aspect/time_stepping/interface.h>
namespace aspect::TimeStepping
{
  template <int dim>
  class RepeatNodalStep : public Interface<dim>, public SimulatorAccess<dim>
  {
    public:
      double execute() override
      {
        return .01;
      }
      std::pair<Reaction,double> determine_reaction(const TimeStepInfo &) override
      {
        // Observe the same parent and completed rates as the controller
        // before any accepted state is published, including the discarded trial.
        const auto &material = Plugins::get_plugin_as_type<const MaterialModel::PhaseFieldFault<dim>>(this->get_material_model());
        const auto rates = material.timestep_rates();
        const auto &ages = rates.law.ages_in_seconds();
        if (!ages.empty() && !rates.completed.empty() && Utilities::MPI::this_mpi_process(this->get_mpi_communicator()) == 0)
          {
            AssertThrow(ages.size() == rates.parent.size() && ages.size() == rates.completed.size(), ExcInternalError());
            std::ofstream out(this->get_output_directory() + "rate-predictions.txt", std::ios::app);
            out << std::setprecision(17);
            for (unsigned int i=0; i<ages.size(); ++i)
              out << this->get_timestep_number() << ' ' << i << ' ' << rates.parent[i] << ' ' << rates.completed[i] << ' ' << ages[i] << '\n';
          }

        if (this->get_timestep_number()==1 && !repeated)
          {
            repeated=true;
            return {Reaction::repeat_step,this->get_timestep()};
          }
        return {Reaction::advance,std::numeric_limits<double>::max()};
      }
    private:
      bool repeated=false;
  };
  ASPECT_REGISTER_TIME_STEPPING_MODEL(RepeatNodalStep,"repeat nodal step","Discard the first solved trial and repeat at identical duration.")
}
