/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#include <aspect/material_model/phase_field_fault.h>
#include <aspect/postprocess/interface.h>
#include <aspect/simulator/solver/phase_field_fault_assembly.h>
#include <aspect/simulator_signals.h>
#include <deal.II/fe/fe_values.h>

namespace aspect::Postprocess
{
  namespace
  {
    using System = GrowingFault::FaultStageSystem;
    using Index = System::Index;
    using Interpolation = std::map<Index,std::map<Index,double>>;

    // Recover the physical Q2/Q1 trace by evaluating the coarse face's own
    // shape polynomials at the fine nodes. Use no production constraint weights.
    Interpolation coarse_traces(const System &op, unsigned int &remote_faces)
    {
      const auto &sim=op.sim;
      const auto &fe=sim.get_fe();
      Interpolation result;
      std::vector<Index> fine_ids(fe.n_dofs_per_cell()), coarse_ids(fine_ids);
      for (const auto &cell:sim.get_dof_handler().active_cell_iterators())
        if (cell->is_locally_owned())
          for (const auto face:cell->face_indices())
            if (!cell->at_boundary(face) && cell->neighbor_is_coarser(face))
              {
                const auto coarse=cell->neighbor(face);
                cell->get_dof_indices(fine_ids);
                coarse->get_dof_indices(coarse_ids);
                remote_faces += coarse->subdomain_id()!=cell->subdomain_id();
                for (unsigned int j=0; j<fine_ids.size(); ++j)
                  {
                    if (fine_ids[j]>=op.phase_begin || !fe.has_support_on_face(j,face) ||
                        std::find(coarse_ids.begin(),coarse_ids.end(),fine_ids[j])!=coarse_ids.end())
                      continue;
                    const auto loc=fe.system_to_base_index(j);
                    const auto fine_point=fe.base_element(loc.first.first).unit_support_point(loc.second);
                    const auto point=sim.get_mapping().transform_unit_to_real_cell(cell,fine_point);
                    const auto coarse_point=sim.get_mapping().transform_real_to_unit_cell(coarse,point);
                    const auto component=fe.system_to_component_index(j).first;
                    auto &weights=result[fine_ids[j]];
                    for (unsigned int k=0; k<coarse_ids.size(); ++k)
                      if (fe.system_to_component_index(k).first==component)
                        {
                          const double w=fe.shape_value_component(k,coarse_point,component);
                          if (std::abs(w)>1.e-12)
                            weights[coarse_ids[k]]=w;
                        }
                  }
              }
      Interpolation all;
      for (const auto &part:Utilities::MPI::all_gather(op.comm,result))
        all.insert(part.begin(),part.end());
      return all;
    }

    // Pair independent coarse test rows with the native fine-cell loads.
    // At every quadrature point, compare P^T applied to the uncondensed
    // shape gradients and pressures with the cache consumed on BOTH sides
    // of the physical Jacobian, including both of its strip borders.
    double transpose_error(const System &op, const Interpolation &lines)
    {
      const auto &sim=op.sim;
      const auto &fe=sim.get_fe();
      const auto &intro=sim.introspection();
      std::vector<Index> ids(fe.n_dofs_per_cell());
      double error=0.;
      for (const auto &cell:sim.get_dof_handler().active_cell_iterators())
        if (cell->is_locally_owned())
          {
            cell->get_dof_indices(ids);
            if (std::none_of(ids.begin(),ids.end(),[&](const Index i)
            {
              return lines.count(i);
              }))
            continue;
            const auto &cached=op.cells.at(cell->id());
            const auto &quad=op.material.sections().cells.at(cell->id()).quadrature;
            FEValues<2> values(sim.get_mapping(),fe,quad,update_values|update_gradients);
            values.reinit(cell);
            for (unsigned int q=0; q<quad.size(); ++q)
              {
                std::map<Index,System::Shape> raw;
                for (unsigned int j=0; j<ids.size(); ++j)
                  if (ids[j]<op.phase_begin)
                    {
                      const auto grad=values[intro.extractors.velocities].symmetric_gradient(j,q);
                      GrowingFault::Stress tensor;
                      tensor[0][0]=grad[0][0];
                      tensor[1][1]=grad[1][1];
                      tensor[0][1]=grad[0][1];
                      const auto scatter=[&](const Index i,const double weight)
                      {
                        auto &test=raw[i];
                        test.strain+=weight*deviator(tensor);
                        test.div+=weight*trace(grad);
                        test.pressure+=weight*values[intro.extractors.pressure].value(j,q);
                      };
                      const auto line=lines.find(ids[j]);
                      if (line==lines.end()) scatter(ids[j],1.);
                      else for (const auto &[master,weight]:line->second) scatter(master,weight);
                    }
                for (unsigned int j=0; j<cached.indices.size(); ++j)
                  if (cached.indices[j]<op.phase_begin)
                    {
                      const auto &expected=raw[cached.indices[j]];
                      const auto &test=cached.points[q].shapes[j];
                      error=std::max({error,(test.strain-expected.strain).norm(),std::abs(test.div-expected.div),
                                      std::abs(test.pressure-expected.pressure)
                                     });
                      raw.erase(cached.indices[j]);
                    }
                for (const auto &[i,test]:raw)
                  error=std::max({error,test.strain.norm(),std::abs(test.div),std::abs(test.pressure)});
              }
          }
      return Utilities::MPI::max(error,op.comm);
    }

    struct PhysicalFields
    {
      Tensor<1,2> u;  // m/s
      double p, div;  // Pa, 1/s
    };

    // Both fields are exactly representable on the coarse and fine cells.
    // The direction vanishes on the walls, leaving the nonzero trial lift fixed.
    std::array<PhysicalFields,2> manufactured_fields(const Point<2> &point)
    {
      const double x=point[0], y=point[1];
      const double bubble=x*(2.-x)*y*(1.-y);
      const double dx=2.*(1.-x)*y*(1.-y), dy=x*(2.-x)*(1.-2.*y);
      return {{
          {Tensor<1,2>({.002+.001*y+.004*bubble,.001*x}), .6*x-.3*y+.1*x*y, .004*dx},
          {Tensor<1,2>({.003*bubble,.002*bubble}), .17*x+.09*y, .003*dx+.002*dy}
        }
      };
    }

    void check_pressure_coupling(const SimulatorAccess<2> &sim)
    {
      const auto &material=dynamic_cast<const MaterialModel::PhaseFieldFault<2>&>(sim.get_material_model()).strip_history();
      System op(sim,material,sim.get_solution());
      op.freeze_direction_neighborhood();
      unsigned int remote_faces=0;
      const auto lines=coarse_traces(op,remote_faces);
      remote_faces=Utilities::MPI::sum(remote_faces,op.comm);
      const auto pressure_slaves=std::count_if(lines.begin(),lines.end(),[&](const auto &line)
      {
        return line.first>=op.nv;
      });
      AssertThrow(pressure_slaves>0 && static_cast<unsigned int>(pressure_slaves)<lines.size() &&
                  (Utilities::MPI::n_mpi_processes(op.comm)==1 || remote_faces>0),
                  ExcMessage("Expected Q2/Q1 hanging rows and an off-rank coarse face on the partitioned patch."));

      const auto &fe=sim.get_fe();
      const auto &intro=sim.introspection();
      std::vector<Index> ids(fe.n_dofs_per_cell());
      std::map<Index,std::pair<unsigned int,Point<2>>> nodes;
      for (const auto &cell:sim.get_dof_handler().active_cell_iterators())
        if (cell->is_locally_owned())
          {
            cell->get_dof_indices(ids);
            for (const auto &entry:intro.stokes_dof_info)
              {
                const auto j=entry.local_dof_index;
                if (op.owned.is_element(ids[j]))
                  nodes[ids[j]]= {fe.system_to_component_index(j).first,
                                  sim.get_mapping().transform_unit_to_real_cell(cell,fe.unit_support_point(j))
                                 };
              }
          }

      // Subtract the manufactured pressure at the independent native gauge.
      // This works for either DoF ordering and keeps the stage datum at zero.
      std::vector<double> gauge(2);
      for (const auto &[i,node]:nodes)
        if (i>=op.nv && op.fixed.count(i))
          {
            const auto fields=manufactured_fields(node.second);
            gauge= {fields[0].p,fields[1].p};
            AssertThrow(op.fixed.at(i)==0.,ExcMessage("Expected the zero physical pressure datum."));
          }
      Utilities::MPI::sum(gauge,op.comm,gauge);
      auto x=op.initial, direction=op.stage_vector(), wall=op.stage_vector();
      double lift=0.;
      for (const auto &[i,node]:nodes)
        if (!lines.count(i))
          {
            const auto fields=manufactured_fields(node.second);
            const unsigned int c=node.first;
            x[i]=i<op.nv?op.h*fields[0].u[c]:(fields[0].p-gauge[0])/op.G;
            direction[i]=i<op.nv?op.h*fields[1].u[c]:(fields[1].p-gauge[1])/op.G;
            if (i<op.nv && op.fixed.count(i))
              {
                AssertThrow(std::abs(op.fixed.at(i)-x[i])/op.h<2.e-12,ExcMessage("Wrong physical velocity lift."));
                wall[i]=x[i];
                lift=std::max(lift,std::abs(wall[i])/op.h);
              }
          }
      lift=Utilities::MPI::max(lift,op.comm);
      AssertThrow(lift>1.e-3,ExcMessage("Missing nonzero prescribed wall velocity."));
      op.distribute_hanging_values(x);
      // A correction in the condensed matrix contains independent columns only.
      direction.update_ghost_values();
      wall.update_ghost_values();
      auto zero_pressure=x;
      zero_pressure.block(1)=0.;
      zero_pressure.update_ghost_values();
      const auto residual=op.assemble_stage(x,System::EvaluationMode::residual);
      const auto unloaded=op.assemble_stage(zero_pressure,System::EvaluationMode::residual);
      const auto tangent=op.assemble_stage(x,System::EvaluationMode::linearization);
      auto action=op.stage_vector(), wall_action=op.stage_vector();
      // With prescribed adiabatic compression the strip borders have no pressure
      // columns or continuity rows. Isolate exactly the two off-diagonal blocks.
      for (const auto &[ij,a]:tangent.jacobian)
        if (ij.first<op.phase_begin && ij.second<op.phase_begin && (ij.first<op.nv)!=(ij.second<op.nv))
          {
            action[ij.first]+=a*direction[ij.second];
            if (ij.first>=op.nv)
              wall_action[ij.first]+=a*wall[ij.second];
          }
      op.finish_assembly(action);
      op.finish_assembly(wall_action);

      std::array<System::StageVector,2> reference = {{op.stage_vector(),op.stage_vector()}};
      auto slave_work=op.stage_vector();
      // Q4 on the whole Cartesian cell is exact for these polynomial physical
      // integrands. Only the measured rows use the material's cut quadrature.
      const QGauss<2> rule(4);
      FEValues<2> values(sim.get_mapping(),fe,rule,update_values|update_gradients|update_JxW_values|update_quadrature_points);
      for (const auto &cell:sim.get_dof_handler().active_cell_iterators())
        if (cell->is_locally_owned())
          {
            cell->get_dof_indices(ids);
            values.reinit(cell);
            for (unsigned int q=0; q<rule.size(); ++q)
              {
                const auto fields=manufactured_fields(values.quadrature_point(q));
                for (const auto &entry:intro.stokes_dof_info)
                  {
                    const auto j=entry.local_dof_index;
                    const auto row=ids[j];
                    const auto line=lines.find(row);
                    for (unsigned int k=0; k<fields.size(); ++k)
                      {
                        const double term=-values.JxW(q)*(row<op.nv?
                                                          values[intro.extractors.velocities].divergence(j,q)*(fields[k].p-gauge[k]):
                                                          values[intro.extractors.pressure].value(j,q)*fields[k].div);
                        if (line==lines.end())
                          reference[k][row]+=term;
                        else
                          for (const auto &[master,w]:line->second)
                            {
                              reference[k][master]+=w*term;
                              if (k==0) slave_work[master]+=w*term;
                            }
                      }
                  }
              }
          }
      for (auto &r:reference) op.finish_assembly(r);
      op.finish_assembly(slave_work);

      // Record physical errors separately for free momentum, wall reaction,
      // free continuity and pressure datum. Each derivative uses the same units.
      std::vector<double> errors(8),signals(8);
      std::vector<double> transpose_signal(2);
      double wall_signal=0.;
      for (const auto i:op.owned)
        if (i<op.phase_begin)
          {
            const bool pressure=i>=op.nv;
            if (pressure) wall_signal=std::max(wall_signal,std::abs(wall_action[i])/op.h);
            const unsigned int group = 2*pressure + op.fixed.count(i);
            const double scale = pressure ? 1./op.h : op.G;
            const double row = pressure ? residual.residual[i] : residual.residual[i]-unloaded.residual[i];
            const double measured[] = {scale*row, scale *action[i]};
            for (unsigned int k=0; k<2; ++k)
              {
                const double error=std::abs(measured[k]-reference[k][i]);
                errors[4*k+group]=std::isfinite(error)?std::max(errors[4*k+group],error):std::numeric_limits<double>::infinity();
                signals[4*k+group]=std::max(signals[4*k+group],std::abs(reference[k][i]));
              }
            transpose_signal[pressure]=std::max(transpose_signal[pressure],std::abs(slave_work[i]));
          }
      wall_signal=Utilities::MPI::max(wall_signal,op.comm);
      Utilities::MPI::max(errors,op.comm,errors);
      Utilities::MPI::max(signals,op.comm,signals);
      Utilities::MPI::max(transpose_signal,op.comm,transpose_signal);
      sim.get_pcout()<<"   Hanging pressure-velocity oracle: "<<lines.size()-pressure_slaves<<" Q2 and "<<pressure_slaves
                     <<" Q1 slaves, "<<remote_faces<<" off-rank faces, max wall lift "<<lift<<" m/s. "
                     <<"Omitting slave tests changes momentum/continuity by "<<transpose_signal[0]<<" Pa m / "
                     <<transpose_signal[1]<<" m^2/s; omitting the wall lift changes continuity by "<<wall_signal
                     <<" m^2/s. Max errors [free u, fixed u, free p, gauge p] R / Jd";
      for (const double e:errors) sim.get_pcout()<<' '<<e;
      sim.get_pcout()<<std::endl;
      AssertThrow(*std::max_element(errors.begin(),errors.end()) <= 2.e-11 &&
                  *std::min_element(signals.begin(),signals.end()) > 1.e-8 &&
                  *std::min_element(transpose_signal.begin(),transpose_signal.end()) > 1.e-8 && wall_signal > 1.e-8,
                  ExcMessage("Physical pressure coupling, prescribed reaction or hanging-master contribution failed."));
    }

    void check_hanging(const SimulatorAccess<2> &sim)
    {
      const auto &material=dynamic_cast<const MaterialModel::PhaseFieldFault<2>&>(sim.get_material_model()).strip_history();
      System op(sim,material,sim.get_solution());
      unsigned int remote_faces=0;
      const auto lines=coarse_traces(op,remote_faces);
      remote_faces=Utilities::MPI::sum(remote_faces,op.comm);
      AssertThrow(remote_faces>0,ExcMessage("The hanging fixture needs a coarse/fine face crossing MPI ownership."));
      op.freeze_direction_neighborhood();
      std::set<Index> masters;
      Index example=op.n;
      unsigned int q2=0,q2_coincident=0,q1=0,remote_masters=0;
      for (const auto &[slave,weights]:lines)
        {
          std::vector<double> actual;
          for (const auto &[master,w]:weights)
            {
              masters.insert(master);
              actual.push_back(w);
              remote_masters += op.owned.is_element(slave) && !op.owned.is_element(master);
              if (slave<op.nv && weights.size()==3 && op.owned.is_element(slave) && !op.owned.is_element(master))
                example=std::min(example,slave);
            }
          std::sort(actual.begin(),actual.end());
          // The fine Q2 vertex at the coarse edge midpoint has its own
          // global index. Its value is the single coarse midpoint DoF.
          if (slave<op.nv && actual.size()==1 && std::abs(actual.front()-1.)<1.e-12)
            {
              ++q2_coincident;
              continue;
            }
          const std::vector<double> expected = slave<op.nv ? std::vector<double> {-.125,.375,.75} :
                                               std::vector<double> {.5,.5};
          AssertThrow(actual.size()==expected.size(),ExcMessage("Coarse interpolation row "+std::to_string(slave)+
                                                                " has "+std::to_string(actual.size())+" entries."));
          for (unsigned int i=0; i<actual.size(); ++i)
            AssertThrow(std::abs(actual[i]-expected[i])<=1.e-12,ExcMessage("Wrong independent Q2/Q1 trace weights."));
          (slave<op.nv?q2:q1)++;
        }
      remote_masters=Utilities::MPI::sum(remote_masters,op.comm);
      example=Utilities::MPI::min(example,op.comm);
      AssertThrow(q2 && q1 && remote_masters && example<op.n,ExcMessage("No remote Q2 quarter-point master or no Q1 constraint."));
      const double transpose=transpose_error(op,lines);
      AssertThrow(transpose<1.e-11,ExcMessage("The condensed native test load differs from the coarse-face transpose."));

      auto stage=op.initial;
      for (const auto i:op.owned)
        if (i>=op.phase_begin)
          stage[i]=op.lower[i]+.4*(op.upper[i]-op.lower[i]);
      stage.update_ghost_values();
      auto eval=op.assemble_stage(stage,System::EvaluationMode::linearization);
      auto d=op.stage_vector();
      std::map<Index,double> prescribed;
      const auto lift=[](const Index i)
      {
        return 1.e-5*std::cos(.7+i);
      };
      // Freeze all independent rows; give the masters of the actual coarse
      // faces nonzero data. Reactions are the assembled physical J*d.
      for (const auto i:op.owned)
        if (!lines.count(i))
          prescribed[i]=d[i]=masters.count(i)?lift(i):0.;
      d.update_ghost_values();
      eval.residual=0.;
      auto reaction=op.stage_vector();
      const auto solved=op.solve_prescribed_rows(eval,prescribed,&reaction);
      double interpolation=0.;
      for (const auto &[slave,weights]:lines)
        if (op.owned.is_element(slave))
          {
            double predicted=0.;
            for (const auto &[master,w]:weights) predicted+=w*lift(master);
            interpolation=std::max(interpolation,std::abs(solved[slave]-predicted));
          }
      interpolation=Utilities::MPI::max(interpolation,op.comm);
      const double sampled=Utilities::MPI::sum(op.owned.is_element(example)?solved[example]:0.,op.comm);
      auto &out=sim.get_pcout();
      out<<"   Cross-rank Q2 displacement row "<<example<<" = "<<std::setprecision(12)<<sampled<<" m, from";
      for (const auto &[master,w]:lines.at(example))
        out<<" ["<<master<<", weight "<<w<<", lift "<<lift(master)<<" m]";
      out<<std::endl;

      // Compare the physical condensed rows with independent centered differences.
      // A nonzero strip contribution distinguishes these from uncoupled cell actions.
      std::vector<double> df(op.angles.size());
      for (const auto &[ij,a]:eval.jacobian)
        if (ij.first>=op.n) df[ij.first-op.n]-=a*d[ij.second];
      Utilities::MPI::sum(df,op.comm,df);
      auto border=op.stage_vector();
      for (const auto &[ij,a]:eval.jacobian)
        if (ij.first<op.n && ij.second>=op.n) border[ij.first]+=a*df[ij.second-op.n];
      op.finish_assembly(border);
      const double eps=1.e-3;
      auto xp=stage, xm=stage;
      for (const auto i:op.owned)
        {
          xp[i]+=eps*solved[i];
          xm[i]-=eps*solved[i];
        }
      xp.update_ghost_values();
      xm.update_ghost_values();
      const auto plus=op.assemble_stage(xp,System::EvaluationMode::residual);
      const auto minus=op.assemble_stage(xm,System::EvaluationMode::residual);
      double fd_error=0.,fd_scale=0.,strip_action=0.,force_error=0.,force_scale=0.;
      for (const auto i:op.owned)
        if (masters.count(i))
          {
            const double fd=(plus.residual[i]-minus.residual[i])/(2.*eps);
            fd_error=std::max(fd_error,std::abs(fd-reaction[i]));
            fd_scale=std::max(fd_scale,std::abs(fd));
            strip_action=std::max(strip_action,std::abs(border[i]));
          }
      for (unsigned int k=0; k<df.size(); ++k)
        {
          const double fd=(plus.roots[k].resistance-minus.roots[k].resistance)/(2.*eps);
          force_error=std::max(force_error,std::abs(fd-df[k]));
          force_scale=std::max(force_scale,std::abs(df[k]));
        }
      fd_error=Utilities::MPI::max(fd_error,op.comm);
      fd_scale=Utilities::MPI::max(fd_scale,op.comm);
      strip_action=Utilities::MPI::max(strip_action,op.comm);
      sim.get_pcout()<<"   Hanging constraint oracle: Q2 quarter-point/Q1 midpoint slaves "<<q2<<"/"<<q1
                     <<", coincident Q2 nodes "<<q2_coincident<<", remote faces "<<remote_faces
                     <<", off-owner master entries "<<remote_masters<<", lift error "<<interpolation
                     <<", native transpose error "<<transpose<<", strip action "<<strip_action
                     <<", force FD relative error "<<force_error/force_scale<<", master reaction FD relative error "<<fd_error/fd_scale<<std::endl;
      AssertThrow(interpolation<1.e-16 && strip_action>1.e-15 && force_scale>1.e-8 &&
                  force_error<2.e-5*force_scale && fd_error<2.e-5*fd_scale,
                  ExcMessage("Hanging interpolation, strip action or condensed master reaction failed."));
    }
  }

  template <int dim>
  class HangingConstraintsCheck : public Interface<dim>, public SimulatorAccess<dim>
  {
    public:
      void initialize() override
      {
        if constexpr (dim==2)
          this->get_signals().post_advection_solver.connect([this](const SimulatorAccess<2> &sim,const bool temperature,
                                                                   const unsigned int field,const SolverControl &)
          {
            if (!temperature && this->get_timestep_number()==1 && field==sim.introspection().compositional_index_for_name("stress_xx"))
              check_hanging(sim);
          });
      }
      std::pair<std::string,std::string> execute(TableHandler &) override
      {
        return {};
      }
  };
  ASPECT_REGISTER_POSTPROCESSOR(HangingConstraintsCheck,"midpoint hanging constraints","Check hanging-row interpolation, transpose, strip action and physical reaction.")
  template <int dim>
  class HangingPressureCheck : public Interface<dim>, public SimulatorAccess<dim>
  {
    public:
      void initialize() override
      {
        if constexpr (dim==2)
          this->get_signals().post_advection_solver.connect([this](const SimulatorAccess<2> &sim,const bool temperature,
                                                                   const unsigned int field,const SolverControl &)
          {
            if (!temperature && this->get_timestep_number()==1 && field==sim.introspection().compositional_index_for_name("stress_xx"))
              check_pressure_coupling(sim);
          });
      }
      std::pair<std::string,std::string> execute(TableHandler &) override
      {
        return {};
      }
  };
  ASPECT_REGISTER_POSTPROCESSOR(HangingPressureCheck,"hanging pressure velocity","Check the physical pressure and divergence rows at hanging nodes.")
}
