/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#include <aspect/material_model/phase_field_fault.h>
#include <aspect/postprocess/interface.h>
#include <aspect/simulator/solver/fault_coupling_system.h>
#include <aspect/simulator_signals.h>
#include <deal.II/fe/fe_values.h>

namespace aspect::Postprocess
{
  namespace
  {
    using System = GrowingFault::MidpointSystem;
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
}
