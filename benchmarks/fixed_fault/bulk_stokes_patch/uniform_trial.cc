/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#include <aspect/material_model/phase_field_fault.h>
#include <aspect/simulator/solver/fault_stokes_coupling.h>
#include <aspect/simulator/solver/phase_field_fault_assembly.h>
#include <aspect/postprocess/interface.h>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <numeric>

namespace aspect::MaterialModel
{
  void measure_uniform_stage(PhaseFieldFault<2> &material)
  {
    const auto &solution = material.get_solution();
    const auto &intro = material.introspection();
    const auto comm = material.get_mpi_communicator();
    const auto rank = Utilities::MPI::this_mpi_process(comm);
    const auto prefix = material.get_output_directory()+"trial-"+Utilities::int_to_string(material.get_timestep_number(),4);
    std::ofstream out(prefix+"-r"+std::to_string(rank)+".csv");
    out << std::setprecision(17) << "cell,q,area,phi,rate,stage_xy,end_xy,parent_xy,a0,a1,f,pressure,bulk_shear,x,y,cleared_excess\n";
    if (!material.uses_coupled_phase_mechanics())
      {
        auto &fault = *material.coupled_newton_operator();
        const auto rates = *fault.converged_rates();
        const auto section = fault.linearize_section_balance(solution,rates);
        // Residual = integral N chi (tau-f_law) dA. Prescribed rows retain
        // their physical imbalance. Free rows use the actual dashpot force.
        if (rank==0)
          {
            std::ofstream rows(prefix+"-rows.csv");
            rows << std::setprecision(17) << "vertex,V,residual\n";
            for (unsigned int i=0; i<rates.size(); ++i)
              rows << i << ',' << rates[i] << ',' << section.residual[i] << '\n';
          }
        const auto &fe = material.get_fe();
        FEValues<2> fv(material.get_mapping(),fe,QGauss<2>(8),
                       update_values|update_gradients|update_quadrature_points|update_JxW_values);
        std::vector<double> phase(fv.n_quadrature_points), pressure(phase.size());
        std::vector<SymmetricTensor<2,2>> strain(phase.size());
        for (const auto &cell : material.get_dof_handler().active_cell_iterators())
          if (cell->is_locally_owned())
            {
              fv.reinit(cell);
              fv[intro.extractors.compositional_fields[intro.compositional_index_for_name("phase_field")]].get_function_values(solution,phase);
              fv[intro.extractors.pressure].get_function_values(solution,pressure);
              fv[intro.extractors.velocities].get_function_symmetric_gradients(solution,strain);
              for (unsigned int q=0; q<phase.size(); ++q)
                {
                  const auto &p = fv.quadrature_point(q);
                  const auto t = material.phase_profile().sample(p,phase[q]);
                  const double stress = material.stage_stress(cell,p,phase[q],strain[q])[0][1];
                  const double endpoint = material.endpoint_stress(cell,p,phase[q],strain[q])[0][1];
                  out << cell->id() << ',' << q << ',' << fv.JxW(q) << ',' << phase[q] << ',' << t.chi *t.rate(rates)
                      << ',' << stress << ',' << endpoint << ',' << 2*stress-endpoint << ",0,0,0,"
                      << pressure[q] << ',' << 2*strain[q][0][1] << ',' << p[0] << ',' << p[1] << ",0\n";
                }
            }
        return;
      }

    const auto &strips = material.strip_history();
    using System = GrowingFault::FaultStageSystem;
    System system(material,strips,solution);
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    system.freeze_direction_neighborhood();
    const std::chrono::duration<double> neighborhood = Clock::now()-start;
    auto x = system.initial;
    for (const auto i : system.owned)
      if (i<system.nv) x[i] = system.h*solution.block(0)[i];
      else if (i<system.phase_begin) x[i] = solution.block(1)[i-system.nv]/system.G;
      else x[i] = .5*(system.lower[i]+solution.block(system.phase_block)[i-system.phase_begin]);
    x.update_ghost_values();
    const auto recover = Clock::now();
    const auto eval = system.assemble_stage(x,System::EvaluationMode::candidate_recovery);
    const std::chrono::duration<double> recovery = Clock::now()-recover;
    const double neighborhood_s = Utilities::MPI::max(neighborhood.count(),comm);
    const double recovery_s = Utilities::MPI::max(recovery.count(),comm);
    if (rank==0)
      {
        std::ofstream timing(prefix+"-work.csv");
        timing << "neighborhood_s,recovery_s\n" << std::setprecision(17) << neighborhood_s << ',' << recovery_s << '\n';
      }
    for (const auto &[id,cell] : system.cells)
      for (unsigned int q=0; q<cell.points.size(); ++q)
        {
          const auto &p = cell.points[q];
          const auto &old = strips.transported_parent(id)[q];
          const auto &end = eval.candidate.cells.at(id)[q];
          const auto &accepted = strips.history().cells.at(id)[q];
          double pressure=0., phase=0.;
          GrowingFault::Stress strain;
          for (unsigned int j=0; j<cell.indices.size(); ++j)
            {
              const auto &shape = p.shapes[j];
              pressure += x[cell.indices[j]]*shape.pressure*system.G;
              strain += x[cell.indices[j]]*shape.strain;
              phase += x[cell.indices[j]]*shape.phase;
            }
          // Replay only this local constitutive update with a private, empty
          // incoming inventory and the measured rate of the homogeneous mode.
          double cleared_excess=0.;
          if (material.get_timestep_number()==2)
            {
              auto cleared=old;
              cleared.cohesive_strain= {};
              const auto &law=strips.maxwell();
              const auto plane=strips.sections().shear(system.angles[p.strip]);
              const auto mode=GrowingFault::CohesiveMaxwell::ResponseMode::physical;
              const auto free=law.response(cleared,strain,phase,system.h,plane,0.,0.,mode);
              const double rate=(end.signed_shear-accepted.signed_shear)/(2*system.h);
              const double traction=(free.rate-rate)*system.G*system.B*system.h/free.fraction;
              cleared_excess=law.response(cleared,strain,phase,system.h,plane,traction,0.,mode).stress[0][1]-traction;
            }
          out << id << ',' << q << ',' << p.area << ',' << phase << ',' << (end.signed_shear-accepted.signed_shear)/(2*system.h)
              << ',' << .5*(end.stress[0][1]+old.stress[0][1]) << ',' << end.stress[0][1] << ',' << old.stress[0][1]
              << ',' << 2*old.cohesive_strain[0][1] << ',' << 2*end.cohesive_strain[0][1]
              << ',' << eval.roots[p.strip].resistance << ',' << pressure << ',' << 2*strain[0][1]/system.h << ',' << p.position[0] << ',' << p.position[1] << ',' << cleared_excess << '\n';
        }
    if (strips.phase_is_fixed() && material.get_timestep_number()==1)
      {
        // An interior Q2 velocity bubble vanishes on every wall. Its
        // nonuniform shear drives some physical phase rows towards growth.
        auto trial = x;
        const auto &fe = material.get_fe();
        std::vector<types::global_dof_index> ids(fe.n_dofs_per_cell());
        for (const auto &cell : material.get_dof_handler().active_cell_iterators())
          if (cell->is_locally_owned())
            {
              cell->get_dof_indices(ids);
              for (unsigned int j=0; j<ids.size(); ++j)
                if (fe.system_to_component_index(j).first==intro.component_indices.velocities[0] && system.owned.is_element(ids[j]))
                  {
                    const auto p = material.get_mapping().transform_unit_to_real_cell(cell,fe.unit_support_point(j));
                    trial[ids[j]] = x[ids[j]]+1e4*system.h*p[0]*(1.-p[0])*p[1]*(1.-p[1]);
                  }
            }
        trial.update_ghost_values();
        const auto driven = system.assemble_stage(trial,System::EvaluationMode::linearization);
        const auto prescribed = system.prescribed_newton_increments(trial,driven.residual);
        const auto correction = system.solve_prescribed_rows(driven,prescribed);
        double minimum=0.;
        unsigned int n=0;
        for (const auto i : system.owned)
          if (i>=system.phase_begin)
            {
              AssertThrow(system.lower[i]==system.upper[i] && trial[i]+correction[i]==system.lower[i] && correction[i]==0.,ExcInternalError());
              minimum = std::min(minimum,driven.residual[i]/system.mass[i]);
              ++n;
            }
        minimum=Utilities::MPI::min(minimum,comm);
        n=Utilities::MPI::sum(n,comm);
        if (rank==0)
          {
            std::ofstream reaction(prefix+"-phase.csv");
            reaction << "rows,min_gradient,projected,formed,eligible\n" << std::setprecision(17)
                     << n << ',' << minimum << ',' << driven.ledger.kkt << ','
                     << std::accumulate(system.formed.begin(),system.formed.end(),0u) << ','
                     << std::accumulate(system.eligible.begin(),system.eligible.end(),0u) << '\n';
          }
      }
  }
}

namespace aspect::Postprocess
{
  /** The mature statistics writer reports label slip. Export the accepted
   * FE coefficients as well, using the growing history writer's field keys. */
  template <int dim>
  class UniformFaultFields : public Interface<dim>, public SimulatorAccess<dim>
  {
    public:
      std::pair<std::string,std::string> execute(TableHandler &) override
      {
        const auto &fe=this->get_fe();
        const auto rank=Utilities::MPI::this_mpi_process(this->get_mpi_communicator());
        const auto path=this->get_output_directory()+"fields-"+Utilities::int_to_string(this->get_timestep_number(),4)
                        +"-r"+std::to_string(rank)+".csv";
        std::ofstream out(path);
        out<<std::setprecision(17)<<"cell,component,local,value\n";
        std::vector<types::global_dof_index> ids(fe.n_dofs_per_cell());
        for (const auto &cell : this->get_dof_handler().active_cell_iterators())
          if (cell->is_locally_owned())
            {
              cell->get_dof_indices(ids);
              for (unsigned int j=0; j<ids.size(); ++j)
                {
                  const auto [component,index]=fe.system_to_component_index(j);
                  out<<cell->id()<<','<<component<<','<<index<<','<<this->get_solution()[ids[j]]<<'\n';
                }
            }
        return {"",""};
      }
  };

  ASPECT_REGISTER_POSTPROCESSOR(UniformFaultFields,"uniform fault fields","Export accepted coefficients for the uniform fault control.")
}
