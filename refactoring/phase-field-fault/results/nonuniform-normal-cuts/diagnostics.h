/* Load assembly and verification for the private direct Q2/Q1 test. */
#pragma once
namespace aspect::GrowingFault::experiment
{
  // Tensor order is ux, uy, p, center Bernstein coefficient. x runs fastest.
  std::array<unsigned int,23> local_rows(const System &s)
  {
    const auto &fe=s.sim.get_fe();
    const unsigned int phase=s.sim.introspection().component_indices.compositional_fields[s.field];
    std::array<unsigned int,23> rows;
    unsigned int local=0;
    for (unsigned int j=0; j<fe.n_dofs_per_cell(); ++j)
      {
        const auto [component,index]=fe.system_to_component_index(j);
        if (component<=2)
          {
            const auto base=fe.system_to_base_index(j);
            const auto p=fe.base_element(base.first.first).unit_support_point(base.second);
            const unsigned int degree=component==2 ? 1 : 2;
            rows[component*9+std::lround(p[0]*degree)+(degree+1)*std::lround(p[1]*degree)]=local++;
          }
        else if (component==phase)
          {
            if (index==4)
              rows[22]=local;
            ++local;
          }
      }
    AssertThrow(local==31,ExcInternalError());
    return rows;
  }

  void apply_load(const System &s, const System::MidpointVector &fields, System::Evaluation &evaluation)
  {
    const auto rows=local_rows(s);
    const auto &mesh=config();
    const double time=s.sim.get_time()-s.h;
    const double amplitude=8.*std::min(time,.5-time);
    double work=0.;
    for (const auto &[id,cell]:s.cells)
      {
        const auto p=cell.points.front().position;
        const unsigned int i=p[0]*mesh.columns, j=p[1]*mesh.columns;
        const auto &load=mesh.load.at(j*mesh.columns+i);
        for (unsigned int k=0; k<18; ++k)
          {
            const auto row=cell.indices[rows[k]];
            evaluation.residual[row]-=amplitude*load[k];
            work+=2.*s.G*amplitude*load[k]*fields[row];
          }
      }
    evaluation.step_diagnostics.prescribed_velocity_work=Utilities::MPI::sum(work,s.comm);
  }

  template <class Solution>
  void record(const System &s, const System::MidpointVector &fields,
              const System::Evaluation &evaluation, const Solution &solution)
  {
    const auto rank=Utilities::MPI::this_mpi_process(s.comm);
    const auto suffix=std::to_string(s.material.history().step+1)+"-"+std::to_string(rank)+".txt";
    const auto &data=columns();
    data.sample_material(s,solution,suffix);
    if (rank==0)
      {
        std::ofstream lines("columns-"+suffix);
        lines << std::setprecision(17);
        for (unsigned int k=0; k<data.x.size(); ++k)
          lines << data.x[k] << ' ' << data.ds[k] << ' ' << data.age[k] << ' ' << data.load[k] << ' '
                << data.capacity[k] << ' ' << data.stage[k].rate << ' ' << data.stage[k].force << ' '
                << data.end_force[k] << ' ' << data.stage[k].derivative << '\n';
        std::ofstream nodes("vertices-"+suffix);
        for (unsigned int i=0; i<solution.rates.size(); ++i)
          nodes << std::setprecision(17) << solution.rates[i] << ' ' << solution.tractions[i]
                << ' ' << s.material.history().vertex_slip[i]+2.*s.h *solution.rates[i] << '\n';
      }
    std::ofstream out("fields-"+suffix);
    out << std::setprecision(17);
    const auto rows=local_rows(s);
    const unsigned int n=config().columns;
    for (const auto &[id,cell]:s.cells)
      {
        const auto p=cell.points.front().position;
        out << std::floor(n*p[0]) << ' ' << std::floor(n*p[1]);
        for (unsigned int i=0; i<22; ++i)
          out << ' ' << fields[cell.indices[rows[i]]];
        out << ' ' << evaluation.residual[cell.indices[rows[22]]] << '\n';
      }
  }

  // Differentiate the entire condensed residual, including the phase rows
  // before bound replacement. The direct layout imports every physical row.
  void check_action(const System &s, const System::MidpointVector &fields)
  {
    using Mode=System::EvaluationMode;
    const auto matrix=s.assemble(fields,Mode::linearization).jacobian;
    std::vector<double> direction(s.n), force(s.friction_dofs), local(s.n), border(s.n);
    for (System::Index i=0; i<s.phase_begin; ++i)
      if (!s.fixed.count(i))
        direction[i]=(i<s.nv ? 1.e-4 : .001)*std::sin(1.+.73*i);
    for (const auto &[indices,value]:matrix)
      {
        const auto [i,j]=indices;
        if (i>=s.n)
          force[i-s.n]-=value*direction[j];
        else if (j<s.n)
          local[i]+=value*direction[j];
      }
    Utilities::MPI::sum(force,s.comm,force);
    for (const auto &[indices,value]:matrix)
      if (indices.second>=s.n)
        border[indices.first]+=value*force[indices.second-s.n];
    Utilities::MPI::sum(local,s.comm,local);
    Utilities::MPI::sum(border,s.comm,border);

    const auto residual=[&](const double delta)
    {
      auto trial=fields;
      trial.zero_out_ghost_values();
      for (const auto i:s.owned)
        trial[i]+=delta*direction[i];
      trial.update_ghost_values();
      return s.assemble(trial,Mode::residual).residual;
    };
    for (const double delta:
    {
      1.e-4,3.e-5,1.e-5,3.e-6,1.e-6
    })
    {
      const auto plus=residual(delta), minus=residual(-delta);
      if (Utilities::MPI::this_mpi_process(s.comm)==0)
        for (unsigned int group=0; group<3; ++group)
          {
            double error=0., omitted=0., scale=0.;
            for (System::Index i=0; i<s.n; ++i)
              if (group==(i<s.nv ? 0u : i<s.phase_begin ? 1u : 2u) && (group==2 || !s.fixed.count(i)))
                {
                  const double fd=(plus[i]-minus[i])/(2.*delta);
                  scale=std::max(scale,std::abs(fd));
                  error=std::max(error,std::abs(fd-local[i]-border[i]));
                  omitted=std::max(omitted,std::abs(fd-local[i]));
                }
            std::ofstream("tangent.txt",std::ios::app) << std::setprecision(17)
                                                       << delta << ' ' << group << ' ' << scale << ' ' << error << ' ' << omitted << '\n';
          }
    }
  }
}
