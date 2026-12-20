/* Test fragment inside GrowingFault::Growth. Use the ASPECT FE shapes,
   the actual Newton operator and the actual signed return. No publication. */
void difference(Equilibrium &stage, unsigned int first, std::ostream &out)
{
  const auto &p=stage.problem;
  const auto &s=stage.s;
  const auto base=stage.state;
  const auto denominator=stage.denominator;
  Field direction(s.n);
  for (unsigned int i=0; i<s.nv; ++i)
    if (!p.constrained(i))
      direction[i]=1.e-7*std::sin(.173*i);
  for (unsigned int i=first; i<first+9; ++i)
    {
      stage.free[i]=true;
      direction[s.phase_begin+i]=.002*std::cos(.76*i);
    }
  Field scale;
  std::map<Row,double> fixed;
  const auto matrix=stage.linearization(scale,fixed);
  Field action(s.n+s.friction_dofs);
  for (const auto &[ij,value] : matrix.jacobian)
    if (ij.second<s.n)
      action[ij.first]+=value*direction[p.physical[ij.second]]/scale[ij.second];
  for (const auto &[ij,value] : matrix.jacobian)
    if (ij.second>=s.n)
      action[ij.first]-=value*action[ij.second];

  const auto variation=[&](long double step)
  {
    stage.state=base;
    for (unsigned int i=0; i<s.phase_begin; ++i)
      stage.state.mixed[i]+=step*direction[i];
    for (unsigned int i=first; i<first+9; ++i)
      stage.state.phase[i]+=step*direction[s.phase_begin+i];
    stage.evaluate();
    Field values=stage.residual;
    for (const auto reaction : stage.state.reaction)
      values.push_back(reaction/s.G);
    for (const auto &station : stage.state.stations)
      values.push_back(station.resistance/s.G);
    return values;
  };
  for (const long double step :
  {
    1.e-3L,1.e-4L,1.e-5L
  })
  {
    const auto plus=variation(step), minus=variation(-step);
    long double error[3]= {}, norm[3]= {};
    const auto measure=[&](unsigned int block, unsigned int i, long double exact)
    {
      error[block]=std::max(error[block],std::abs((plus[i]-minus[i])/(2*step)-exact));
      norm[block]=std::max(norm[block],std::abs(exact));
    };
    for (Row i=0; i<s.n; ++i)
      if (!fixed.count(i))
        measure(i<s.phase_begin ? 0 : 1,p.physical[i],action[i]/scale[i]);
    for (unsigned int j=0; j<p.parent.size(); ++j)
      {
        const auto k=p.parent[j].cut;
        measure(2,s.n+j,-action[s.n+k]/std::sqrt(p.layout.rule.cuts[k].ds*denominator[j]));
      }
    out << stage.midpoint << ' ' << step;
    for (unsigned int i=0; i<3; ++i)
      out << ' ' << error[i]/norm[i] << ' ' << norm[i];
    out << std::endl;
  }
  stage.state=base;
  stage.evaluate();
}

void fixed_fields(Problem &p)
{
  AssertThrow(Utilities::MPI::n_mpi_processes(p.system.comm)==1,ExcInternalError());
  const auto directory=p.system.sim.get_output_directory();
  constexpr unsigned int donor=11*36+27, mixed=donor+1;
  const auto &map=p.map;
  const auto original=p.parent.size();
  // Include a detached, zero-capacity candidate, then recover only the
  // donor's positive set. An exposure or unused permission creates no age.
  const auto active=map.missing({9*donor},p.old.endpoint.phase);
  p.select(map.missing({9*donor,9*(11*36+32)},p.old.endpoint.phase));
  constexpr double time=15.625e-9;
  Equilibrium control(p,time,nullptr);
  for (unsigned int j=0; j<9; ++j)
    control.state.phase[9*donor+j]=.012+.001*j;
  control.evaluate();
  const auto candidates=p.parent.size();
  control.state.variation.resize(control.state.local.size());
  p.retain_positive(control.state);
  AssertThrow(candidates>p.parent.size() && p.parent.size()==original+active.size(),ExcInternalError());
  unsigned int old_hits=0;
  for (const auto k : map.support[mixed])
    old_hits+=p.slot[k]!=numbers::invalid_unsigned_int;
  AssertThrow(!p.permitted[mixed] && old_hits>0 && old_hits<map.support[mixed].size(),ExcInternalError());

  std::ofstream log(directory+"tangent.txt");
  log << std::setprecision(17);
  std::ofstream rows(directory+"residual.bin",std::ios::binary);
  StationaryGrowth trial;
  for (const bool mid :
  {
    true,false
  })
  {
    Equilibrium stage(p,time,mid ? nullptr : &trial.midpoint);
    stage.state.shear=mid ? 5.e6 : 10.e6;
    for (unsigned int i=0; i<p.system.nv; ++i)
      if (!p.constrained(i))
        stage.state.mixed[i]=(mid ? 1 : 2)*1.e-7*std::sin(.054*i);
    for (unsigned int j=0; j<9; ++j)
      stage.state.phase[9*donor+j]=(mid ? 1. : 1.3)*(.012+.001*j);
    stage.evaluate();
    difference(stage,9*donor,log);
    rows.write(reinterpret_cast<const char *>(stage.residual.data()),sizeof(long double)*stage.residual.size());
    stage.state.variation.resize(stage.state.local.size());
    (mid ? trial.midpoint : trial.endpoint)=std::move(stage.state);
  }
  Balance balance;
  balance_pair(p,trial,balance);
  write_pair(directory+"fixed.bin",trial);
  std::ofstream report(directory+"fixed.txt");
  report << std::setprecision(21) << candidates << ' ' << original << ' ' << active.size() << ' '
         << old_hits << ' ' << map.support[mixed].size() << ' ' << trial.wall_work << ' '
         << balance.bulk << ' ' << balance.cohesive << ' ' << balance.fracture << std::endl;
  p.select(p.old.pending);
}
