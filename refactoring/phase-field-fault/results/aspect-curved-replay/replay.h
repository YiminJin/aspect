/* Inside Growth. Private single-rank FE replay on one fixed ASPECT system. */
namespace TR
{
  // Input has only physical fields in tensor order. Reconstruct the slots
  // from positive Bernstein cells and both masks from actual obstacles.
  StationaryGrowth import_pair(const System &system)
  {
    std::ifstream input("parent.bin",std::ios::binary);
    const auto read=[&](unsigned int size)
    {
      Field data(size);
      input.read(reinterpret_cast<char *>(data.data()),size*sizeof(long double));
      AssertThrow(input,ExcMessage("Incomplete physical fields."));
      return data;
    };
    const auto &layout=*system.material.stationary_layout();
    const auto &map=Entry::geometry(layout.lines);
    StationaryGrowth history;
    auto obstacle=read(system.n-system.phase_begin);
    for (auto *stage :
         {
           &history.midpoint,&history.endpoint
         })
      {
        stage->time=read(1).front();
        stage->shear=layout.band.seed->shear(stage->time);
        stage->mixed=read(system.phase_begin);
        stage->phase=read(obstacle.size());
        for (unsigned int i=0; i<obstacle.size(); ++i)
          {
            AssertThrow(stage->phase[i]>=obstacle[i],ExcMessage("Decreasing imported phase."));
            stage->lower.push_back(stage->phase[i]==obstacle[i]);
          }
        obstacle=stage->phase;
        const auto active=map.formed(obstacle);
        for (unsigned int k=0; k<active.size(); ++k)
          {
            const auto x=read(6);
            if (active[k])
              stage->stations.push_back({k,x[0],x[1],x[2],x[3],x[4],x[5],0});
            else
              AssertThrow(x==Field(6),ExcMessage("Unexpected intact history."));
          }
        stage->local.resize(map.offsets(stage->stations).back());
        stage->variation=read(stage->local.size());
      }
    AssertThrow(input.peek()==EOF,ExcMessage("Trailing import data."));
    return history;
  }

  // Native point order and the actual phase shape values on every cut.
  // The mixed permutation is tested independently by the nonconstant
  // imported residuals and manufactured action.
  void geometry_record(const Problem &p)
  {
    std::ofstream sections("sections.txt");
    sections << std::setprecision(17);
    for (const auto &section : p.layout.rule.cuts)
      sections << section.position << ' ' << section.ds << '\n';
    std::ofstream points("points.bin",std::ios::binary);
    for (const auto &element : p.elements)
      for (const auto &q : element.points)
        {
          const double row[]= {double(element.number),double(q.shape->cut),double(q.normal),
                               q.shape->dr,q.R
                              };
          points.write(reinterpret_cast<const char *>(row),sizeof(row));
          points.write(reinterpret_cast<const char *>(q.phase.data()),9*sizeof(double));
        }
    std::ofstream indices("physical.txt");
    for (const auto i : p.physical)
      indices << i << '\n';
  }

  // An imported resistance is a boundary datum of the previous initial
  // value problem. Recompute the full balance without another time step.
  void reconstruct(Problem &p, SectionEquilibrium &stage, std::ostream &out)
  {
    Equilibrium check(p,p.old.endpoint.time,nullptr);
    check.state=stage;
    check.evaluate(true);
    long double bulk=0, ratio=0;
    for (unsigned int i=0; i<check.residual.size(); ++i)
      if (i>=p.system.nv || !p.constrained(i))
        bulk=std::max(bulk,std::abs(check.residual[i]));
      else
        AssertThrow(stage.mixed[i]==0,ExcMessage("Nonzero correction on wall."));
    for (unsigned int i=0; i<stage.phase.size(); ++i)
      if (p.surface.interior[i])
        {
          const auto r=check.state.reaction[i]/p.surface.tolerance;
          ratio=std::max(ratio,stage.lower[i] ? -r : std::abs(r));
        }
    stage=std::move(check.state);
    out << stage.time << ' ' << bulk << ' ' << ratio << ' ' << minimum(p,stage) << std::endl;
    AssertThrow(bulk<1.e-13L && ratio<1 && minimum(p,stage)>=0,ExcMessage("Invalid imported equilibrium."));
  }

  // The clock list contains no stage decisions. Even at a matched low
  // solve a fresh, restricted high and intersect the two tied row sets.
  // A free search starts with a violated proposal and never reads a low.
  void permission(Problem &p, StationaryGrowth &low, const std::shared_ptr<StationaryGrowth> &high,
                  const double proposal)
  {
    const double duration=proposal-p.old.endpoint.time;
    AssertThrow(minimum(p,low.midpoint)>=0,ExcMessage("Failed internal entry gate."));
    grant(p,low,high,duration);
    write_pair("low.bin",low);
    write_pair("high.bin",*high);
    std::ofstream file("formation.txt");
    file << std::setprecision(21) << p.old.endpoint.time << ' ' << proposal << ' '
         << low.endpoint.time << ' ' << high->endpoint.time << ' '
         << minimum(p,low.midpoint) << ' ' << minimum(p,low.endpoint) << ' '
         << minimum(p,high->endpoint) << ' ' << low.ties.size() << ' ' << low.pending.size() << '\n';
    low.high.reset();
  }

  std::shared_ptr<StationaryGrowth> locate(Problem &p, std::shared_ptr<StationaryGrowth> high)
  {
    const double target=high->endpoint.time, dt=target-p.old.endpoint.time;
    double left=p.old.endpoint.time, right=target;
    auto a=minimum(p,p.old.endpoint), b=minimum(p,high->endpoint);
    std::shared_ptr<StationaryGrowth> low;
    AssertThrow(a>=0 && b<0 && p.old.pending.empty(),ExcMessage("Invalid entry bracket."));
    for (unsigned int i=0; i<60; ++i)
      {
        if (low && a<3.e-13L && right-left<2.e-6*dt)
          {
            permission(p,*low,high,target);
            return low;
          }
        double t=left+(right-left)*(a-1.e-13L)/(a-b);
        if (low && a<3.e-13L)
          t=left+1.e-6*dt;
        if (t<=left || t>=right)
          t=(left+right)/2;
        AssertThrow(left<t && t<right,ExcMessage("No representable formation time."));
        auto candidate=probe(p,t);
        const auto margin=minimum(p,candidate->endpoint);
        if (margin<0)
          {
            high=candidate;
            right=t;
            b=margin;
          }
        else
          {
            low=candidate;
            left=t;
            a=margin;
          }
      }
    AssertThrow(false,ExcMessage("Failed free formation search."));
    return {};
  }

  void check_derivatives(Problem &p, const StationaryGrowth &pair)
  {
    // Exercise both condensed blocks on an interior, positive phase cell.
    std::ofstream matrix("tangent.txt");
    matrix << std::setprecision(17);
    for (const auto *middle :
    {
      static_cast<const SectionEquilibrium *>(nullptr),&pair.midpoint
      })
    {
      Equilibrium stage(p,pair.endpoint.time,middle);
      stage.state=middle ? pair.endpoint : pair.midpoint;
      stage.evaluate();
      difference(stage,9*((p.ny/2-1)*p.nx+p.nx/2-1),matrix);
    }
    // Distinguish implicit from frozen age at a finite excursion.
    std::ofstream local("slope.txt");
    local << std::setprecision(21);
    const auto &law=p.law;
    const long double h=.25L*law.slip_distance;
    const Base base(law,p.parent.front(),nullptr,h/alpha);
    for (long double v :
         {
           -1.L,1.L
         })
      {
        const auto value=resistance(p,base,h,v);
        const auto frozen=law.damping+p.compression*law.direct_effect/std::hypot(v,reference_speed(law,value.age));
        for (long double e :
             {
               1.e-2L,1.e-3L,1.e-4L,1.e-5L
             })
          {
            const auto slope=(resistance(p,base,h,v+e).force-resistance(p,base,h,v-e).force)/(2*e);
            local << v << ' ' << e << ' ' << value.slope << ' ' << frozen << ' ' << slope << '\n';
          }
      }
  }

  void run(const System &system)
  {
    AssertThrow(Utilities::MPI::n_mpi_processes(system.comm)==1 && !system.distributed,
                ExcMessage("Replay requires a single direct solve rank."));
    std::ifstream file("replay.in");
    bool predict, restart, diagnostic, free_search;
    double veto;
    file >> predict >> restart >> diagnostic >> free_search >> veto;
    AssertThrow(file,ExcMessage("Missing replay options."));
    std::vector<double> clocks;
    double time;
    while (file >> time)
      clocks.push_back(time);
    AssertThrow(file.eof(),ExcMessage("Invalid clock."));

    StationaryGrowth committed;
    if (restart)
      {
        std::ifstream stream("restart.bin",std::ios::binary);
        aspect::iarchive archive(stream);
        archive >> committed;
      }
    else
      committed=import_pair(system);
    Problem p(system,&committed,predict);
    const auto &targets=p.layout.band.seed->targets;
    const auto cursor=[&](double t)
    {
      return std::upper_bound(targets.begin(),targets.end(),t)-targets.begin();
    };
    if (!restart)
      {
        committed.target=cursor(committed.endpoint.time);
        std::ofstream audit("import.txt");
        audit << std::setprecision(21);
        reconstruct(p,committed.midpoint,audit);
        reconstruct(p,committed.endpoint,audit);
        if (diagnostic)
          geometry_record(p);
      }
    committed.validate(p.layout,committed.endpoint.time);
    write_pair("start.bin",committed);
    if (veto>0)
      {
        auto disposable=probe(p,veto);
        Balance discarded;
        balance_pair(p,*disposable,discarded);
        write_pair("rejected.bin",*disposable);
        write_pair("after.bin",committed);
      }

    std::ofstream report("accepted.txt");
    report << std::setprecision(21);
    unsigned int step=0;
    for (unsigned int i=0; i<clocks.size();)
      {
        const double target=clocks[i];
        AssertThrow(committed.endpoint.time<target && target<=5.75e-6,ExcMessage("Out of replay bounds."));
        p.old_first=p.map.offsets(committed.endpoint.stations);
        p.select(committed.pending);
        auto candidate=probe(p,target);
        const auto gate=minimum(p,candidate->endpoint);
        if (gate<0)
          {
            AssertThrow(free_search,ExcMessage("Negative reaction on matched grid."));
            write_pair("rejected.bin",*candidate);
            candidate=locate(p,candidate);
          }
        else
          {
            ++i;
            if (!free_search && gate<2.e-9L && i<clocks.size())
              {
                const auto width=clocks[i]-committed.endpoint.time;
                const auto high=probe(p,std::min(clocks[i],target+1.e-6*width));
                if (minimum(p,high->endpoint)<0)
                  permission(p,*candidate,high,clocks[i]);
              }
          }
        auto &trial=*candidate;
        trial.target=cursor(trial.endpoint.time);
        AssertThrow(minimum(p,trial.midpoint)>=0 && minimum(p,trial.endpoint)>=0,
                    ExcMessage("Invalid virgin reaction."));
        trial.validate(p.layout,trial.endpoint.time);
        if (step==0 && diagnostic)
          check_derivatives(p,trial);
        Balance balance;
        balance_pair(p,trial,balance);
        const auto partial=work(p,trial,true);
        report << ++step << ' ' << trial.midpoint.time << ' ' << trial.endpoint.time
               << ' ' << p.pairs << ' ' << p.corrections << ' ' << p.solves
               << ' ' << p.worst_bulk << ' ' << p.worst_phase;
        for (const auto *stage :
        {
          &trial.midpoint,&trial.endpoint
        })
        for (const auto value : power(p,*stage,p.first))
          report << ' ' << value;
        for (const auto value : partial)
          report << ' ' << value;
        report << ' ' << trial.wall_work << ' ' << trial.friction << ' ' << trial.radiation
               << ' ' << balance.bulk << ' ' << balance.cohesive << ' ' << balance.fracture << std::endl;

        // Only this move publishes physical state. The next probe binds
        // the updated ragged offsets, obstacles and unconsumed permissions.
        committed=std::move(trial);
        write_pair("pair"+std::to_string(step)+".bin",committed);
        if (!committed.pending.empty())
          {
            std::ofstream stream("permission.bin",std::ios::binary);
            aspect::oarchive archive(stream);
            archive << committed;
          }
      }
    std::ofstream stream("committed.bin",std::ios::binary);
    aspect::oarchive archive(stream);
    archive << committed;
    system.sim.get_pcout() << "   Private TR-BDF2 replay complete " << step << std::endl;
  }
}
