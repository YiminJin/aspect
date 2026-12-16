/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#include <aspect/material_model/phase_field_fault/cohesive_curve_history.h>
#include <aspect/material_model/phase_field_fault/stationary_section.h>
#include <aspect/postprocess/interface.h>
#include <quadmath.h>
#include <fstream>
#include <iomanip>

namespace aspect::Postprocess
{
  namespace
  {
    using namespace GrowingFault;
    using namespace MaterialModel::Rheology;
    using Real = SectionNumber;
    using Values = std::vector<Real>;
    using State = StationaryState;
    const RateAndStateFriction law{.75,.009,.010,1.e-6,1.e-6,4203173.4};
    const double compression=70.e6;
    const Real h=.125;
    const std::vector<double> parameters{compression,law.reference_coefficient,law.direct_effect,law.evolution_effect,
                                         law.reference_speed,law.slip_distance,law.damping};

    std::string decimal(const Real value)
    {
      char buffer[80];
      quadmath_snprintf(buffer,sizeof(buffer),"%.36Qe",value);
      return buffer;
    }

    StationarySection read_section(const std::string &name)
    {
      std::ifstream in("input/"+name+".in");
      in.exceptions(std::ios::failbit|std::ios::badbit);
      const auto read=[&]()
      {
        std::string value;
        in >> value;
        char *end;
        const auto number=strtoflt128(value.c_str(),&end);
        AssertThrow(*end=='\0' && finiteq(number),ExcInternalError());
        return number;
      };
      unsigned int cells, order;
      in >> cells >> order;
      StationarySection s;
      s.origin=read();
      s.width=read();
      s.modulus=read();
      s.magnitude=read();
      s.length_scale=read();
      s.density=read();
      s.penalty=read();
      s.slip=read();
      s.reaction=read();
      s.travel=read();
      s.age=read();
      s.rule.resize(order);
      for (auto &p : s.rule)
        p={read(),read()};
      s.cells.resize(cells);
      for (auto &cell : s.cells)
        {
          for (auto &value : cell.previous)
            value=read();
          for (auto &value : cell.phase)
            value=read();
          for (unsigned int q=0; q<order; ++q)
            {
              const auto stress=read(), shear=read();
              cell.samples.push_back({stress,shear,shear,read()});
            }
        }
      return s;
    }

    template <class Operation>
    void require_rejection(const Operation &attempt, const std::string &reason)
    {
      try
        {
          attempt();
        }
      catch (const std::exception &error)
        {
          AssertThrow(std::string(error.what()).find(reason)!=std::string::npos,ExcMessage(error.what()));
          return;
        }
      AssertThrow(false,ExcMessage("Missing rejection for "+reason));
    }

    State initialize(const StationarySection &s, const IndexSet &owned)
    {
      return s.initialize(owned,law,compression,1.e-10,5.e-10);
    }

    // The two cell moments eliminate the interior Q2 displacement for a
    // given common traction. The independent check uses shared global nodes.
    struct Displacement
    {
      const StationarySection &s;
      const unsigned int order;
      const Real G, length;
      Real J=0, initial_wall=0;
      Values unit, fraction, initial_strain;

      explicit Displacement(const StationarySection &section)
        : s(section), order(s.rule.size()), G(s.modulus), length(s.width*s.cells.size())
      {
        for (unsigned int i=0; i<s.cells.size(); ++i)
          {
            Real a=0, b=0, d=0;
            for (unsigned int q=0; q<order; ++q)
              {
                const auto ref=s.reference(i,q);
                const auto [xi,dr]=s.rule[q];
                const auto weight=dr*(1-ref.fraction)/s.width;
                a+=weight;
                b+=weight*xi;
                d+=weight*xi*xi;
                fraction.push_back(ref.fraction);
                initial_strain.push_back(ref.stress/G+ref.shear);
                initial_wall+=dr*initial_strain.back();
              }
            for (const auto &[xi,dr] : s.rule)
              {
                unit.push_back((d-b*xi)/(a*d-b*b));
                J+=dr*fraction[unit.size()-1]*unit.back();
              }
          }
        AssertThrow(fabsq(initial_wall-s.slip-length*s.reaction/G)<1.e-16,ExcInternalError());
      }

      Values increment(const State &parent, const Real effective, const Real resistance) const
      {
        Values strain;
        for (const auto &[id,cell] : parent.cells)
          for (const auto &old : cell.samples)
            strain.push_back((effective*unit[strain.size()]+resistance-old.stress)/G-old.shear);
        return strain;
      }

      StationaryMoments gather(const State &parent, const Values &strain, const IndexSet &owned, MPI_Comm comm) const
      {
        std::vector<StationaryMoments> cuts(1);
        for (const auto i : owned)
          {
            const auto &cell=parent.cells.at(CellId(i,{}));
            for (unsigned int q=0; q<order; ++q)
              {
                const auto k=i*order+q;
                cuts[0].add(cell.samples[q],fraction[k],G,s.rule[q].dr,strain[k]);
              }
          }
        StationaryMoments::sum(cuts,comm);
        AssertThrow(cuts[0].compliance>0,ExcInternalError());
        return cuts[0];
      }

      // Compare the condensed tangent to actual return and mechanical
      // residual differences in the unit wall traction direction.
      void tangent(const State             &parent,
                   const Values            &strain,
                   const StationaryMoments &cut,
                   const CutResponse       &response,
                   std::ostream            &out) const
      {
        const auto age=parent.stations[0].age;
        const auto residual=[&](const Real delta, const Real compliance)
        {
          const auto force=solve_signed_cut(law,compression,age,h,compliance,cut.inventory+cut.strain+delta).traction;
          Real value=0;
          unsigned int k=0;
          for (const auto &[id,cell] : parent.cells)
            for (const auto &old : cell.samples)
              {
                const auto z=strain[k]+unit[k]*delta/J;
                const auto slip=old.slip(fraction[k],G,z,force);
                value+=s.rule[k%order].dr*unit[k]*(old.stress/G+z-slip);
                ++k;
              }
          return std::make_pair(force,value);
        };
        Real elastic=0;
        for (unsigned int k=0; k<unit.size(); ++k)
          elastic+=s.rule[k%order].dr*(1-fraction[k])*unit[k]*unit[k];
        const Real tangent=elastic/J+J*response.traction_derivative/G;
        const auto wrong=residual(0,strtoflt128("9.256402344955260e-13",nullptr));
        for (const Real delta : {1.e-8,1.e-10,1.e-12})
          {
            const auto plus=residual(delta,cut.compliance), minus=residual(-delta,cut.compliance);
            const auto force_error=(plus.first-minus.first)/(2*delta*response.traction_derivative)-1;
            const auto row_error=(plus.second-minus.second)/(2*delta*tangent)-1;
            out << decimal(delta) << ' ' << decimal(force_error) << ' ' << decimal(row_error)
                << ' ' << decimal(wrong.first-response.traction) << '\n';
          }
      }

      // Input is the gathered parent. The scalar solve sees exclusively
      // owned contributions. Reconstruct the one-dimensional displacement
      // by integrating its affine derivative from the pinned bottom.
      State step(const State    &parent,
                 const IndexSet &owned,
                 MPI_Comm        comm,
                 const bool      friction,
                 const Real      control,
                 std::ostream   &differences,
                 Balance        &balance) const
      {
        const auto &station=parent.stations.front();
        const Real wall=initial_wall+parent.cells.rbegin()->second.fields.back();
        const Real feedback=length*J/(G*(length+J));
        CutResponse response{};
        StationaryMoments cut;
        Values strain;
        Real force=0, effective=0;
        for (unsigned int iteration=0; ; ++iteration)
          {
            AssertThrow(iteration<16,ExcMessage("Wall equilibrium failed."));
            // Signed control is half the wall motion. Frictionless control
            // is the target endpoint slip, leaving the wall reaction free.
            effective=friction ? (G*(wall+control)-length*force)/(length+J)
                      : G*(control+station.slip)/(2*J);
            strain=increment(parent,effective,force);
            cut=gather(parent,strain,owned,comm);
            if (!friction)
              {
                response.rate=(control-station.slip)/(2*h);
                break;
              }
            response=solve_signed_cut(law,compression,station.age,h,cut.compliance,cut.inventory+cut.strain);
            if (fabsq(response.traction-force)<1.e-23)
              break;
            // At fixed wall, d(Bz)/df = c-S. Keep the actual local c
            // in the shared return, even in the outer scalar Newton solve.
            force+=(response.traction-force)/(1+(feedback-cut.compliance)*response.traction_derivative);
          }
        if (friction && control!=0)
          tangent(parent,strain,cut,response,differences);

        State trial;
        if (friction)
          trial.stations.push_back(station.endpoint(law,response,2*h));
        else
          trial.stations.push_back({station.age,control,station.travel+fabsq(control-station.slip)});
        const auto work=2*h*response.rate*response.traction;
        trial.work=parent.work+work;
        Real area_work=0, energy=0, slip=0, inventory=0, top=0, old_reaction=0;
        for (unsigned int i=0; i<s.cells.size(); ++i)
          {
            const CellId id(i,{});
            const auto &old=parent.cells.at(id);
            State::Cell cell;
            Real mean=0, slope=0, reaction=0, moment=0;
            for (unsigned int q=0; q<order; ++q)
              {
                const auto k=i*order+q;
                const auto [xi,dr]=s.rule[q];
                const auto ref=s.reference(i,q);
                const auto &native=old.samples[q];
                const auto hq=native.slip(ref.fraction,G,strain[k],response.traction);
                const auto next=native.endpoint(G,strain[k],hq);
                cell.samples.push_back(next);
                const auto check=ref.spring_increment(G,(native.stress+next.stress)/2-response.traction,native.shear);
                trial.local_error=std::max(trial.local_error,double(fabsq(check-hq)/h));
                area_work+=dr*2*hq*response.traction;
                slip+=dr*hq;
                inventory+=dr*next.inventory(ref.fraction,G);
                energy+=dr*((next.stress-ref.stress)*(next.stress+ref.stress)/(2*G)+ref.storage_change(G,next.shear));

                const auto relative=next.stress/G+next.shear-initial_strain[k];
                mean+=dr*relative/s.width;
                slope+=3*dr*xi*relative/s.width;
                reaction+=dr*next.stress/s.width;
                moment+=dr*xi*next.stress/s.width;
                old_reaction+=dr*native.stress/length;
              }
            AssertThrow(fabsq(moment)<1.e-5,ExcInternalError());
            cell.fields={double(top),double(top+s.width*(mean/2-slope/4)),double(top+s.width*mean)};
            cell.mean_stress[0][1]=double(reaction);
            top+=s.width*mean;
            if (owned.is_element(i))
              trial.cells.emplace(id,std::move(cell));
          }

        const auto wall_work=(effective+force)*(initial_wall+top-wall);
        if (friction)
          AssertThrow(fabsq(initial_wall+top-wall-2*control)<1.e-16,ExcInternalError());
        else
          AssertThrow(fabsq(2*effective-old_reaction-G*control/J)<1.e-5,ExcInternalError());
        trial.energy=double(energy);
        balance.prescribed_velocity_work=double(wall_work);
        balance.friction_work=double(work);
        balance.adjoint_defect=double(area_work-work);
        balance.storage_change=trial.energy-parent.energy;
        trial.energy_error=double(wall_work-energy+parent.energy-work);
        trial.rate_error=double(fabsq(slip/h-response.rate));
        trial.inventory_error=double(fabsq(inventory-2*response.traction*cut.compliance+cut.inventory));
        AssertThrow(trial.local_error<1.e-14 && trial.rate_error<1.e-14 && trial.inventory_error<1.e-18 &&
                    std::abs(trial.energy_error)<1.e-5 && work>=0 &&
                    fabsq(area_work-work)<=1.e-11*std::max(Real(1.e-12),work),ExcMessage("Section balance failed."));
        return trial;
      }
    };

    void write_rows(const StationarySection &s, const Values &stress, std::ostream &out, const unsigned int step)
    {
      const auto rows=s.phase_rows(stress);
      for (const auto row : rows)
        out << step << ' ' << decimal(row) << '\n';
    }

    void inspect(const StationarySection &s, const State &global, const std::string &name, const unsigned int step)
    {
      std::ofstream native(name+".native",std::ios::app), stations(name+".stations",std::ios::app);
      const auto &station=global.stations.front();
      for (const Real x : Values{station.age,station.slip,station.travel,station.rate,station.traction,station.midpoint_age,
                                 global.work,global.energy,global.energy_error,global.rate_error,global.inventory_error,
                                 global.local_error,global.cells.rbegin()->second.fields.back()})
        stations << decimal(x) << ' ';
      stations << '\n';
      Values stresses;
      for (const auto &[id,cell] : global.cells)
        for (unsigned int q=0; q<cell.samples.size(); ++q)
          {
            const auto &point=cell.samples[q];
            const auto ref=s.reference(id.get_coarse_cell_id(),q);
            native << decimal(ref.phase) << ' ' << decimal(ref.fraction) << ' ' << decimal(point.stress)
                   << ' ' << decimal(point.shear) << ' ' << decimal(point.signed_shear)
                   << ' ' << decimal(point.absolute_shear) << '\n';
            stresses.push_back(point.stress);
          }
      if (step==0 || step==4 || step>=7)
        {
          std::ofstream rows(name+".rows",std::ios::app);
          write_rows(s,stresses,rows,step);
        }
    }

    // The elastic branch is a slip path with no physical clock.
    double elapsed(const unsigned int step)
    {
      return step<=6 ? .25*step : 0.;
    }

    // Read back the production archive into local owners, then reassemble
    // it for inspection only. Verify every byte, including station clocks.
    State restore(const std::string &bytes,
                  const std::string &signature,
                  const unsigned int step,
                  State              local,
                  State              full,
                  MPI_Comm           comm)
    {
      unsigned int count=0;
      double time=0;
      Balance balance;
      local.restore(bytes,signature,count,time,balance);
      AssertThrow(count==step && time==elapsed(step),ExcInternalError());
      const auto gathered=Utilities::MPI::broadcast(comm,local.save(comm,signature,count,time,balance),0);
      AssertThrow(bytes==gathered,ExcMessage("Changed state on repartition."));
      full.restore(gathered,signature,count,time,balance);
      return full;
    }

    void verify(const std::string &name, MPI_Comm comm)
    {
      const auto s=read_section(name);
      const auto rank=Utilities::MPI::this_mpi_process(comm), ranks=Utilities::MPI::n_mpi_processes(comm);
      IndexSet owned(s.cells.size());
      for (unsigned int i=rank; i<s.cells.size(); i+=ranks)
        owned.add_index(i);
      owned.compress();
      Values stresses;
      for (const auto &cell : s.cells)
        for (const auto &native : cell.samples)
          stresses.push_back(native.stress);
      if (rank==0)
        {
          std::ofstream out(name+".rows");
          write_rows(s,Values(stresses.size()),out,100);
          write_rows(s,stresses,out,101);
        }
      if (name=="uniform" || name=="rounded" || name.find("converted")==0 || name=="rule8")
        {
          require_rejection([&]() {initialize(s,owned);},name=="uniform" ? "not affine" : "phase row");
          return;
        }
      if (name=="rule64")
        {
          // The Q4 rebalance happens to pass the raw phase threshold here.
          // It still cannot replace the Q8 rule in an existing checkpoint.
          initialize(s,owned);
          return;
        }
      const auto signature=s.signature(parameters);
      const auto local=initialize(s,owned);
      const auto initial=initialize(s,complete_index_set(s.cells.size()));
      const Displacement problem(s);
      const auto checkpoint=[&](const State &state, const unsigned int step, const Balance &balance)
      {
        return Utilities::MPI::broadcast(comm,state.save(comm,signature,step,elapsed(step),balance),0);
      };
      const auto origin=checkpoint(local,0,Balance());
      auto parent=restore(origin,signature,0,local,initial,comm);
      if (ranks==2)
        {
          // Rank one receives only intact flanks. Its contribution to c is
          // exactly zero. Positivity is a property of the complete cut.
          IndexSet partition(s.cells.size());
          for (unsigned int i=0; i<s.cells.size(); ++i)
            if (unsigned(s.cells[i].phase==std::array<Real,3>{})==rank)
              partition.add_index(i);
          partition.compress();
          AssertThrow(partition.n_elements()>0,ExcInternalError());
          const auto mixed=problem.gather(parent,problem.unit,owned,comm);
          const auto separate=problem.gather(parent,problem.unit,partition,comm);
          AssertThrow(fabsq(mixed.compliance/separate.compliance-1)<1.e-29 &&
                      fabsq(mixed.strain/separate.strain-1)<1.e-29,ExcInternalError());
        }

      const auto reject_identity=[&](const StationarySection &other)
      {
        unsigned int count=0;
        double time=0;
        Balance balance;
        require_rejection([&]() {parent.restore(origin,other.signature(parameters),count,time,balance);},"layout");
      };
      auto changed=s;
      changed.cells[s.cells.size()/2].phase[0]+=1.e-22;
      reject_identity(changed);
      changed=s;
      changed.origin+=s.width;
      reject_identity(changed);
      changed=s;
      changed.cells[s.cells.size()/2].previous[1]+=1.e-22;
      reject_identity(changed);
      if (name=="matched64")
        {
          reject_identity(read_section("rule64"));
          require_rejection([&]() {parent=initialize(read_section("converted64"),owned);},"phase row 404");
        }
      require_rejection([&]() {s.initialize(owned,law,2*compression,1.e-10,5.e-10);},"integrated compliance");
      AssertThrow(parent.save(MPI_COMM_SELF,signature,0,0.,Balance())==origin,ExcInternalError());

      std::ofstream differences(rank==0 ? name+".fd" : "/dev/null");
      const Real motion=strtoflt128(".000965",nullptr);
      const Values control{0,0,0,0,0,motion,-3*motion,9*s.slip/10,s.slip,1000001*s.slip/1000000};
      std::string bytes=origin;
      for (unsigned int step=0; step<control.size(); ++step)
        {
          if (step!=0)
            {
              if (step==7)
                parent=initial; // Separate reversible elastic branch.
              if (step==5)
                {
                  const auto before=parent.save(MPI_COMM_SELF,signature,4,1.,Balance());
                  std::ostringstream discard;
                  Balance discarded;
                  problem.step(parent,owned,comm,true,motion/2,discard,discarded);
                  AssertThrow(parent.save(MPI_COMM_SELF,signature,4,1.,Balance())==before,ExcInternalError());
                }
              Balance balance;
              const auto next=problem.step(parent,owned,comm,step<7,control[step],differences,balance);
              if (rank==0)
                std::ofstream(name+".balance",std::ios::app) << std::setprecision(17)
                    << balance.prescribed_velocity_work << ' ' << balance.storage_change << ' '
                    << balance.friction_work << ' ' << balance.adjoint_defect << '\n';
              bytes=checkpoint(next,step,balance);
              parent=restore(bytes,signature,step,local,initial,comm);
            }
          if (rank==0)
            inspect(s,parent,name,step);

          if (step==0 || step==5 || step==7)
            {
              const auto path=name+"."+std::to_string(step);
              if (ranks==1)
                std::ofstream(path,std::ios::binary) << bytes;
              else
                {
                  std::ifstream in("serial/"+path,std::ios::binary);
                  const std::string saved((std::istreambuf_iterator<char>(in)),{});
                  AssertThrow(!saved.empty(),ExcMessage("Missing serial archive."));
                  const auto previous=restore(saved,signature,step,local,initial,comm);
                  std::ostringstream discard;
                  Balance resumed;
                  const auto continued=problem.step(previous,owned,comm,step!=7,control[step+1],discard,resumed);
                  const auto restored=restore(checkpoint(continued,step+1,resumed),signature,step+1,local,initial,comm);
                  if (rank==0)
                    inspect(s,restored,name+".resumed",step+1);
                }
            }
        }
      AssertThrow(s.signature(parameters)==signature,ExcInternalError());
    }
  }

  template <int dim>
  class SectionCheck : public Interface<dim>, public SimulatorAccess<dim>
  {
    public:
      std::pair<std::string,std::string> execute(TableHandler &) override
      {
        if constexpr (dim==2)
          for (const auto name : {"converted64","uniform","rounded","rule8","rule64","converted8",
                                 "matched8","matched64","matched4_8","matched4_64"})
            {
              this->get_pcout() << "   Checking " << name << std::endl;
              verify(name,this->get_mpi_communicator());
            }
        return {"Invariant section","passed"};
      }
  };
  ASPECT_REGISTER_POSTPROCESSOR(SectionCheck,"invariant section check","Check a solved native stationary section.")
}
