/* Private stage equations in aspect::GrowingFault::Growth. SI throughout. */
namespace TR
{
  const long double gamma=2-std::sqrt(2.L);
  const long double alpha=gamma/2;
  const long double beta=1/(2*(2-gamma));

  // Only the state at n and the converged internal stage enter these bases.
  // A proposed intact station in Problem::select has the right-limit data.
  struct Base
  {
    long double slip, age, travel;

    Base(const RateAndStateFriction &law,
         const Station             &incoming,
         const Station             *internal,
         const long double          dt)
    {
      const auto ageing=[&](const Station &s)
      {
        return 1-std::abs(s.rate)*s.age/law.slip_distance;
      };
      const auto w=(internal ? beta : alpha)*dt;
      slip=incoming.slip+w*(incoming.rate+(internal ? internal->rate : 0));
      age=incoming.age+w*(ageing(incoming)+(internal ? ageing(*internal) : 0));
      travel=incoming.travel+w*(std::abs(incoming.rate)+(internal ? std::abs(internal->rate) : 0));
      AssertThrow(age>0,ExcMessage("Nonpositive TR-BDF2 age base."));
    }
  };

  struct Response
  {
    long double age, force, slope;
  };

  long double reference_speed(const RateAndStateFriction &law, const long double age)
  {
    const auto state=std::log(age*law.reference_speed/law.slip_distance);
    return 2*law.reference_speed*std::exp(-(law.reference_coefficient+law.evolution_effect*state)/law.direct_effect);
  }

  Response resistance(const Problem &p, const Base &base, long double h, long double speed)
  {
    const auto &law=p.law;
    const auto z=h*std::abs(speed)/law.slip_distance;
    const auto age=(base.age+h)/(1+z);
    const auto scale=reference_speed(law,age);
    const auto force=law.damping*speed+p.compression*law.direct_effect*std::asinh(speed/scale);
    // V d(log theta)/dV = -z/(1+z), including the continuous limit at zero.
    const auto slope=law.damping+p.compression*(law.direct_effect-law.evolution_effect*z/(1+z))/std::hypot(speed,scale);
    return {age,force,slope};
  }

  // Bracket in log speed. At fixed base the signed equation is odd.
  // Rebuild all physical quantities from the same base on each evaluation.
  long double solve(const Problem          &p,
                    const Base             &base,
                    const long double       h,
                    const StationaryMoments &moments,
                    Station                &station)
  {
    const long double C=moments.compliance;
    const long double target=moments.strain-base.slip;
    const auto scale=reference_speed(p.law,base.age+h);
    long double left=0, right=std::asinh(std::abs(target)/((h+p.law.damping*C)*scale));
    long double x=C==0 ? right : std::min(right,std::abs(target)/(C*p.compression*p.law.direct_effect));
    for (unsigned int k=0; k<60; ++k)
      {
        const auto speed=scale*std::sinh(x);
        const auto values=resistance(p,base,h,speed);
        const auto error=h*speed+C*values.force-std::abs(target);
        if (std::abs(error)<=2.e-14L*std::abs(target))
          {
            AssertThrow(values.slope>0,ExcMessage("Nonpositive implicit rate slope."));
            station.rate=std::copysign(speed,target);
            station.resistance=std::copysign(values.force,target);
            station.age=values.age;
            station.slip=base.slip+h*station.rate;
            station.travel=base.travel+h*speed;
            return p.system.G*(C+h/values.slope);
          }
        (error<0 ? left : right)=x;
        const auto trial=x-error/((h+C*values.slope)*std::hypot(speed,scale));
        x=left<trial && trial<right ? trial : (left+right)/2;
      }
    AssertThrow(false,ExcMessage("TR-BDF2 section failed to converge."));
    return 0;
  }

  // Wall, frictional and radiated powers per unit thickness. The cosine
  // projects the Cartesian lifting onto the local plane of each section.
  Field power(const Problem &p, const SectionEquilibrium &state, const Entry::Indices &offsets)
  {
    const auto &grid=p.layout.lines;
    const long double area=(grid[0].back()-grid[0].front())*(grid[1].back()-grid[1].front());
    Field result(3);
    result[0]=p.rate*area*state.shear/p.system.G;
    for (const auto &station : state.stations)
      {
        const auto length=p.layout.rule.cuts[station.cut].ds;
        const auto damping=p.law.damping*station.rate;
        result[1]+=length*(station.resistance-damping)*station.rate;
        result[2]+=length*damping*station.rate;
      }
    for (const auto &element : p.elements)
      for (const auto &point : element.points)
        {
          const auto k=point.shape->cut;
          const auto j=p.slot[k];
          if (j==numbers::invalid_unsigned_int)
            continue;
          const int index=&state==&p.old.endpoint ? p.inherited[j] : int(j);
          if (index>=0)
            result[0]-=p.rate*point.shape->dr*p.layout.rule.cuts[k].ds*p.map.cosine[k]*
                       state.local[offsets[index]+point.normal];
        }
    return result;
  }

  Field work(const Problem &p, const StationaryGrowth &pair, const bool partial)
  {
    const auto dt=pair.endpoint.time-p.old.endpoint.time;
    const auto start=power(p,p.old.endpoint,p.old_first);
    const auto middle=power(p,pair.midpoint,p.first);
    const auto end=power(p,pair.endpoint,p.first);
    Field result(3);
    for (unsigned int i=0; i<3; ++i)
      result[i]=dt*((partial ? alpha : beta)*(start[i]+middle[i])+(partial ? 0 : alpha*end[i]));
    return result;
  }
}
