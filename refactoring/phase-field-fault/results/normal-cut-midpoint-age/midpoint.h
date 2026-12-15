/* Station response and nonlocal derivative at fixed phase. The cut
 * identity row has the negative derivative of force with respect to z. */
#pragma once
namespace aspect::GrowingFault::station
{
  using precision::Real;
  using Index=dealii::types::global_dof_index;

  struct Aging
  {
    Real age, speed_derivative;
  };

  inline Aging advance(const Real age, const Real speed, const Real h)
  {
    const Real x=h*fabsq(speed)*1000000;
    const Real decay=expq(-x);
    const Real mean=x==0 ? 1 : -expm1q(-x)/x;
    // Symmetric derivative of the cusp at rest. Expand the difference
    // quotient for very small signed returns.
    const Real derivative=x<1.e-7 ? -Real(1)/2+x*(Real(1)/3+x*(-Real(1)/8+x/30))
                                   : (decay-mean)/x;
    const Real dx=speed==0 ? 0 : copysignq(h*1000000,speed);
    return {age*decay+h*mean,dx*(-age*decay+h*derivative)};
  }

  struct Resistance
  {
    Real speed, age;
  };

  // Instantaneous signed A at 70 MPa. R_v is in Pa s/m, R_T in Pa/s.
  inline Resistance partials(const Real speed, const Real age)
  {
    const Real scale=expq(-(Real(3)/4+logq(age)/100)*10000/137)/500000;
    const Real norm=hypotq(speed,scale);
    return {959000/norm+Real(42031734)/10,700000*speed/(norm*age)};
  }

  struct Midpoint
  {
    const bool coupled=bool(std::ifstream("coupled"));
    std::vector<precision::Solution> response;
    std::vector<double> midpoint_ages;
    std::vector<Real> sensitivity;
    // Local pieces of ∂δI/∂z. The existing border assembly sums over ranks.
    std::vector<std::map<Index,double>> gradients;
    std::map<std::pair<Index,Index>,double> age_border;

    template <class Sections, class Law>
    void solve(const Sections &integrals, const Law &law, const Real h, const bool linearize)
    {
      const auto &ages=law.ages_in_seconds();
      response.resize(ages.size());
      midpoint_ages.resize(ages.size());
      sensitivity.resize(ages.size());
      for (unsigned int i=0; i<ages.size(); ++i)
        {
          const auto &section=integrals[i];
          const Real d=accepted.empty() ? section.native_difference : Real(accepted[i][1])+accepted[i][2];
          const Real b=(d+section.delta_I)/h;
          const auto stage=response[i]=precision::balance(b,section.c/h,ages[i],h);
          const auto mid=advance(ages[i],stage.speed,h);
          AssertThrow(finiteq(stage.speed) && finiteq(mid.age) && mid.age>0,ExcInternalError());
          midpoint_ages[i]=mid.age;
          if (linearize)
            {
              const auto r=partials(stage.speed,mid.age);
              const Real denominator=h+section.c*(r.speed+r.age*mid.speed_derivative);
              AssertThrow(denominator>0 && finiteq(denominator),ExcInternalError());
              sensitivity[i]=mid.speed_derivative/denominator;
            }
        }
    }

    template <class System, class Columns, class Evaluation>
    void add_age_derivative(const System &s, const Columns &data, Evaluation &evaluation)
    {
      age_border.clear();
      if (!coupled)
        return;
      for (unsigned int k=0; k<data.x.size(); ++k)
        {
          const auto r=partials(precision::sections().stage[k].speed,data.age[k]);
          const Real factor=r.age/(1+precision::sections().moments[k].C*r.speed);
          const auto &x=data.labels;
          const unsigned int right=std::lower_bound(x.begin(),x.end(),data.x[k])-x.begin();
          const auto add=[&](const unsigned int i, const double weight)
          {
            const double coefficient=weight*factor*sensitivity[i];
            for (const auto &[j,gradient]:gradients[i])
              age_border[{s.n+k,j}]-=coefficient*gradient;
          };
          if (right==0 || right==x.size())
            add(right==0 ? 0 : right-1,1.);
          else
            {
              const double fraction=(data.x[k]-x[right-1])/(x[right]-x[right-1]);
              add(right-1,1.-fraction);
              add(right,fraction);
            }
        }
      for (const auto &[ij,value]:age_border)
        evaluation.jacobian[{ij.first,ij.second}]+=value;
    }
  };
}
