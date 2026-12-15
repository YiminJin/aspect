/* Private elastic Q2 section, SI. The only time-dependent internal
 * coordinates are the recoverable slip integral and one uniform age. */
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace slab
{
  constexpr double G = 1.e6, height = .5;
  struct MaterialState
  {
    double slip, age, wall;
  };

  struct Endpoint
  {
    MaterialState state;
    double reaction, instantaneous_rate;
  };

  struct Step
  {
    Endpoint end;
    double rate, traction, midpoint_age;
  };

  inline double age(const double parent, const double velocity, const double dt)
  {
    const double x=std::abs(velocity)*dt/.001;
    return parent*std::exp(-x)+dt*(x==0. ? 1. : -std::expm1(-x)/x);
  }

  inline double friction(const double velocity, const double theta)
  {
    return 3.*std::asinh(velocity/.0002*std::exp((.06+.01*std::log(.1*theta))/.015));
  }

  struct Cell
  {
    std::array<double,3> damage;
    double constant, slope;

    double phase(const double x) const
    {
      const double r=(x+1.)/2.;
      return damage[0]*(1.-r)*(1.-r)+2.*damage[1]*r*(1.-r)+damage[2]*r*r;
    }

    // Return F and 1-F independently for nearly intact or fully damaged material.
    std::array<double,2> fractions(const double x) const
    {
      const double d=phase(x), a=24.*d*(1.+d), b=(1.-d)*(1.-d);
      return {a/(a+b),b/(a+b)};
    }

    // Engineering component of Z for unit mean effective shear divided by G.
    double shape(const double x) const
    {
      return constant+slope*x;
    }
  };

  struct Section
  {
    double compliance_length=0.;
    std::vector<Cell> cells;
    std::array<double,8> nodes, weights;

    void solve_moments()
    {
      long double total=0.;
      for (auto &cell : cells)
        {
          long double m0=0.,m1=0.,m2=0.;
          for (unsigned int q=0; q<nodes.size(); ++q)
            {
              const auto x=nodes[q];
              const double w=weights[q]*cell.fractions(x)[1];
              m0+=w;
              m1+=w*x;
              m2+=w*x*x;
            }
          // Q2 displacement variations test both stress moments.
          const long double det=m0*m2-m1*m1;
          if (!(det>0.))
            throw std::domain_error("Singular cell requires separate equilibrium constraints");
          cell.constant=m2/det;
          cell.slope=-m1/det;
          for (unsigned int q=0; q<nodes.size(); ++q)
            total+=weights[q]*cell.fractions(nodes[q])[0]*cell.shape(nodes[q]);
        }
      compliance_length=total*height/cells.size();
      if (!(compliance_length>0.))
        throw std::domain_error("An immobile section has no free slip coordinate");
    }

    // The shear is obtained from equilibrium, before inverting the
    // instantaneous law. This call neither advances nor modifies age.
    Endpoint equilibrium(const MaterialState &state) const
    {
      const double f=G*((state.wall-state.slip)/height-state.slip/compliance_length);
      const double speed=.0002*std::sinh(f/3.)*std::exp(-4.)/std::pow(.1*state.age,2./3.);
      return {state,f,speed};
    }

    Step advance(const MaterialState &old, const double dt, const double wall, const bool resistive) const
    {
      const double half=dt/2., midpoint=(old.wall+wall)/2.;
      const double load=G*((midpoint-old.slip)/height-old.slip/compliance_length);
      const double stiffness=half*G*(1./height+1./compliance_length);
      auto rate=load/stiffness;
      if (resistive)
        {
          double lower=std::min(0.,rate), upper=std::max(0.,rate);
          for (unsigned int i=0; i<90; ++i)
            {
              rate=(lower+upper)/2.;
              if (stiffness*rate+friction(rate,age(old.age,rate,half))>load)
                upper=rate;
              else
                lower=rate;
            }
        }
      const double theta=resistive ? age(old.age,rate,half) : old.age;
      const double force=resistive ? friction(rate,theta) : 0.;
      const MaterialState accepted
      {
        old.slip+dt *rate,resistive ? age(old.age,rate,dt) : old.age,wall
      };
      auto end=equilibrium(accepted);
      if (!resistive)
        {
          // With no resistance the rate follows the imposed wall rate.
          end.reaction=0.;
          end.instantaneous_rate=(wall-old.wall)/dt*compliance_length/(height+compliance_length);
        }
      return {end,rate,force,theta};
    }

    // Recover from the affine total strain and independent reaction at
    // any site. Keep the locked part accurate when F rounds to one.
    std::array<double,3> fields(const Cell &cell, const double x, const Endpoint &endpoint) const
    {
      const double effective=cell.shape(x)*endpoint.state.slip/compliance_length;
      const auto fraction=cell.fractions(x);
      return {effective+endpoint.reaction/G, fraction[0] *effective,
              endpoint.reaction+G *fraction[1] *effective
             };
    }
  };
}
