/* Private elastic section arithmetic. Same physical constants as the
 * supplied fixture. No dependence on the mesh or on ASPECT's vector layout. */
#pragma once
#include <quadmath.h>
#include <stdexcept>
#include <string>

namespace aspect::GrowingFault::precision
{
  using Real = __float128;

  inline std::string decimal(const Real value)
  {
    char buffer[80];
    quadmath_snprintf(buffer,sizeof(buffer),"%.36Qg",value);
    return buffer;
  }

  struct Point
  {
    Real fraction, mobility, free_rate, twice_predictor, driving_factor;
    Real rate(const Real reaction) const
    {
      return free_rate-mobility*reaction;
    }
  };

  inline Point predict(const Real stress, const Real shear, const Real gamma,
                       const Real d, const Real m, const Real G, const Real h)
  {
    const Real num=m*d*(1+d), intact=(1-d)*(1-d), den=num+intact;
    const Real F=num/den;
    const Real free=(num*(stress/G+gamma)-intact*shear)/(den*h);
    return {F,F/(G*h),free,free+F*gamma/h,m*(1+3*d)*(1-d)/(den*den)};
  }

  struct Solution
  {
    Real speed, force, slope;
  };

  // Signed A at 70 MPa. The denominator is 1+C R' including the
  // midpoint age derivative. Newton is bracketed between zero and |b|.
  inline Solution balance(const Real b, const Real C, const Real age, const Real h)
  {
    const Real damping=Real(42031734)/10;
    const Real direct=Real(137)/10000;
    const Real scale=959000;
    if (C<0 || age<=0)
      throw std::domain_error("Invalid cut mobility or age");
    Real lo=0, hi=fabsq(b), v=0;
    for (unsigned int iteration=0; iteration<192; ++iteration)
      {
        const Real z=v*h*1000000, decay=expq(-z);
        const Real average=z==0 ? 1 : -expm1q(-z)/z;
        const Real theta=age*decay+h*average;
        const Real change=-age*z*decay+h*(decay-average);
        const Real k=500000*expq((Real(3)/4+logq(theta)/100)/direct);
        const Real f=scale*asinhq(k*v)+damping*v;
        const Real derivative=damping+(scale+700000*change/theta)*k/hypotq(1,k*v);
        const Real error=v+C*f-fabsq(b), denom=1+C*derivative;
        if (fabsq(error)<=32*ldexpq(1,-112)*fabsq(b) || C==0)
          {
            if (C==0 && v!=hi)
              {
                v=hi;
                continue;
              }
            return {copysignq(v,b),copysignq(f,b),derivative/denom};
          }
        (error>0 ? hi : lo)=v;
        const Real next=v-error/denom;
        v=next>lo && next<hi ? next : (lo+hi)/2;
      }
    throw std::runtime_error("Binary128 signed return exceeded its iteration bound");
  }
}
