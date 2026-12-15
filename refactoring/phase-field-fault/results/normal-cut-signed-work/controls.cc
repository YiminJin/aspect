/* Signed section controls independent of FE quadrature and MPI. */
#include "arithmetic.h"
#include <iostream>

using namespace aspect::GrowingFault::precision;

int main()
{
  const Real G=Real(80000000000LL)/3, h=Real(1)/16, m=2*G*60000/(Real(85000000)*85000000);
  const auto p=predict(0,0,0,Real(1)/4,m,G,h);
  const auto other=predict(0,0,0,Real(1)/8,m,G,h);
  for (int test=0; test<6; ++test)
    {
      const Real slope1=p.mobility,slope2=test==4 ? other.mobility : slope1;
      const Real sign=test==1 ? -1 : 1;
      const Real u=sign*slope1*17500000;
      const Real v=test==2 ? -u : sign*slope2*37500000;
      const Real C=test==5 ? 0 : (slope1+slope2)/16;
      const Real b=test==3 ? Real(1)/1000000000000LL : (u+v)/16;
      const auto sol=balance(b,C,1,h);
      const Real q1=u-slope1*sol.force;
      const Real q2=v-slope2*sol.force;
      std::cout << test;
      for (const Real value:{b,C,sol.speed,sol.force,sol.slope,q1,q2,2*h*sol.speed*sol.force})
        std::cout << ' ' << decimal(value);
      std::cout << '\n';
    }
}
