// Independent modal DG solution for the outgoing half of the two-cell
// affine-stress patch. The specified incoming rock retains its reservoir
// stress. Its polynomial inflow differs from the recovered interior stress.
#ifndef _aspect_tests_dg_stress_patch_reference_h
#define _aspect_tests_dg_stress_patch_reference_h

#include <array>
#include <deal.II/base/quadrature_lib.h>

namespace stress_patch
{
  using namespace dealii;
  using Modes = std::array<double,18>;

  inline double basis(const int i, const double x)
  {
    return i==0 ? 1. : i==1 ? x : (3.*x*x-1.)/2.;
  }

  inline double value(const Modes &u, const int cell, const double x, const double y)
  {
    double result = 0.;
    for (int i=0; i<3; ++i)
      for (int j=0; j<3; ++j)
        result += u[9*cell+3*i+j]*basis(i,x)*basis(j,y);
    return result;
  }

  inline Modes endpoint(const unsigned int component, const double dt, const double recovered_origin)
  {
    const double h = dt/2.;
    const double slope = component<2 ? .3*(1.-h)/(1.+h) : 0.;
    Modes u {};
    for (int k=0; k<2; ++k)
      {
        u[9*k] = recovered_origin+slope*(.25+.5*k);
        u[9*k+3] = .25*slope;
      }
    const QGauss<1> quad(5);
    const auto derivative = [&](const Modes &v, const double time)
    {
      Modes result {};
      const auto reservoir = [&](const double x)
      {
        return component==2 ? .05 : (component==0 ? .4 : -.2)+.3*(x-8.*time);
      };
      for (int k=0; k<2; ++k)
        for (int i=0; i<3; ++i)
          for (int j=0; j<3; ++j)
            {
              double moment=0.;
              for (unsigned int a=0; a<quad.size(); ++a)
                {
                  const double z=2.*quad.point(a)[0]-1., w=quad.weight(a);
                  const double x=.5*k+.25*(1.+z), uy=.4*x;
                  // Strong form on each cell with upwind jumps at the
                  // left and bottom faces. Divide by the diagonal modal mass.
                  const double left = k==0 ? reservoir(0.) : value(v,0,1.,z);
                  moment += w*(16.*basis(i,-1.)*basis(j,z)*(left-value(v,k,-1.,z))+
                               uy*basis(i,z)*basis(j,-1.)*(reservoir(x)-value(v,k,z,-1.)));
                  for (unsigned int b=0; b<quad.size(); ++b)
                    {
                      const double t=2.*quad.point(b)[0]-1.;
                      double adv=0.;
                      for (int m=0; m<3; ++m)
                        for (int n=0; n<3; ++n)
                          {
                            const double dx=m==0 ? 0. : m==1 ? 1. : 3.*z;
                            const double dy=n==0 ? 0. : n==1 ? 1. : 3.*t;
                            adv += v[9*k+3*m+n]*(32.*dx*basis(n,t)+2.*uy*basis(m,z)*dy);
                          }
                      moment -= w*quad.weight(b)*basis(i,z)*basis(j,t)*adv;
                    }
                }
              result[9*k+3*i+j]=(2*i+1)*(2*j+1)*moment;
            }
      return result;
    };
    const unsigned int steps=std::ceil(h*(16.+.4)/.1);
    const double sub=h/steps;
    for (unsigned int n=0; n<steps; ++n)
      {
        const auto start=u;
        const double t=h+n*sub;
        auto L=derivative(u,t);
        for (unsigned int i=0; i<u.size(); ++i) u[i]+=sub*L[i];
        L=derivative(u,t+sub);
        for (unsigned int i=0; i<u.size(); ++i) u[i]=.75*start[i]+.25*(u[i]+sub*L[i]);
        L=derivative(u,t+.5*sub);
        for (unsigned int i=0; i<u.size(); ++i) u[i]=(start[i]+2.*(u[i]+sub*L[i]))/3.;
      }
    return u;
  }
}
#endif
