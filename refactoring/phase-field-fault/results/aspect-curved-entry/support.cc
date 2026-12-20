/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#include "entry.h"
#include <deal.II/fe/fe_q.h>
#include <iostream>

namespace aspect::Entry
{
  void measure(double slope, unsigned int strike, unsigned int normal)
  {
    Grid lines;
    constexpr double h=.0625/3, G=80.e9/3, c=85.e6, S=82.e6;
    for (int d=0; d<2; ++d)
      for (int i=-(d ? 12 : 18); i<=(d ? 12 : 18); ++i)
        lines[d].push_back(i*h);

    Geometry map(lines,slope,strike,normal,true);
    const auto &rule=map.rule;
    const auto &x=lines[0], &y=lines[1];
    const auto &hits=map.support[36*11+28];
    Stage::Values damage(36*24*9);
    damage[3822]=.05;
    const auto positive=map.formed(damage);

    std::vector<long double> capacity(rule.cuts.size());
    std::array<long double,9> bubble {}, affine {};
    const FE_Q<2> fe(2);
    const auto &nodes=fe.get_unit_support_points();
    const auto center=std::find(nodes.begin(),nodes.end(),Point<2>(.5,.5))-nodes.begin();
    for (const auto &q : rule.samples.at(
    {
      {
        x[28],y[11]
        }
      }))
    {
      const auto k=q.cut;
      const auto N=GrowingFault::section_basis(q.unit);
      const GrowingFault::CohesiveCompliance law(.05*N[6],2*G*60000/(c*c));
      capacity[k]+=q.dr*map.R[q.index]*map.R[q.index]*law.F/G;
      const auto &t=map.tangent[k];
      const Tensor<1,2> n({-t[1],t[0]});
      // The Q2 centre value is (S/G)*h/4. The gradient here is in unit coordinates.
      const auto gradient=fe.shape_grad(center,q.unit);
      const auto Z=(t[0]*(gradient*n)+n[0]*(gradient*t))/4;
      const auto weight=q.dr*rule.cuts[k].ds*9*(S/c)*(S/c)/(h*h);
      for (unsigned int i=0; i<9; ++i)
        {
          bubble[i]+=weight*N[i]*Z*Z;
          affine[i]+=weight*N[i]*map.cosine[k]*map.cosine[k];
        }
    }

    std::cout << slope << ' ' << strike << ' ' << normal << ' ' << rule.cuts.size()
              << ' ' << rule.n_samples << ' ' << map.prefix;
    for (const auto &row :
    {
      bubble,affine
    })
    for (const auto v : row)
      std::cout << ' ' << 1-v;
    for (unsigned int k=0; k<rule.cuts.size(); ++k)
      {
        const auto &foot=rule.cuts[k].position;
        const auto t=map.tangent[k];
        bool clipped=x[28]<foot[0] && foot[0]<x[29];
        if (t[1]!=0)
          {
            const double a=foot[1]+(foot[0]-x[28])*t[0]/t[1];
            const double b=foot[1]+(foot[0]-x[29])*t[0]/t[1];
            clipped=std::min(y[12],std::max(a,b))>std::max(y[11],std::min(a,b));
          }
        AssertThrow(clipped==positive[k] && clipped==(capacity[k]>0) &&
                    clipped==std::binary_search(hits.begin(),hits.end(),k),ExcInternalError());
        if (clipped)
          std::cout << ' ' << k;
      }
    std::cout << std::endl;
  }
}

int main()
{
  std::cout << std::setprecision(17);
  aspect::Entry::measure(0,6,4);
  for (const auto slope :
  {
    .08,-.08
  })
  for (const auto strike :
  {
    6,8
  })
  for (const auto normal :
  {
    4,6,8
  })
  aspect::Entry::measure(slope,strike,normal);
}
