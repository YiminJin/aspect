/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#ifndef aspect_test_section_specimen_h
#define aspect_test_section_specimen_h

#include "normal_sections.h"
#include <deal.II/base/quadrature_lib.h>

namespace aspect::Probe
{
  using namespace NormalSections;

  constexpr double ell=.0625, G=80.e9/3, shear=82.e6, cohesion=85.e6, density=60000.;
  const std::vector<double> joins {-4*ell,-1.5*ell,1.5*ell,4*ell};

  Graph graph(const double alpha, const bool turn_back=false)
  {
    constexpr double length=2.5*ell;
    const auto at=[=](const double x)
    {
      const double a=turn_back && x>1.5*ell ? -alpha : alpha;
      const double b=std::clamp((std::abs(x)-1.5*ell)/length,0.,1.);
      const double sign=(x<0 ? -1 : 1);
      return Graph::Jet {sign*16*a *length *b *b *b *(1./3-b/2+b *b/5),
                         16*a *b *b *(1-b) *(1-b),
                         sign*32*a *b *(1-b) *(1-2*b)/length
                        };
    };
    // max |b(1-b)(1-2b)| = sqrt(3)/18 and g² >= 1.
    const double height=16*std::abs(alpha)*length/30;
    const double second=32*std::abs(alpha)*std::sqrt(3)/(18*length);
    return {at,joins,1-second *(4*ell+height)};
  }

  using Rule = std::vector<Section>;

  void check_geometry()
  {
    const auto folded=graph(.32);
    const auto v=folded.at((1.5+2.5*(3-std::sqrt(3))/6)*ell);
    AssertThrow(1-v.second*(4*ell-v.height)/(1+v.slope*v.slope)<0,ExcInternalError());
    const Grid box
    {
      { {-.375,0.,.375}, {-.25,0.,.25}
      }
    };
    bool rejected=false;
    try
      {
        panels(box,folded,true,8,4);
      }
    catch (const ExceptionBase &)
      {
        rejected=true;
      }
    AssertThrow(rejected && graph(.08).minimum_jacobian>.595,ExcInternalError());

    const Grid square
    {
      { {-1.,0.,1.}, {-1.,0.,1.}
      }
    };
    const Tensor<1,2> horizontal({1.,0.}), vertical({0.,1.});
    const auto h=clip(square,Point<2>(0.,-.5),horizontal);
    const auto d=clip(square,Point<2>(.5,0.),vertical);
    AssertThrow(h.size()==2 && h[0].cell==0 && h[1].cell==1 &&
                d.size()==2 && d[0].cell==1 && d[1].cell==3,ExcInternalError());
    const auto diagonal=(horizontal+vertical)/std::sqrt(2.);
    const auto hit=clip(square,Point<2>(),diagonal);
    const auto near=clip(square,Point<2>(0.,1.e-10),diagonal);
    AssertThrow(hit.size()==2 && hit[0].cell==0 && hit[1].cell==3 &&
                near.size()==3 && near[1].cell==2 &&
                std::abs(near[1].hi-near[1].lo-std::sqrt(2.)*1.e-10)<1.e-15,ExcInternalError());
    const auto face=clip(square,Point<2>(),vertical);
    AssertThrow(face.size()==2 && face[0].cell==1 && face[0].other==0 &&
                face[1].cell==3 && face[1].other==2,ExcInternalError());
  }

  // Use the branch's direct horizontal construction as a separate FE input.
  Rule horizontal_rule(const Grid &grid)
  {
    const StationaryCuts direct(grid,QGauss<1>(4),joins);
    const auto edges=panels(grid,graph(0),false,8,4);
    Rule out;
    for (unsigned int i=0; i<direct.cuts.size(); ++i)
      {
        const auto &k=direct.cuts[i];
        out.push_back({edges.at(i/8),i%8,k.position,Tensor<1,2>({1.,0.}),Tensor<1,2>({0.,1.}),k.ds,0.,{},{}});
      }
    const auto &x=grid[0], &y=grid[1];
    for (const auto &[corner,points] : direct.samples)
      {
        const unsigned int i=std::lower_bound(x.begin(),x.end(),corner[0])-x.begin();
        const unsigned int j=std::lower_bound(y.begin(),y.end(),corner[1])-y.begin();
        for (const auto &q : points)
          {
            auto &s=out.at(q.cut);
            const unsigned int node=s.samples.size()%4;
            AssertThrow(j==q.segment && q.index==q.cut*4*(y.size()-1)+s.samples.size(),ExcInternalError());
            if (node==0)
              s.spans.push_back({y[j],y[j+1],static_cast<unsigned int>(j*(x.size()-1)+i),numbers::invalid_unsigned_int});
            const double z=y[j]+(y[j+1]-y[j])*q.unit[1];
            s.samples.push_back({j,node,Point<2>(s.foot[0],z),q.unit,z,q.dr,1.});
          }
      }
    return out;
  }

  void require_same(const Section &a, const Section &b)
  {
    AssertThrow(a.panel.left==b.panel.left && a.panel.right==b.panel.right &&
                a.panel.strike_order==b.panel.strike_order && a.panel.normal_order==b.panel.normal_order &&
                a.node==b.node && a.foot==b.foot && a.tangent==b.tangent && a.normal==b.normal &&
                a.ws==b.ws && a.curvature==b.curvature && a.spans.size()==b.spans.size() &&
                a.samples.size()==b.samples.size(),ExcMessage("Section changed in common prefix."));
    for (unsigned int j=0; j<a.spans.size(); ++j)
      {
        const auto &u=a.spans[j], &v=b.spans[j];
        AssertThrow(u.cell==v.cell && u.lo==v.lo && u.hi==v.hi,ExcInternalError());
      }
    for (unsigned int j=0; j<a.samples.size(); ++j)
      {
        const auto &u=a.samples[j], &v=b.samples[j];
        AssertThrow(u.span==v.span && u.node==v.node && u.z==v.z && u.wz==v.wz &&
                    u.J==v.J && u.point==v.point && u.unit==v.unit,ExcInternalError());
      }
  }

  unsigned int check_prefix(const Grid &grid, const Rule &full)
  {
    Rule partial;
    auto restricted=graph(.08);
    restricted.at=[](const double x)
    {
      AssertThrow(x<=joins[2],ExcMessage("Read beyond common prefix."));
      return graph(.08).at(x);
    };
    const auto edges=panels(grid,graph(.08),true,8,4);
    for (const auto &p : edges)
      if (p.right<=joins[2])
        append(partial,grid,restricted,p);
    const unsigned int count=partial.size();
    for (unsigned int i=0; i<count; ++i)
      require_same(partial[i],full.at(i));
    for (const auto &p : edges)
      if (p.left>=joins[2])
        append(partial,grid,graph(.08),p);
    AssertThrow(count>0 && count<full.size() && partial.size()==full.size(),ExcInternalError());
    for (unsigned int i=0; i<full.size(); ++i)
      require_same(partial[i],full[i]);

    const auto alternate=graph(.08,true);
    partial.clear();
    for (const auto &p : panels(grid,alternate,true,8,4))
      append(partial,grid,alternate,p);
    AssertThrow(partial.back().foot[1]!=full.back().foot[1],ExcInternalError());
    for (unsigned int i=0; i<count; ++i)
      require_same(partial.at(i),full[i]);
    return count;
  }
}

#endif
