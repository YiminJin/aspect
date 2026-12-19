/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#include "normal_sections.h"
#include <deal.II/base/quadrature_lib.h>

namespace aspect::NormalSections
{
  namespace
  {
    // As in StationaryCuts, group coincidences on a coordinate scale,
    // independent of mesh size. Preserve original endpoints. The tolerance
    // covers subtraction, normalization and the last bisection ulps.
    double roundoff(const Grid &lines)
    {
      double scale=0;
      for (const auto &axis : lines)
        scale+=std::abs(axis.front())+std::abs(axis.back());
      return 32*std::numeric_limits<double>::epsilon()*scale;
    }

    std::vector<double> split(const std::vector<double> &edges,
                              std::vector<double>        events,
                              const double              tolerance)
    {
      std::sort(events.begin(),events.end());
      auto event=events.begin();
      std::vector<double> result {edges.front()};
      for (unsigned int i=1; i<edges.size(); ++i)
        {
          while (event!=events.end() && *event<edges[i])
            {
              if (*event>result.back()+tolerance && *event<edges[i]-tolerance)
                result.push_back(*event);
              ++event;
            }
          result.push_back(edges[i]);
        }
      return result;
    }

    // x_xi = (1+p²) J > 0. Bracket in physical x, including the walls.
    double inverse(const Graph &guide,
                   const Point<2> &vertex,
                   double left,
                   double right)
    {
      for (;;)
        {
          const double mid=left+(right-left)/2;
          if (mid==left || mid==right)
            return mid;
          const auto jet=guide.at(mid);
          const double x=mid-jet.slope*(vertex[1]-jet.height);
          if (x==vertex[0])
            return mid;
          if (x<vertex[0])
            left=mid;
          else
            right=mid;
        }
    }
  }

  std::vector<Span> clip(const Grid        &lines,
                         const Point<2>    &origin,
                         const Tensor<1,2> &direction)
  {
    const double tolerance=roundoff(lines);
    AssertThrow(std::abs(direction.norm()-1)<1.e-14,ExcMessage("Expected unit ray direction."));
    double lo=-std::numeric_limits<double>::infinity(), hi=-lo;
    std::vector<double> events;
    unsigned int other_offset=0;
    const unsigned int nx=lines[0].size()-1;
    for (unsigned int d=0; d<2; ++d)
      {
        const auto &axis=lines[d];
        if (direction[d]==0.)
          {
            AssertThrow(origin[d]>axis.front() && origin[d]<axis.back(),
                        ExcMessage("Ray outside the box or on an exterior wall."));
            if (std::binary_search(axis.begin(),axis.end(),origin[d]))
              other_offset=(d==0 ? 1 : nx);
            continue;
          }
        const double a=(axis.front()-origin[d])/direction[d];
        const double b=(axis.back()-origin[d])/direction[d];
        lo=std::max(lo,std::min(a,b));
        hi=std::min(hi,std::max(a,b));
        for (unsigned int i=1; i+1<axis.size(); ++i)
          events.push_back((axis[i]-origin[d])/direction[d]);
      }
    AssertThrow(hi>lo,ExcMessage("Empty normal interval."));
    const auto ends=split({lo,hi},std::move(events),tolerance);
    std::vector<Span> spans;
    for (unsigned int j=1; j<ends.size(); ++j)
      {
        const auto middle=origin+(.5*(ends[j]+ends[j-1]))*direction;
        unsigned int cell=0;
        for (unsigned int d=0; d<2; ++d)
          {
            const auto &axis=lines[d];
            const auto upper=std::upper_bound(axis.begin(),axis.end(),middle[d]);
            AssertThrow(upper!=axis.begin() && upper!=axis.end(),ExcInternalError());
            cell+=(upper-axis.begin()-1)*(d==0 ? 1 : nx);
            // Both endpoints must be in the closure of this same cell.
            // Together with the shared ordered endpoints this detects a
            // missed crossing even when all Gauss points fit.
            for (const double z :
            {
              ends[j-1],ends[j]
              })
            {
              const double u=origin[d]+z*direction[d];
              AssertThrow(u>=*(upper-1)-tolerance && u<=*upper+tolerance,
                          ExcMessage("Span straddles a face."));
            }
          }
        spans.push_back({ends[j-1],ends[j],cell,other_offset ? cell-other_offset : numbers::invalid_unsigned_int});
      }
    return spans;
  }

  std::vector<Panel> panels(const Grid        &lines,
                            const Graph       &guide,
                            const bool         split_vertices,
                            const unsigned int bend_order,
                            const unsigned int normal_order)
  {
    AssertThrow(guide.minimum_jacobian>0,ExcMessage("Chart lacks a positive Jacobian bound."));
    for (const auto &axis : lines)
      AssertThrow(axis.size()>1 && std::adjacent_find(axis.begin(),axis.end(),std::greater_equal<>())==axis.end(),
                  ExcMessage("Invalid Cartesian grid."));
    const auto &x=lines[0];
    for (const double wall :
    {
      x.front(),x.back()
      })
    AssertThrow(guide.at(wall).slope==0,ExcMessage("Side walls must be normal sections."));
    auto edges=split(x,guide.joins,roundoff(lines));
    if (split_vertices)
      {
        std::vector<double> events;
        for (const double u : x)
          for (const double v : lines[1])
            events.push_back(inverse(guide,Point<2>(u,v),x.front(),x.back()));
        edges=split(edges,std::move(events),roundoff(lines));
      }

    std::vector<Panel> result;
    for (unsigned int i=1; i<edges.size(); ++i)
      {
        const double a=edges[i-1], b=edges[i];
        const auto mid=guide.at((a+b)/2);
        const bool horizontal=(mid.slope==0 && mid.second==0);
        result.push_back({a,b,horizontal ? 8u : bend_order,normal_order});
      }
    return result;
  }

  void append(std::vector<Section> &sections,
              const Grid           &lines,
              const Graph          &guide,
              const Panel          &panel)
  {
    const QGauss<1> along(panel.strike_order), across(panel.normal_order);
    const unsigned int nx=lines[0].size()-1;
    const double width=panel.right-panel.left;
    AssertThrow(width>0 && guide.minimum_jacobian>0,ExcMessage("Invalid panel or chart."));
    for (unsigned int i=0; i<along.size(); ++i)
      {
        const double xi=panel.left+width*along.point(i)[0];
        const auto jet=guide.at(xi);
        const double g=std::hypot(1.,jet.slope);
        const Point<2> foot(xi,jet.height);
        const Tensor<1,2> t({1/g,jet.slope/g}), n({-t[1],t[0]});
        Section s {panel,i,foot,t,n,width *g*along.weight(i),jet.second/(g *g*g),clip(lines,foot,n),{}};
        s.samples.reserve(s.spans.size()*across.size());
        for (unsigned int j=0; j<s.spans.size(); ++j)
          {
            const auto &span=s.spans[j];
            AssertThrow(span.other==numbers::invalid_unsigned_int,ExcMessage("Ambiguous DG trace."));
            const double length=span.hi-span.lo;
            for (unsigned int q=0; q<across.size(); ++q)
              {
                const double z=span.lo+length*across.point(q)[0];
                const double J=1-s.curvature*z, wz=length*across.weight(q);
                AssertThrow(J>0 && wz>0 && s.ws>0,ExcMessage("Invalid section weight."));
                const auto point=foot+z*n;
                Point<2> unit;
                for (unsigned int d=0; d<2; ++d)
                  {
                    const unsigned int k=(d==0 ? span.cell%nx : span.cell/nx);
                    const auto &axis=lines[d];
                    unit[d]=(point[d]-axis[k])/(axis[k+1]-axis[k]);
                    AssertThrow(unit[d]>=0 && unit[d]<=1,ExcMessage("Point outside supporting cell."));
                  }
                s.samples.push_back({j,q,point,unit,z,wz,J});
              }
          }
        sections.push_back(std::move(s));
      }
  }
}
