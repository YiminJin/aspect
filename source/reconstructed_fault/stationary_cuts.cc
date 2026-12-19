/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#include <aspect/reconstructed_fault/stationary_cuts.h>
#include <deal.II/base/quadrature_lib.h>

namespace aspect
{
  StationaryCuts::StationaryCuts(const Grid                &lines,
                                 const Quadrature<1>       &normal_rule,
                                 const std::vector<double> &panel_breaks)
  {
    const auto &x=lines[0], &y=lines[1];
    AssertThrow(x.size()>=2 && y.size()>=2,ExcMessage("An aligned section needs a Cartesian grid."));
    const QGauss<1> along(8), across(4);
    AssertThrow(normal_rule.size()==across.size(),ExcMessage("An aligned section requires Q4 in each normal cell."));
    for (unsigned int q=0; q<across.size(); ++q)
      AssertThrow(std::abs(normal_rule.point(q)[0]-across.point(q)[0])<1.e-15 &&
                  std::abs(normal_rule.weight(q)-across.weight(q))<1.e-15,
                  ExcMessage("The section coordinates or weights differ from ordered Q4."));

    for (unsigned int i=0; i+1<x.size(); ++i)
      {
        const double width=x[i+1]-x[i];
        std::vector<double> edges {0.};
        for (const double value : panel_breaks)
          if (value>x[i]+1.e-12*width && value<x[i+1]-1.e-12*width)
            edges.push_back((value-x[i])/width);
        edges.push_back(1.);
        for (unsigned int panel=1; panel<edges.size(); ++panel)
          for (unsigned int p=0; p<along.size(); ++p)
            {
              const unsigned int cut=cuts.size();
              const double fraction=edges[panel]-edges[panel-1];
              AssertThrow(fraction>0,ExcMessage("Expected increasing strike panel edges."));
              const double xi=edges[panel-1]+fraction*along.point(p)[0];
              AssertThrow(width>0,ExcMessage("Invalid section column width."));
              cuts.push_back({Point<2>(x[i]+width*xi,(y.front()+y.back())/2),width *fraction*along.weight(p)});
              for (unsigned int j=0; j+1<y.size(); ++j)
                {
                  const double height=y[j+1]-y[j];
                  AssertThrow(height>0,ExcMessage("Invalid section cell height."));
                  auto &points=samples[ {{x[i],y[j]}}];
                  for (unsigned int q=0; q<normal_rule.size(); ++q)
                    points.push_back({cut,j,n_samples++,Point<2>(xi,normal_rule.point(q)[0]),height*normal_rule.weight(q)});
                }
            }
      }
  }

  StationaryCuts::StationaryCuts(const Point<2> &first,
                                 const Point<2> &last,
                                 const double    half_width,
                                 const Grid     &lines)
  {
    const double length = first.distance(last);
    AssertThrow(length > 0. && half_width > 0., ExcMessage("A stationary band needs positive length and width."));
    const Tensor<1,2> tangent = (last-first)/length;
    const Tensor<1,2> normal({-tangent[1],tangent[0]});
    const double tolerance = 32.*std::numeric_limits<double>::epsilon()*(length+first.norm()+last.norm()+half_width);
    for (unsigned int d=0; d<2; ++d)
      {
        const auto &axis = lines[d];
        AssertThrow(axis.size()>=2 && std::is_sorted(axis.begin(),axis.end()) &&
                    std::adjacent_find(axis.begin(),axis.end())==axis.end(),
                    ExcMessage("Expected strictly increasing Cartesian mesh coordinates."));
        const double extension = half_width*std::abs(normal[d]);
        AssertThrow(std::min(first[d],last[d])-extension > axis.front()+tolerance &&
                    std::max(first[d],last[d])+extension < axis.back()-tolerance,
                    ExcMessage("The complete stationary band must be strictly inside the mesh."));
      }

    // Between consecutive projected vertices or long-edge crossings the
    // order of intersected cells is fixed and the segment ends are affine.
    std::vector<double> events;
    for (const double x : lines[0])
      for (const double y : lines[1])
        {
          const auto offset = Point<2>(x,y)-first;
          if (std::abs(offset*normal)<=half_width+tolerance)
            events.push_back(offset*tangent);
        }
    const std::array<double,2> edges {{-half_width,half_width}};
    for (unsigned int d=0; d<2; ++d)
      if (tangent[d]!=0.)
        for (const double face : lines[d])
          for (const double r : edges)
            events.push_back((face-first[d]-r*normal[d])/tangent[d]);

    const auto boundaries = [tolerance](std::vector<double> &points, const double left, const double right)
    {
      std::sort(points.begin(),points.end());
      std::vector<double> result {left};
      for (const double p : points)
        if (p>result.back()+tolerance && p<right-tolerance)
          result.push_back(p);
      result.push_back(right);
      return result;
    };
    const auto panels = boundaries(events,0.,length);
    const QGauss<1> along(8), across(4);
    for (unsigned int i=1; i<panels.size(); ++i)
      for (unsigned int q=0; q<along.size(); ++q)
        {
          const double width = panels[i]-panels[i-1];
          const auto position = first+(panels[i-1]+width*along.point(q)[0])*tangent;
          const unsigned int cut = cuts.size();
          cuts.push_back({position,width*along.weight(q)});
          std::vector<double> crossings;
          for (unsigned int d=0; d<2; ++d)
            if (normal[d]!=0.)
              for (const double face : lines[d])
                crossings.push_back((face-position[d])/normal[d]);
          const auto ends = boundaries(crossings,-half_width,half_width);
          for (unsigned int j=1; j<ends.size(); ++j)
            {
              const double span = ends[j]-ends[j-1];
              const auto middle = position+(.5*(ends[j]+ends[j-1]))*normal;
              Point<2> corner,extent;
              for (unsigned int d=0; d<2; ++d)
                {
                  const auto upper = std::upper_bound(lines[d].begin(),lines[d].end(),middle[d]);
                  AssertThrow(upper!=lines[d].begin() && upper!=lines[d].end(),ExcInternalError());
                  corner[d] = *(upper-1);
                  extent[d] = *upper-corner[d];
                }
              for (unsigned int k=0; k<across.size(); ++k)
                {
                  const auto offset = position+(ends[j-1]+span*across.point(k)[0])*normal-corner;
                  const Point<2> unit(offset[0]/extent[0],offset[1]/extent[1]);
                  AssertThrow(unit[0]>=0. && unit[0]<=1. && unit[1]>=0. && unit[1]<=1.,
                              ExcMessage("A fitted sample lies outside its supporting cell."));
                  samples[ {{corner[0],corner[1]}}].push_back({cut,j-1,n_samples++,unit,span*across.weight(k)});
                }
            }
        }
  }
}
