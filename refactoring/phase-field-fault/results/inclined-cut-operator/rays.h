// Fixed material coordinates and positive physical line measures in metres.
#pragma once
#include <deal.II/base/quadrature_lib.h>
#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

namespace inclined
{
  using namespace dealii;
  constexpr double half_length = .375, half_width = .0625;

  struct Case
  {
    std::string name, field;
    unsigned int n, ny, panels, order, stations, subdivisions;
    double angle, max_panel_length;
    bool shifted, reverse_owners;
    unsigned int differences; // 0 off, 1 global direction, 2 upper slab only
  };

  // Coincident vertex projections and corner crossings have no measure.
  // Retain positive slivers from genuine perturbations.
  inline void distinct(std::vector<double> &values)
  {
    std::sort(values.begin(),values.end());
    values.erase(std::unique(values.begin(),values.end(),[](double x, double y)
    {
      return std::abs(x-y)<1.e-14;
    }),values.end());
  }

  struct Frame
  {
    const unsigned int n, ny;
    Point<2> center;
    Tensor<1,2> t, normal;

    explicit Frame(const Case &test)
      : n(test.n), ny(test.ny), center(.5,.5*ny/n)
    {
      if (test.shifted)
        {
          center[0]+=.37/n;
          center[1]-=.259/n;
        }
      const double angle=test.angle*numbers::PI/180;
      t[0]=std::cos(angle);
      t[1]=std::sin(angle);
      normal[0]=-t[1];
      normal[1]=t[0];
    }

    // In each grid cell intersect the square with the infinite strip.
    // Along each edge keep interior vertices and intersections with the
    // two long sides. Clip the resulting projected events at both ends.
    std::vector<double> breaks(const unsigned int panels, const double limit) const
    {
      std::vector<double> events= {-half_length,half_length};
      if (panels)
        for (unsigned int i=1; i<panels; ++i)
          events.push_back(half_length*(2.*i/panels-1));
      else
        for (unsigned int j=0; j<=ny; ++j)
          for (unsigned int i=0; i<=n; ++i)
            {
              const auto x=Point<2>(double(i)/n,double(j)/n)-center;
              const double s=t*x, r=normal*x;
              if (std::abs(s)<half_length && std::abs(r)<=half_width+1.e-15)
                events.push_back(s);
              for (unsigned int d=0; d<2; ++d)
                if (std::abs(normal[d])>1.e-15)
                  for (const double side :
                  {
                    -half_width,half_width
                  })
              {
                const double distance=(side-r)/normal[d];
                const double crossing=s+t[d]*distance;
                if (distance>0 && distance<1./n && std::abs(crossing)<half_length)
                  events.push_back(crossing);
              }
            }
      distinct(events);
      events.front()=-half_length;
      events.back()=half_length;
      if (limit<=0.)
        return events;

      // Retain all events. Split long panels for nonlinear response.
      std::vector<double> refined {events.front()};
      for (unsigned int i=1; i<events.size(); ++i)
        {
          const double length=events[i]-events[i-1];
          const unsigned int pieces=std::ceil(length/limit);
          for (unsigned int j=1; j<pieces; ++j)
            refined.push_back(events[i-1]+length*j/pieces);
          refined.push_back(events[i]);
        }
      return refined;
    }

    std::vector<double> faces(const double s) const
    {
      const auto foot=center+s*t;
      std::vector<double> hits= {-half_width,half_width};
      for (unsigned int d=0; d<2; ++d)
        if (std::abs(normal[d])>1.e-15)
          {
            const double reach=half_width*std::abs(normal[d]);
            for (int i=std::ceil(n*(foot[d]-reach)); i<n*(foot[d]+reach); ++i)
              {
                const double r=(double(i)/n-foot[d])/normal[d];
                if (std::abs(r)<half_width)
                  hits.push_back(r);
              }
          }
      distinct(hits);
      hits.front()=-half_width;
      hits.back()=half_width;
      return hits;
    }
  };

  struct PointOnRay
  {
    unsigned int ray, id;
    Point<2> unit;
    double dr;
  };

  struct Rays
  {
    std::vector<double> s, ds;
    std::vector<std::vector<PointOnRay>> cells;
    unsigned int size=0;
    double shortest=2*half_width;

    Rays(const Frame &frame, unsigned int panels, unsigned int order, double limit=0.)
      : cells(frame.n *frame.ny)
    {
      const auto edges=frame.breaks(panels,limit);
      const QGauss<1> along(order), across(4);
      for (unsigned int panel=1; panel<edges.size(); ++panel)
        for (unsigned int i=0; i<order; ++i)
          {
            const double length=edges[panel]-edges[panel-1];
            const unsigned int k=s.size();
            s.push_back(edges[panel-1]+length*along.point(i)[0]);
            ds.push_back(length*along.weight(i));
            const auto hits=frame.faces(s.back());
            const auto foot=frame.center+s.back()*frame.t;
            for (unsigned int j=1; j<hits.size(); ++j)
              {
                const double width=hits[j]-hits[j-1];
                shortest=std::min(shortest,width);
                const auto midpoint=foot+(.5*(hits[j]+hits[j-1]))*frame.normal;
                const unsigned int nx=std::floor(frame.n*midpoint[0]), ny=std::floor(frame.n*midpoint[1]);
                for (unsigned int q=0; q<4; ++q)
                  {
                    const double r=hits[j-1]+width*across.point(q)[0];
                    const auto x=foot+r*frame.normal;
                    const Point<2> unit(x[0]*frame.n-nx,x[1]*frame.n-ny);
                    AssertThrow(GeometryInfo<2>::is_inside_unit_cell(unit,1.e-12),ExcInternalError());
                    cells.at(nx+frame.n*ny).push_back({k,size++,unit,width*across.weight(q)});
                  }
              }
          }
    }
  };
}
