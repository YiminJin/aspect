/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#include "cubic.h"

namespace aspect::CurvePilot
{
  Point<2> CubicTrace::Span::value(const double u) const
  {
    const double v = 1.-u;
    return v*v*v*controls[0] + 3.*v*v*u*controls[1] + 3.*v*u*u*controls[2] + u*u*u*controls[3];
  }

  Tensor<1,2> CubicTrace::Span::derivative(const double u) const
  {
    const double v = 1.-u;
    return 3.*(v*v*(controls[1]-controls[0]) + 2.*v*u*(controls[2]-controls[1]) + u*u*(controls[3]-controls[2]));
  }

  double CubicTrace::Span::arclength(const double u) const
  {
    static const QGauss<1> gauss(8);
    double sum = 0.;
    for (unsigned int k=0; k<gauss.size(); ++k)
      sum += gauss.weight(k)*derivative(u*gauss.point(k)[0]).norm();
    return u*sum;
  }

  void CubicTrace::append(const std::array<Point<2>,4> &controls)
  {
    AssertThrow(spans.empty() || controls.front()==spans.back().controls.back(), ExcMessage("Disconnected cubic span."));
    Span span {controls, controls.front(), controls.front(), length(), 0.};
    for (const auto &p : controls)
      for (unsigned int d=0; d<2; ++d)
        {
          span.lower[d] = std::min(span.lower[d],p[d]);
          span.upper[d] = std::max(span.upper[d],p[d]);
        }
    span.length = span.arclength(1.);
    AssertThrow(span.length>0., ExcMessage("Degenerate cubic span."));
    spans.push_back(span);
  }

  double CubicTrace::length() const
  {
    return spans.empty() ? 0. : spans.back().station + spans.back().length;
  }

  namespace
  {
    // The distance derivative g=(C-x)·C' is degree five. Its Bernstein
    // coefficients bound its range. Sign variation bounds the number of
    // interior roots; subdivision separates possible multiple candidates.
    template <typename Function>
    void roots(const std::array<double,6> &coeff, const double lo, const double hi,
               const unsigned int depth, const Function &record)
    {
      int signs = 0, previous = 0;
      for (const auto c : coeff)
        if (c!=0.)
          {
            const int sign = c>0. ? 1 : -1;
            signs += previous!=0 && sign!=previous;
            previous = sign;
          }
      if (!signs)
        return;
      if (signs==1 && coeff.front()*coeff.back()<0.)
        {
          double left=0.,right=1.,t=coeff[0]/(coeff[0]-coeff[5]);
          const double scale=std::max(std::abs(coeff.front()),std::abs(coeff.back()));
          for (unsigned int k=0; k<48; ++k)
            {
              auto values=coeff;
              for (unsigned int remaining=5; remaining>1; --remaining)
                for (unsigned int i=0; i<remaining; ++i)
                  values[i]=(1.-t)*values[i]+t*values[i+1];
              const double g=(1.-t)*values[0]+t*values[1];
              if (std::abs(g)<=4.*std::numeric_limits<double>::epsilon()*scale)
                break;
              if ((g<0.)==(coeff[0]<0.)) left=t;
              else right=t;
              const double derivative=5.*(values[1]-values[0]);
              const double next=derivative!=0. ? t-g/derivative : .5*(left+right);
              t=next>left && next<right ? next : .5*(left+right);
            }
          record(lo+(hi-lo)*t);
          return;
        }
      if (depth==44 || hi-lo<2.e-14)
        {
          record(.5*(lo+hi));
          return;
        }
      auto levels=coeff;
      std::array<double,6> left {},right {};
      for (unsigned int k=0; k<6; ++k)
        {
          left[k]=levels[0];
          right[5-k]=levels[5-k];
          for (unsigned int i=0; i<5-k; ++i)
            levels[i]=.5*(levels[i]+levels[i+1]);
        }
      const double mid=.5*(lo+hi);
      if (left[5]==0.)
        record(mid);
      roots(left,lo,mid,depth+1,record);
      roots(right,mid,hi,depth+1,record);
    }
  }

  Foot CubicTrace::project(const Point<2> &x) const
  {
    AssertThrow(!spans.empty(), ExcMessage("Cannot project onto an empty trace."));
    double best = std::numeric_limits<double>::infinity();
    unsigned int span_id = 0;
    double parameter=0.;
    bool admitted=false;
    const double tol=32.*std::numeric_limits<double>::epsilon()*length();
    for (unsigned int j=0; j<spans.size(); ++j)
      {
        const auto &s=spans[j];
        double lower_bound=0.;
        for (unsigned int d=0; d<2; ++d)
          lower_bound+=std::pow(x[d]-std::clamp(x[d],s.lower[d],s.upper[d]),2);
        if (lower_bound > (admitted ? best : std::max(best,radius*radius)))
          continue;
        double local_u=0., local_distance=std::numeric_limits<double>::infinity();
        const auto consider=[&](const double value)
        {
          const double u=value<2.e-13 ? 0. : value>1.-2.e-13 ? 1. : value;
          const auto p=u==0. ? s.controls.front() : u==1. ? s.controls.back() : s.value(u);
          const double distance=x.distance_square(p);
          if (distance<local_distance)
            {
              local_distance=distance;
              local_u=u;
            }
        };
        consider(0.);
        consider(1.);
        // Bernstein product of degree-three (C-x) and degree-two C'.
        static constexpr double bin3[]= {1,3,3,1}, bin2[]= {1,2,1}, bin5[]= {1,5,10,10,5,1};
        std::array<double,6> g {};
        for (unsigned int i=0; i<4; ++i)
          for (unsigned int k=0; k<3; ++k)
            g[i+k] += 3.*bin3[i]*bin2[k]/bin5[i+k] * ((s.controls[i]-x)*(s.controls[k+1]-s.controls[k]));
        roots(g,0.,1.,0,consider);
        const auto tangent=s.derivative(local_u);
        const double axial=(x-s.value(local_u))*tangent/tangent.norm();
        const bool active=local_distance<=(radius+tol)*(radius+tol)
                          && (local_u!=0. || axial>=-tol) && (local_u!=1. || axial<=tol);
        if ((active && !admitted) || (active==admitted && local_distance<best))
          {
            admitted=active;
            best=local_distance;
            span_id=j;
            parameter=local_u;
          }
      }
    const auto &s=spans[span_id];
    const double local=parameter==1. ? s.length : s.arclength(parameter);
    const auto t=s.derivative(parameter);
    return {{span_id,local/s.length,admitted},s.value(parameter),t/t.norm(),s.station+local,parameter};
  }
}
