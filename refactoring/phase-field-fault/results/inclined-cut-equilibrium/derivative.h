#pragma once
#include "equilibrium.h"

namespace aspect::Inclined
{
  void Attempt::audit_derivative()
  {
    Matrix J(grid.pattern),frozen(grid.pattern);
    grid.jacobian(J,current.slope);
    grid.jacobian(frozen,current.frozen);
    Vec a(size),b(size),Ja(size),Jb(size),dropped(size);
    const auto wave=[](unsigned int j,double phase)
    {
      return (j<velocities ? 1.e-5 : 1.e-4)*std::sin(phase+.73*j);
    };
    for (unsigned int i=0; i<size; ++i)
      if (!fixed(i))
        {
          a[i]=wave(i,1.);
          b[i]=wave(i,3.);
        }
    J.vmult(Ja,a);
    J.vmult(Jb,b);
    const double symmetry=std::abs(a*Jb-b*Ja)/(a.l2_norm()*Jb.l2_norm());

    // One comparison only. The normal path never solves for V twice.
    Real dv=0,df=0,slope=0,speed_slope=0,age_error=0;
    for (unsigned int k=0; k<cuts; ++k)
      {
        const Real free=inventory[k]+current.increment[k],c=grid.compliance[k];
        const auto first=inclined::station(free,c,h,parent.age[k],1);
        const auto second=inclined::mechanical(free,c,h,first.age,first.age_action,1);
        dv=fmaxq(dv,fabsq(first.v-second.v));
        df=fmaxq(df,fabsq(first.f-second.f));
        slope=fmaxq(slope,fabsq(first.df-second.df)/fmaxq(1,fabsq(first.df)));
        speed_slope=fmaxq(speed_slope,fabsq(first.dv-second.dv)/fmaxq(1,fabsq(first.dv)));
        age_error=fmaxq(age_error,fabsq(first.age-inclined::advance(parent.age[k],second.v,h).age));
      }
    AssertThrow(symmetry<1.e-13 && dv<1.e-20 && df<1.e-16 && slope<1.e-18 && speed_slope<1.e-18 && age_error<1.e-18,
                ExcMessage("Symmetry or collocation defect."));

    // For the second direction, perturb only supports wholly on rank 1
    // and test only rows wholly on rank 0 (a geometric split in serial).
    std::vector<bool> left(size),right(size);
    for (unsigned int id=0; id<N*N; ++id)
      {
        const bool first=grid.mpi.ranks>1 ? grid.owners[id]==1 : id<N*N/2;
        for (unsigned int j:indices(id))
          (first ? left : right)[j]=true;
      }
    for (unsigned int restricted=0; restricted<2; ++restricted)
      {
        if (restricted)
          for (unsigned int i=0; i<size; ++i)
            if (left[i])
              a[i]=0;
        J.vmult(Ja,a);
        frozen.vmult(dropped,a);
        double best=1.;
        for (const double eps:
        {
          1.e-3,1.e-4,1.e-5,1.e-6,1.e-7
        })
        {
          Vec test=z;
          test.add(eps,a);
          const auto plus=evaluate(test);
          test=z;
          test.add(-eps,a);
          const auto minus=evaluate(test);
          double scale=0,error=0,omitted=0,force_error=0,force_scale=0;
          for (unsigned int i=0; i<size; ++i)
            if (!fixed(i) && (!restricted || !right[i]))
              {
                const double fd=(plus.residual[i]-minus.residual[i])/(2*eps);
                scale=std::max(scale,std::abs(fd));
                error=std::max(error,std::abs(fd-Ja[i]));
                omitted=std::max(omitted,std::abs(fd-dropped[i]));
              }
          for (unsigned int k=0; k<cuts; ++k)
            {
              const double fd=double((plus.force[k]-minus.force[k])/(2*eps));
              double action=0;
              for (const auto &[i,value]:grid.B[k])
                action+=value*a[i];
              force_error=std::max(force_error,std::abs(fd-double(current.slope[k]*action)));
              force_scale=std::max(force_scale,std::abs(fd));
            }
          AssertThrow(scale>0 && force_scale>0,ExcMessage("No cross-owner action."));
          best=std::min(best,std::max(error/scale,force_error/force_scale));
          if (!grid.mpi.rank)
            std::ofstream("derivative.txt",std::ios::app) << std::setprecision(17)
                                                          << number << ' ' << restricted << ' ' << eps << ' ' << scale << ' ' << error/scale
                                                          << ' ' << omitted/scale << ' ' << force_error/force_scale << ' ' << symmetry << ' '
                                                          << double(dv) << ' ' << double(df) << ' ' << double(slope) << ' ' << double(age_error) << ' ' << double(speed_slope) << '\n';
        }
        AssertThrow(best<1.e-8,ExcMessage("Tangent check failed."));
      }
  }
}
