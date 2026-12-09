/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#ifndef _aspect_reconstructed_fault_nodal_cohesive_transfer_h
#define _aspect_reconstructed_fault_nodal_cohesive_transfer_h
#include <aspect/reconstructed_fault/material_fault_trace.h>
#include <deal.II/lac/full_matrix.h>

namespace aspect::GrowingFault
{
  /** Signed engineering shear (1/s) to a material Q1 curve. The consistent
   * line mass has units m. Only owned bulk areas enter b and K. */
  struct NodalCohesiveTransfer
  {
    using Projection = MaterialFaultTrace<2>::Projection;

    explicit NodalCohesiveTransfer(const MaterialFaultTrace<2> &curve)
      : mass(curve.labels().size()), mobility(mass.m()), load(mass.m())
    {
      for (unsigned int j=0; j+1<mass.m(); ++j)
        for (unsigned int a=0; a<2; ++a)
          for (unsigned int b=0; b<2; ++b)
            mass(j+a,j+b) += curve.segment(j).length * (a==b ? 1./3. : 1./6.);
    }

    void add(const Projection &p, const double area, const double free_rate, const double mu)
    {
      if (!p.active)
        return;
      const auto shape = p.shape_values();
      for (unsigned int a=0; a<2; ++a)
        {
          const unsigned int i=p.first_vertex+a;
          load[i] += area*shape[a]*free_rate;
          for (unsigned int b=0; b<2; ++b)
            mobility(i,p.first_vertex+b) += area*shape[a]*mu*shape[b];
        }
    }

    void sum(const MPI_Comm comm)
    {
      const ArrayView<double> b(load.begin(),load.size()), k(&mobility(0,0),mobility.m()*mobility.n());
      Utilities::MPI::sum<double>(b,comm,b);
      Utilities::MPI::sum<double>(k,comm,k);
    }

    /** Free signed dashpot, f=eta V. V=(M+eta K)^(-1)b. The inverse
     * also gives the implicit derivative of the eliminated force. */
    FullMatrix<double> inverse_rate_operator(const double eta) const
    {
      FullMatrix<double> inverse(mass);
      inverse.add(eta,mobility);
      inverse.gauss_jordan();
      return inverse;
    }

    /** Solve MV + Kf = b and Mf = Q(V). With D = inverse(M) Q'(V),
     * the returned matrix D inverse(M + K D) acts on db - (dK) f. */
    template <typename Integrate>
    bool solve_signed_curve(const Integrate &integrate, dealii::Vector<double> &rate, dealii::Vector<double> &force,
                            FullMatrix<double> &force_derivative) const
    {
      const unsigned int size=load.size();
      FullMatrix<double> inverse_mass(mass), H(size), D(size), inverse(size);
      inverse_mass.gauss_jordan();
      rate.reinit(size);
      force.reinit(size);
      dealii::Vector<double> Q(size), residual(size), correction(size), trial(size);
      const auto evaluate = [&](const dealii::Vector<double> &v)
      {
        integrate(v,Q,H);
        inverse_mass.vmult(force,Q);
        mass.vmult(residual,v);
        mobility.vmult_add(residual,force);
        residual-=load;
        return residual.linfty_norm();
      };
      double error=evaluate(rate);
      for (unsigned int iteration=0; iteration<=32; ++iteration)
        {
          inverse_mass.mmult(D,H);
          mobility.mmult(inverse,D);
          inverse.add(1.,mass);
          inverse.gauss_jordan();
          if (std::isfinite(error) && error<=1.e-12*load.linfty_norm())
            {
              force_derivative.reinit(size,size);
              D.mmult(force_derivative,inverse);
              return true;
            }
          if (iteration==32) break;
          inverse.vmult(correction,residual);
          double next=error;
          for (double alpha=1.; alpha>=1./65536.; alpha*=.5)
            {
              trial=rate;
              trial.add(-alpha,correction);
              next=evaluate(trial);
              if (next<error) break;
            }
          if (!(next<error)) break;
          rate=trial;
          error=next;
        }
      return false;
    }

    FullMatrix<double> mass, mobility;
    dealii::Vector<double> load;
  };
}
#endif
