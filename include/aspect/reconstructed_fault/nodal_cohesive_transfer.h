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
      const double shape[] = {1.-p.xi,p.xi};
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

    FullMatrix<double> mass, mobility;
    dealii::Vector<double> load;
  };
}
#endif
