/*
  This file is part of ASPECT, distributed under the GNU General Public
  License version 2 or later. See the file LICENSE for details.
*/

#ifndef _aspect_simulator_solver_fault_stokes_coupling_h
#define _aspect_simulator_solver_fault_stokes_coupling_h

#include <aspect/reconstructed_fault/phase_profile.h>
#include <aspect/material_model/rheology/fault_resistance.h>
#include <aspect/simulator/solver/dg_transport.h>

#include <deal.II/base/quadrature_lib.h>
#include <deal.II/lac/full_matrix.h>

#include <boost/signals2/signal.hpp>

namespace aspect
{
  namespace MaterialModel
  {
    template <int dim> class PhaseFieldFault;
  }

  /** FE and MPI operations coupling a material fault section to Stokes. All
   * scratch is rebuilt from the accepted bulk fields and labels at attempt entry. */
  template <int dim>
  class FaultStokesCoupling : public SimulatorAccess<dim>
  {
    public:
      explicit FaultStokesCoupling(MaterialModel::PhaseFieldFault<dim> &material);
      /** Prepare the DGQ2 reference matrices and register the plane-strain Stokes assemblers. */
      void initialize();
      /** Couple trial rates and convergence to the section solve with fixed incoming material state. */
      void connect_section_balance();
      /** Rotate the spatially transported physical stress with the accepted bulk-minus-slip
       * spin and project it on owned cells. At zero physical duration use the original DG
       * fields. Read phase from the supplied midpoint view for the slip
       * gradient and velocity from the accepted solution for the bulk spin.
       * This attempt-local parent stays fixed throughout the Stokes solve. */
      void prepare_parent(const Transport::CellStress      &transported,
                          const LinearAlgebra::BlockVector &midpoint_phase);
      /** Rates selected by the completed coupled Picard check, until the next attempt. */
      const std::vector<double> *converged_rates() const
      {
        return rates_converged ? &trial_rates : nullptr;
      }
      /** Constitutive stress offset (Pa) for physical stress evaluation and publication. */
      SymmetricTensor<2,dim> stress_offset(const typename DoFHandler<dim>::active_cell_iterator &cell,
                                           const Point<dim> &position,
                                           double phase) const;

      /** Bulk stress contribution (Pa) from the signed plane at the projected
       * point and the interpolated label speeds. The stage or endpoint caller
       * supplies its stress coefficient (Pa s). */
      static SymmetricTensor<2,dim> projected_slip_stress(const typename FaultPhaseProfile<dim>::Sample &transfer,
                                                           const SymmetricTensor<2,dim>                  &plane,
                                                           double                                        coefficient,
                                                           const std::vector<double>                    &rates);

      /** One bulk quadrature contribution to section balance. The negative
       * rate derivative holds accepted history fixed and differentiates both
       * trial vertex ages. Fixed-age probes may omit the symmetric lower band. */
      struct BulkPoint
      {
        typename FaultPhaseProfile<dim>::Sample transfer;
        double volume;        ///< Cell quadrature weight JxW (m² in plane strain).
        double driving_shear; ///< Resolved shear plus persistent background traction (Pa).
        double compression;   ///< Positive normal traction supplied to friction (Pa).
        double stiffness;     ///< Effective Maxwell viscosity at the bulk point (Pa s).
        double raw_compression = 0.; ///< Before any along-trace filter (Pa).
        enum class GradientTrace
        {
          segment, left_vertex, right_vertex, constant_extension
        };
        GradientTrace gradient_trace = GradientTrace::segment;
        /** Each Q1 participation weight JxW chi N_i must be finite and nonnegative. */
        bool has_valid_weight() const
        {
          const auto &foot = transfer.foot;
          return volume>=0. && transfer.chi>=0. && std::isfinite(volume*transfer.chi) &&
                 foot.xi>=0. && foot.xi<=1. && (foot.active || transfer.chi==0.);
        }
        /** Converged or trial mechanical shear (Pa), before subtracting resistance. */
        double mechanical_shear(double speed) const;
        void add_balance(double speed,
                         const MaterialModel::Rheology::FaultTraction &resistance,
                         std::vector<double> &rhs,
                         std::vector<double> &diagonal,
                         std::vector<double> &upper,
                         std::vector<double> &scale,
                         std::vector<double> *lower = nullptr) const;
      };

      class SectionBalance;
      /** Q1 rate balance and its two bulk couplings on a fixed trial. */
      class SectionLinearization;

      /** Assemble a collective section linearization at a physical FE iterate
       * and admissible positive rates. Neither the trial load nor history changes. */
      SectionLinearization linearize_section_balance(const LinearAlgebra::BlockVector &iterate,
                                                     const std::vector<double>        &rates) const;
      /** Set the scratch rates and reconstruct their projected Stokes load,
       * for the next bulk residual evaluation. No physical history advances. */
      void set_trial_rates(const LinearAlgebra::BlockVector &iterate,
                           const std::vector<double>        &rates);
      /** Stage prescribed targets and the accepted rates at free vertices
       * before the first bulk or section assembly of an attempt. */
      std::vector<double> initial_rates() const;
      double minimum_speed() const;

      /** Consistent Q1 projections in Pa from the last accepted solution, in
       * material ID order: raw compression, friction compression and mechanical
       * shear at the converged stage. Damping enters the resistance once.
       * Prescribed speeds may carry reactions. Empty unless requested. */
      const std::array<std::vector<double>,3> &accepted_tractions() const
      {
        return section_tractions;
      }

      /** Collectively sample the supplied iterate against the current attempt's
       * relaxed parent. Every simulator rank participates in the closed-fault
       * check. The returned nonzero-support points are locally owned. */
      std::vector<BulkPoint> sample_bulk(const LinearAlgebra::BlockVector &iterate) const;

      /** Observe the owned Cartesian DG stress coefficients (Pa) after mechanics
       * and the final half spin, immediately before outgoing transport. The
       * reference is valid only during the call, including on a retried attempt. */
      boost::signals2::signal<void (const Transport::CellStress &)> post_stress_recovery;
    private:
      friend class MaterialModel::PhaseFieldFault<dim>;
      using Stress = SymmetricTensor<2,dim>;
      // Unequal vertex ages or rates can give different off-diagonal entries.
      struct RateMatrix
      {
          std::vector<double> diagonal, upper, lower;
          void fix_correction(unsigned int vertex);
          void factor();
          void solve(std::vector<double> &rhs) const;
        private:
          std::vector<double> second_upper;
          std::vector<int> pivots;
      };
      struct SampledCell
      {
        typename DoFHandler<dim>::active_cell_iterator cell;
        // Only supported points are retained. Their offsets in the compact
        // point list need not equal the Q8 indices used by the Stokes maps.
        std::vector<unsigned int> quadrature_indices;
      };
      std::vector<BulkPoint> sample_bulk(const LinearAlgebra::BlockVector &iterate,
                                         std::vector<SampledCell>         *sampled_cells,
                                         std::string                      *contact_report = nullptr) const;
      struct RawContact;
      std::vector<BulkPoint> sample_owned_points(const LinearAlgebra::BlockVector &iterate,
                                                 std::vector<SampledCell>         *sampled_cells,
                                                 RawContact                       &contact) const;
      void record_compression_probes(const LinearAlgebra::BlockVector &iterate,
                                     const RawContact                 &contact,
                                     const std::string                &outcome) const;
      bool allow_filtered_contact_closure = false;
      const FiniteElement<dim> &stress_element() const;
      std::vector<double> solve_rates(const LinearAlgebra::BlockVector &iterate) const;
      void prepare_iteration(const LinearAlgebra::BlockVector &iterate, bool &rebuild);
      void check_convergence(const LinearAlgebra::BlockVector &solution, bool &converged);
      Transport::CellStress recover_endpoint(const LinearAlgebra::BlockVector &solution);
      std::array<std::vector<double>,3> trial_tractions;
      std::string pending_contact_report; ///< Midpoint closure diagnostics awaiting step acceptance.
      void measure_section_tractions(const LinearAlgebra::BlockVector &solution);
      void accept_step(LinearAlgebra::BlockVector &solution);
      // The material owns both the physical parameters and the accepted curve.
      MaterialModel::PhaseFieldFault<dim> &material;
      std::array<std::vector<double>,3> section_tractions;
      std::vector<double> project_traction(const std::vector<BulkPoint> &points,
                                           const double                 length,
                                           const std::function<double(const BulkPoint &)> &value) const;
      std::vector<double> trial_rates;
      bool rates_converged = false;
      // Interior-seed mechanics uses Q8 cell moments of the complete physical response.
      // Freeze its projection defect while Stokes and the Q1 section are linearized.
      struct ProjectedResponse
      {
        std::vector<Stress> stress;      ///< DGQ2 projection of complete stage stress (Pa).
        std::vector<Stress> strain_rate; ///< DGQ2 projection of symmetric velocity gradient (1/s).
      };
      std::map<CellId,ProjectedResponse> projected_response;
      std::vector<double> projected_rates;

      /** DGQ2 moments of the boundary-spanning slip stress in Pa on owned
       * cells with section support. Rebuilt from prescribed or solved trial
       * rates before Stokes assembly. These are weak loads, never history. */
      std::map<CellId,std::vector<Stress>> boundary_slip_load;
      void project_boundary_slip_load(const LinearAlgebra::BlockVector &fields);
      Stress slip_stress(const Point<dim> &position, double phase) const;
      Stress parent_stress(const typename DoFHandler<dim>::active_cell_iterator &cell,
                           const Point<dim> &unit) const;
      Stress bulk_stress_offset(const typename DoFHandler<dim>::active_cell_iterator &cell,
                                const Point<dim> &position,
                                const Point<dim> &unit) const;
      Stress stokes_stress_offset(const typename DoFHandler<dim>::active_cell_iterator &cell,
                                  const Point<dim> &position,
                                  double phase) const;
      /** Replace trial moments and optionally measure the change from the last Stokes assembly. */
      double project_interior_response(const LinearAlgebra::BlockVector &iterate, bool compare_with_assembly);
      /** Owned DGQ2 rotated spatial parent in Pa. Apply the local Maxwell beta
       * after interpolation to each physical constitutive point. */
      std::map<CellId,std::vector<Stress>> rotated_parent_stress;

      /** Both directions of slip transfer use the same section rule. On affine cells
       * the Jacobian cancels in the mass solve. A trace cut changes the
       * right-hand side rule only for that cell's Maxwell endpoint. */
      const QGauss<dim> section_rule {8};
      FullMatrix<double> stress_basis;      ///< DGQ2 coefficients to section samples.
      FullMatrix<double> stress_projection; ///< Section samples to DGQ2 coefficients.
  };

  /** Physical Q1 rows for a single mature rate trial with frozen bulk fields
   * and accepted history. Picard and coupled Newton impose constraints only
   * after summing the signed forces over all ranks. */
  template <int dim>
  class FaultStokesCoupling<dim>::SectionBalance
  {
    public:
      explicit SectionBalance(unsigned int vertices);
      /** Accumulate a local point at the physical half-duration (s). Return
       * its response for the bulk derivative. Invalid samples are reported
       * collectively by sum() before either solver can use the rows. */
      std::optional<MaterialModel::Rheology::FaultTraction>
      add_point(const BulkPoint                               &point,
                const std::vector<double>                     &rates,
                const MaterialModel::Rheology::FaultResistance &law,
                double                                         half_duration);
      /** Replicate and validate the original rows collectively by material ID.
       * Supply the same locally owned points used in add_point(). Only a
       * vanishing global force scale needs their Q1 participation measures. */
      void sum(MPI_Comm comm, const std::vector<BulkPoint> &points);
      /** K dV, the negative derivative of the unconstrained force balance. Local. */
      std::vector<double> rate_tangent(const std::vector<double> &rate_direction) const;

      std::vector<double> residual; ///< Mechanical shear minus resistance integrated against chi N_i (Pa m).
      std::vector<double> scale;    ///< Integrated maximum of absolute driving shear and resistance (Pa m).

    private:
      friend class FaultStokesCoupling<dim>;
      RateMatrix tangent; ///< Negative force derivative with respect to vertex rates (Pa s).
      bool valid_weights = true;
      bool valid_samples = true;
  };

  /**
   * Linearization on one boundary-spanning trace at fixed accepted stress,
   * age, phase, geometry and timestep. Residual and section coefficients
   * are replicated by material vertex ID. The bulk couplings are stored
   * only on ranks owning cells in the normal support.
   */
  template <int dim>
  class FaultStokesCoupling<dim>::SectionLinearization
  {
    public:
      SectionBalance balance; ///< Unconstrained forces and rate tangent, including reactions.
      std::vector<bool> active; ///< Vertices at minimum speed with nonpositive driving residual.
      /** Maximum absolute free-row residual divided by the local traction scale. */
      double norm() const;
      /** Invert K on the free section rows. Prescribed speeds and active
       * lower bounds have zero correction. Local. */
      std::vector<double> solve_rates(std::vector<double> rhs) const;
      /** Apply the section derivative G to a ghosted, physically constrained
       * bulk increment (m/s, Pa). Includes the normal-traction filter. Collective. */
      std::vector<double> bulk_to_fault(const LinearAlgebra::BlockVector &physical_direction) const;
      /** Add B dV, the derivative of the assembled Stokes RHS (positive slip
       * work), to an owned two-block Stokes vector. Collective. */
      void add_slip_rhs(const std::vector<double> &rate_direction,
                        LinearAlgebra::BlockVector &rhs) const;

    private:
      friend class FaultStokesCoupling<dim>;
      SectionLinearization(const FaultStokesCoupling<dim> &coupling, const unsigned int vertices)
        : balance(vertices), coupling(coupling)
      {}
      bool rate_correction_is_fixed(unsigned int vertex) const;
      const FaultStokesCoupling<dim> &coupling;
      struct CellBlock
      {
        std::vector<types::global_dof_index> dofs;
        std::vector<unsigned int> vertices;
        // Local columns are physical velocity and pressure DoFs. Rows are
        // supported material vertices. load is B transposed before scatter.
        FullMatrix<double> shear, normal, load;
      };
      std::vector<CellBlock> cells;
      RateMatrix free_rates;
      std::vector<double> filter_diagonal, filter_upper;
      std::vector<double> friction_mass_diagonal, friction_mass_upper;
  };
}
#endif
