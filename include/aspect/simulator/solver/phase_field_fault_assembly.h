/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#ifndef _aspect_simulator_solver_phase_field_fault_assembly_h
#define _aspect_simulator_solver_phase_field_fault_assembly_h
#include <aspect/material_model/phase_field_fault/cohesive_curve_history.h>
#include <aspect/phase_field/fracture_rows.h>
#include <aspect/simulator/solver/growing_fault_step.h>
#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/la_parallel_block_vector.h>
#include <aspect/reconstructed_fault/nodal_cohesive_transfer.h>

namespace aspect::GrowingFault
{
  /** Equations for one cohesive fault timestep attempt. ASPECT's mapping
   * supplies gradients and weights at owned native points once per attempt.
   * The incoming material state stays fixed throughout Newton and recovery. */
  struct CohesiveFaultSystem
  {
      using Values = std::vector<double>;
      /** For h = Δt/2 the unknown blocks are h times midpoint velocity (m),
       * midpoint pressure divided by G (dimensionless) and midpoint Bernstein
       * damage coefficients. Corrections and residuals share this layout. */
      using MidpointVector = dealii::LinearAlgebra::distributed::BlockVector<double>;
      using Matrix=PhaseField::FractureRows::Matrix;
      using Index=PhaseField::FractureRows::Index;
      struct Shape
      {
        Stress strain; //!< 3-D deviator of a velocity shape's plane-strain symmetric gradient (1/m).
        double div=0., pressure=0., phase=0.;
      };
      struct Sample
      {
        Point<2> position;
        double area;      //!< Mapped quadrature weight (m²).
        double incoming_phase; //!< Parcel phase used for irreversibility and local mechanics.
        double accepted_phase; //!< Eulerian parent phase for the transport energy difference.
        std::vector<Shape> shapes;
      };
      /** Fixed normal quadrature. gamma multiplies local velocity DoFs
       * to form engineering shear. Multiply dr by the cut weight ds for area. */
      struct CutSample
      {
        unsigned int cut;
        double dr;
        Values gamma;
      };
      struct Cell
      {
        std::vector<Index> indices;
        std::vector<Sample> points;
        /** B = -integral psi div(phi) dA on independent shape functions,
         * including prescribed masters. Rows and columns index the two
         * corresponding lists of positions in indices. Units are metres. */
        FullMatrix<double> pressure_divergence;
        std::vector<unsigned int> pressure_shapes, velocity_shapes;
        std::vector<CutSample> cut_points;
        // Stationary cuts use the intact displacement stiffness and
        // whole-cell force moments divided by G (m), including prestress.
        FullMatrix<double> elasticity;
        Values midpoint_load, endpoint_load, initial_load;
      };
      /** Equations at one set of midpoint fields. Only endpoint recovery
       * fills the trial history and the curve data for the provider. */
      struct Evaluation
      {
        MidpointVector residual; //!< Signed equations, including constrained rows used for reactions.
        Matrix jacobian; // Local element blocks and borders for the exact curve derivative.
        /** finish_residual supplies both errors on every evaluation.
         * Recovery adds full-step energies and work for the material. */
        Balance step_diagnostics;
        History trial_history; //!< Full-step endpoint at midpoint locations, before outgoing transport.
        std::vector<Point<2>> nodal_stations; //!< Coordinates used for midpoint projection (m).
        dealii::Vector<double> nodal_rates; //!< Signed midpoint slip rates at curve vertices (m/s).
      };

      CohesiveFaultSystem(const SimulatorAccess<2>         &simulator,
                          const CohesiveCurveHistory<2>    &material,
                          const LinearAlgebra::BlockVector &solution);
      /** Allocate an initially zero vector with the three stage partitioners.
       * Ghost entries can receive contributions until finish_assembly(). */
      MidpointVector midpoint_vector() const;
      /** Sum contributions to their owners and refresh ghosts for evaluation. */
      void finish_assembly(MidpointVector &values) const;
      /** Collectively restore physical values of dependent velocity and pressure
       * DoFs from their independent masters after updating stage fields. */
      void distribute_hanging_values(MidpointVector &values) const;
      /** Evaluate an operation on each locally owned native cell, then agree on
       * any error before the next reduction. The callback must be rank-local.
       * An inadmissible trial can be retried. Other material or input errors
       * retain their diagnostic and abort on every rank. */
      void evaluate_owned_cells(const std::function<void(const CellId &, const Cell &)> &evaluate) const;
      enum class EvaluationMode
      {
        residual, linearization, endpoint_recovery
      };
      /** Each collective evaluation eliminates the vertex or cut slip rates
       * and tractions by solving the balance at the supplied fields.
       * Linearization adds the tangent. Endpoint recovery reconstructs
       * history and work over the full interval 2h from the same parent. */
      Evaluation assemble(const MidpointVector &fields, EvaluationMode mode) const;
      /** Maximum scaled free-row residual of a delivered, lifted correction in
       * the condensed physical equations for either backend. */
      static constexpr double prescribed_row_tolerance = 8.e-13;

      /** Solve one frozen linearization for explicit correction values on
       * locally owned independent stage rows. Supply wall and pressure datum
       * increments together with any prescribed phase increments. All other
       * independent rows satisfy (r + J d)_i = 0. The returned correction has
       * reconstructed hanging DoFs and updated ghosts. If requested, reaction
       * receives the unmasked r + J d on independent rows, including the
       * condensed curve response. All ranks must agree on requesting reaction. */
      MidpointVector solve_prescribed_rows(const Evaluation             &evaluation,
                                           const std::map<Index,double> &prescribed_increments,
                                           MidpointVector               *reaction = nullptr) const;
      /** Retry a direct correction for a stationary field stored in long
       * double. Accumulate defect corrections at that same precision before
       * testing the original free rows. All ranks receive the complete
       * increment in solver order. Requires a mesh without hanging nodes. */
      std::vector<long double>
      solve_refined_direct_correction(const Evaluation             &evaluation,
                                      const std::map<Index,double> &prescribed_increments) const;
      /** Classify all owned independent phase rows from the projected physical
       * gradient and supply bound-minus-current increments, together with the
       * wall and gauge increments. Exact projection ties bind and coincident
       * bounds always prescribe the unique feasible value. */
      std::map<Index,double> prescribed_newton_increments(const MidpointVector &fields,
                                                          const MidpointVector &physical_residual) const;
      /** Project the incoming wall increments onto the discrete continuity
       * constraint using the uncoupled Maxwell Stokes metric. */
      void restore_continuity(MidpointVector &fields) const;
      /** Substitute a positive phase search metric while retaining the exact
       * mechanics response to the resulting phase correction. */
      void use_phase_search_metric(Evaluation &evaluation) const;
      /** Solve two obstacle equilibria from the same accepted parent.
       * A bracketed loss stages a retry request for the time manager. */
      void solve_stationary_growth(LinearAlgebra::BlockVector &solution, History &trial, Balance &balance) const;
      /** Write midpoint velocity (m/s), midpoint pressure (Pa) and endpoint
       * phase to the trial ASPECT solution after a collective bounds check. */
      void write_trial_solution(const MidpointVector       &fields,
                                LinearAlgebra::BlockVector &solution) const;
      const SimulatorAccess<2> &sim;
      const CohesiveCurveHistory<2> &material;
      MPI_Comm comm;
      const double h;  //!< Half the attempted timestep (s).
      const double G;  //!< Shear modulus (Pa).
      const double B;  //!< Maxwell relaxation over h.
      const double Kf; //!< Fracture density scale Gc/(cw*ell) (Pa).
      const unsigned int field,phase_block;
      const Index solution_phase_begin; //!< Start of the selected phase block in the full ASPECT vector.
      const Index nv,phase_begin,n; //!< Start of pressure, start of phase, and end of physical rows.
      const unsigned int friction_dofs; //!< Number of eliminated resistance unknowns.
      const bool distributed; //!< Selected using the physical rows plus the algebraic curve borders.
      IndexSet owned, relevant; //!< Compact stage indices on this rank; direct solves import all rows.
      std::vector<std::shared_ptr<const dealii::Utilities::MPI::Partitioner>> partitioners;
      PhaseField::FractureRows fracture;
      std::map<CellId,Cell> cells;
      MidpointVector initial_fields, lower, upper, mass;
      std::map<Index,double> fixed; //!< Physical prescriptions on independent DoFs, in stage units.
      /** Geometric Q2/Q1 interpolation for the locally relevant stage entries.
       * Each dependent DoF refers only to independent masters, including those
       * whose stage values are subsequently prescribed on the wall. */
      AffineConstraints<double> hanging_nodes;
    private:
      void initialize_midpoint_fields();
      void initialize_geometric_constraints();
      void impose_midpoint_constraints();
      void cache_native_shapes();
      void cache_cut_shapes();
      void assemble_pressure(const Cell &cell, const MidpointVector &fields,
                             bool tangent, Evaluation &evaluation) const;
      void assemble_stationary(const MidpointVector &fields, EvaluationMode mode, Evaluation &evaluation) const;

      struct PointTrial
      {
        Stress strain_increment;
        double phase = 0.;
        MaterialFaultTrace<2>::Projection foot {};
      };
      using CellTrials = std::map<CellId, std::vector<PointTrial>>;

      struct CurveSolution
      {
        dealii::Vector<double> rates;     //!< Signed vertex rates (m/s).
        dealii::Vector<double> tractions; //!< Conjugate tractions (Pa).
        FullMatrix<double> traction_derivative; //!< Maps a bulk variation δb − δK f to δf (Pa).
      };

      CellTrials gather_bulk_contributions(const MidpointVector        &fields,
                                           const MaterialFaultTrace<2> &curve,
                                           const Stress                &slip_plane,
                                           NodalCohesiveTransfer       &transfer) const;
      CurveSolution solve_curve_balance(const MaterialFaultTrace<2>   &curve,
                                        const NodalCohesiveTransfer &transfer) const;
      void assemble_bulk_response(const MidpointVector &fields,
                                  EvaluationMode       mode,
                                  const Stress         &slip_plane,
                                  const CellTrials     &trials,
                                  const CurveSolution  &solution,
                                  Evaluation           &evaluation) const;
      void finish_residual(const MidpointVector &fields, Evaluation &evaluation) const;
      void finish_endpoint_recovery(const MidpointVector        &fields,
                                    const MaterialFaultTrace<2> &curve,
                                    const NodalCohesiveTransfer &transfer,
                                    const CurveSolution         &solution,
                                    Evaluation                  &evaluation) const;

      /** Compact index of a velocity, pressure or selected phase DoF. */
      Index stage_row(Index solution_row) const;
      /** Map a physical parent or prescribed value into the stage units. */
      double to_stage_units(Index row, double value) const;
      /** Recover midpoint velocity (m/s), midpoint pressure (Pa), or endpoint phase. */
      double solution_value(const MidpointVector &fields, Index row) const;
  };
}
#endif
