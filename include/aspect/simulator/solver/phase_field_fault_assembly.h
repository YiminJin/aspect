/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#ifndef _aspect_simulator_solver_phase_field_fault_assembly_h
#define _aspect_simulator_solver_phase_field_fault_assembly_h
#include <aspect/material_model/phase_field_fault/strip_material_history.h>
#include <aspect/phase_field/fracture_rows.h>
#include <aspect/simulator/solver/growing_fault_step.h>
#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/la_parallel_block_vector.h>
#include <aspect/material_model/phase_field_fault/growth_criterion.h>
#include <aspect/material_model/rheology/fault_resistance.h>

namespace aspect::GrowingFault
{
  /** Native quadrature integrals in the signed strip equation
   * V = V_free - mobility * resistance. Each owned material point contributes
   * its physical area divided by the current strip arclength. */
  struct SectionTransfer
  {
    explicit SectionTransfer(unsigned int n) : free_rate(n), mobility(n) {}

    /** Accumulate a free engineering shear rate (1/s) and its mobility
     * (1/(Pa s)), weighted by area_over_length (m), in one local strip. */
    void add(unsigned int strip,
             double       area_over_length,
             double       free_shear_rate,
             double       point_mobility);

    /** Collectively sum the owned contributions before solving the replicated
     * strip resistance law at this stage. */
    void sum(MPI_Comm comm);

    std::vector<double> free_rate; ///< Signed free strip rates (m/s).
    std::vector<double> mobility;  ///< Strip mobilities (m/(Pa s)).
  };

  /** Data for one attempt only. Shape gradients and weights are evaluated
   * by ASPECT's mapping at the owned native material points, once per attempt.
   * The stage vector is ordered by displacement increment h*v (m),
   * pressure p/G (dimensionless), and midpoint Bernstein phase coefficients.
   * Native history remains with the material until the simulator accepts a step. */
  struct FaultStageSystem
  {
      using Values = std::vector<double>;
      using StageVector = dealii::LinearAlgebra::distributed::BlockVector<double>;
      using Matrix=PhaseField::FractureRows::Matrix;
      using Index=PhaseField::FractureRows::Index;
      struct Shape
      {
        Stress strain; //!< 3-D deviator of a velocity shape's plane-strain symmetric gradient (1/m).
        double div=0., pressure=0., phase=0.;
      };
      struct Sample
      {
        std::optional<unsigned int> strip;
        Point<2> position;
        double area;      //!< Mapped quadrature weight (m²).
        double incoming_phase; //!< Parcel phase used for irreversibility and local mechanics.
        double accepted_phase; //!< Eulerian parent phase for the transport energy difference.
        double kernel=0.; //!< Compact direction-search weight frozen from the accepted front.
        std::vector<Shape> shapes;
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
      };
      struct Evaluation
      {
        StageVector residual;
        Matrix jacobian; // Local element blocks and borders for the exact strip derivative.
        Balance ledger;
        std::vector<MaterialModel::Rheology::SectionRoot> roots;
        History candidate;
        std::vector<Point<2>> nodal_stations; //!< Coordinates used for midpoint projection (m).
        dealii::Vector<double> nodal_rates; //!< Eliminated free curve rates (m/s) for the prescribed-curve pilot.
      };

      FaultStageSystem(const SimulatorAccess<2>         &simulator,
                       const StripMaterialHistory<2>    &material,
                       const LinearAlgebra::BlockVector &solution);
      /** Allocate an initially zero vector with the three stage partitioners.
       * Ghost entries can receive contributions until finish_assembly(). */
      StageVector stage_vector() const;
      /** Sum contributions to their owners and refresh ghosts for evaluation. */
      void finish_assembly(StageVector &values) const;
      /** Collectively restore physical values of dependent velocity and pressure
       * DoFs from their independent masters after updating stage fields. */
      void distribute_hanging_values(StageVector &values) const;
      /** Evaluate an operation on each locally owned native cell, then agree on
       * any error before the next reduction. The callback must be rank-local.
       * An inadmissible trial can be retried. Other material or input errors
       * retain their diagnostic and abort on every rank. */
      void evaluate_owned_cells(const std::function<void(const CellId &, const Cell &)> &evaluate) const;
      enum class EvaluationMode
      {
        residual, linearization, candidate_recovery
      };
      /** Collectively evaluate the physical rows at (h v, p/G, b). Linearization
       * also assembles their tangent. Candidate recovery reconstructs endpoint
       * fields and work at these stages from the immutable material parent. */
      Evaluation assemble_stage(const StageVector &stage_fields, EvaluationMode mode) const;
      /** Maximum scaled free-row residual of a delivered, lifted correction in
       * the condensed physical equations for either backend. */
      static constexpr double prescribed_row_tolerance = 8.e-13;

      /** Solve one frozen linearization for explicit correction values on
       * locally owned independent stage rows. Supply wall and pressure datum
       * increments together with any prescribed phase increments. All other
       * independent rows satisfy (r + J d)_i = 0. The returned correction has
       * reconstructed hanging DoFs and updated ghosts. If requested, reaction
       * receives the unmasked r + J d on independent rows, including the
       * condensed strip response. All ranks must agree on requesting reaction. */
      StageVector solve_prescribed_rows(const Evaluation             &evaluation,
                                        const std::map<Index,double> &prescribed_increments,
                                        StageVector                 *reaction = nullptr) const;
      /** Classify all owned independent phase rows from the projected physical
       * gradient and supply bound-minus-current increments, together with the
       * wall and gauge increments. Exact projection ties bind and coincident
       * bounds always prescribe the unique feasible value. */
      std::map<Index,double> prescribed_newton_increments(const StageVector &stage_fields,
                                                          const StageVector &physical_residual) const;
      /** Project the incoming wall increments onto the discrete continuity
       * constraint using the uncoupled Maxwell Stokes metric. */
      void restore_continuity(StageVector &stage_fields) const;
      /** Substitute a positive phase search metric while retaining the exact
       * mechanics response to the resulting phase correction. */
      void use_phase_search_metric(Evaluation &evaluation) const;
      /** Recover endpoint fields into the attempt's ASPECT solution vector, after
       * collectively checking the bounds of the extrapolated phase polynomial. */
      void write_candidate_fields(const StageVector          &stage_fields,
                                  LinearAlgebra::BlockVector &solution) const;
      const SimulatorAccess<2> &sim;
      const StripMaterialHistory<2> &material;
      MPI_Comm comm;
      const double h;  //!< Half the attempted timestep (s).
      const double G;  //!< Shear modulus (Pa).
      const double B;  //!< Maxwell relaxation over h.
      const double Kf; //!< Fracture density scale Gc/(cw*ell) (Pa).
      const unsigned int field,phase_block;
      const Index solution_phase_begin; //!< Start of the selected phase block in the full ASPECT vector.
      const Index nv,phase_begin,n; //!< Start of pressure, start of phase, and end of physical rows.
      const unsigned int friction_dofs; //!< Number of eliminated resistance unknowns.
      const bool distributed; //!< Selected using the physical rows plus the algebraic strip borders.
      IndexSet owned, relevant; //!< Compact stage indices on this rank; direct solves import all rows.
      std::vector<std::shared_ptr<const dealii::Utilities::MPI::Partitioner>> partitioners;
      PhaseField::FractureRows fracture;
      const SectionPressures friction_pressures;
      /** Solve on a replicated strip after the native moments have been reduced.
       * Both the residual assembly and the prospective plane search use the
       * same configuration, midpoint compression and incoming strip age. */
      MaterialModel::Rheology::SectionRoot solve_strip(unsigned int id, double free_rate, double mobility) const;
      /** Per-section constitutive requests, fixed throughout the attempted step. */
      std::vector<MaterialModel::Rheology::StripAttempt> strip_attempts;
      mutable std::optional<MaterialModel::Rheology::StripSolveWork> friction_work;
      std::map<CellId,Cell> cells;
      StageVector initial, lower, upper, mass;
      Values angles;
      std::map<Index,double> fixed; //!< Physical prescriptions on independent DoFs, in stage units.
      /** Geometric Q2/Q1 interpolation for the locally relevant stage entries.
       * Each dependent DoF refers only to independent masters, including those
       * whose stage values are subsequently prescribed on the wall. */
      AffineConstraints<double> hanging_nodes;
      std::vector<unsigned int> formed,eligible;
      /** Collective, once per attempt. Track the connected accepted graph and
       * freeze the material-point weights in the forward disk. */
      void freeze_direction_neighborhood();
      /** Local score and resistance at one prospective angle, using globally
       * reduced moments and the section compression frozen for this attempt. */
      OnsetScore score_plane(unsigned int section,
                             const double *moments,
                             const double *centered_moments,
                             double       angle) const;
      /** Collective, after a converged stage. Compare candidate planes at the
       * returned fields and request a fresh assembly when a trial angle turns. */
      bool select_prospective_planes(const StageVector &stage_fields);

    private:
      void initialize_stage_fields();
      void initialize_geometric_constraints();
      void impose_stage_constraints();
      void cache_native_shapes();

      /** Compact index of a velocity, pressure or selected phase DoF. */
      Index stage_row(Index solution_row) const;
      /** Map a physical parent or prescribed value into the stage units. */
      double to_stage_units(Index row, double value) const;
      /** Recover stage velocity (m/s), stage pressure (Pa), or endpoint phase. */
      double solution_value(const StageVector &stage_fields, Index row) const;
  };
}
#endif
