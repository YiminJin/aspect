/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#ifndef _aspect_midpoint_system_h
#define _aspect_midpoint_system_h
#include <aspect/material_model/phase_field_fault/strip_material_history.h>
#include <aspect/phase_field/midpoint_fracture.h>
#include <aspect/simulator/solver/midpoint_fault.h>
#include <deal.II/lac/la_parallel_block_vector.h>
#include <aspect/reconstructed_fault/onset_score.h>
#include <aspect/material_model/rheology/rate_and_state_friction.h>

namespace aspect::GrowingFault
{
  /** Data for one attempt only. Shape gradients and weights are evaluated
   * by ASPECT's mapping at the owned native material points, once per attempt.
   * The stage vector is ordered by displacement increment h*v (m),
   * pressure p/G (dimensionless), and midpoint Bernstein phase coefficients.
   * Native history remains with the material until the simulator accepts a step. */
  struct MidpointSystem
  {
    using Values = std::vector<double>;
    using StageVector = dealii::LinearAlgebra::distributed::BlockVector<double>;
    using Matrix=PhaseField::FractureRows::Matrix;
    using Index=PhaseField::FractureRows::Index;
    using HangingNodes = std::map<Index,std::vector<std::pair<Index,double>>>;
    struct Shape
    {
      Stress strain; //!< 3-D deviator of a velocity shape's plane-strain symmetric gradient (1/m).
      double div=0., pressure=0., phase=0.;
    };
    struct Sample
    {
      unsigned int strip;
      Point<2> position;
      double area;      //!< Mapped quadrature weight (m²).
      double old_phase; //!< Phase interpolated from accepted Bernstein coefficients.
      double kernel=0.; //!< Compact direction-search weight frozen from the accepted front.
      std::vector<Shape> shapes;
    };
    struct Cell
    {
      std::vector<Index> indices;
      std::vector<Sample> points;
    };
    struct Evaluation
    {
      StageVector residual;
      Matrix jacobian; // Local element blocks and borders for the exact strip derivative.
      Balance ledger;
      std::vector<MaterialModel::Rheology::SectionRoot> roots;
      History candidate;
    };

    MidpointSystem(const SimulatorAccess<2>         &simulator,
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
    /** Collectively assemble the physical residual and optional exact tangent
     * at (h v, p/G, b). With publish enabled, recover a candidate endpoint
     * from these same stages. The material keeps its accepted parent. */
    Evaluation assemble_stage(const StageVector &stage_fields, bool tangent, bool publish) const;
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
    /** Solve the linearized obstacle with the selected direct or distributed
     * solver, including the signed low-rank derivative of each strip. The distributed
     * solver optionally seeds and returns rank-owned free phase rows. */
    StageVector solve_linearized_obstacle(const Evaluation  &evaluation,
                                          const StageVector &stage_fields,
                                          const FreePhaseRows *hint = nullptr,
                                          FreePhaseRows       *free_rows = nullptr) const;
    /** Move from a feasible correction toward the unconstrained trial. Return
     * the first blocking fraction and the bound reached on this coefficient.
     * A fraction of one admits the whole trial. All values are phase increments. */
    static std::pair<double,double> blocking_phase_increment(const double feasible,
                                                             const double trial,
                                                             const double lower,
                                                             const double upper)
    {
      if (trial >= lower && trial <= upper)
        return {1.,trial};
      const double bound = trial < lower ? lower : upper;
      return {std::max(0., (bound - feasible) / (trial - feasible)), bound};
    }

    /** A positive result measures the violation of the multiplier sign on
     * an active phase bound, in units of the mass-scaled phase residual. */
    static double phase_multiplier_violation(const bool at_lower, const double gradient, const double mass)
    {
      return (at_lower ? -gradient : gradient) / mass;
    }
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
    const Index nv,phase_begin,n; //!< Start of pressure, start of phase, and end of physical rows.
    const bool distributed; //!< Selected using the physical rows plus the algebraic strip borders.
    IndexSet owned, relevant; //!< Compact stage indices on this rank; direct solves import all rows.
    std::vector<std::shared_ptr<const dealii::Utilities::MPI::Partitioner>> partitioners;
    PhaseField::FractureRows fracture;
    const SectionPressures friction_pressures;
    /** Solve on a replicated strip after the native moments have been reduced.
     * Both the residual assembly and the prospective plane search use the
     * same configuration, midpoint compression and incoming strip age. */
    MaterialModel::Rheology::SectionRoot solve_strip(unsigned int id, double free_rate, double mobility) const;
    const MaterialModel::Rheology::RateStateHistory *const rsf;
    Values slip_fractions; //!< Effective full-step slip budgets; infinity when uncapped.
    mutable MaterialModel::Rheology::StripSolveWork friction_work; //!< Attempt-local, replicated counters.
    std::map<CellId,Cell> cells;
    StageVector initial, lower, upper, mass;
    Values angles;
    std::map<Index,double> fixed; //!< Physical prescriptions on independent DoFs, in stage units.
    /** Geometric Q2/Q1 interpolation for the locally relevant stage entries.
     * Each dependent DoF refers only to independent masters, including those
     * whose stage values are subsequently prescribed on the wall. */
    HangingNodes hanging_nodes;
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
      /** Apply the one-at-a-time bound policy on distributed row owners. */
      StageVector solve_distributed_obstacle(const Evaluation    &evaluation,
                                             const StageVector   &stage_fields,
                                             const FreePhaseRows *hint,
                                             FreePhaseRows       *free_rows) const;
  };
}
#endif
