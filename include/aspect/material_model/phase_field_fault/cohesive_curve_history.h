/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#ifndef _aspect_material_model_phase_field_fault_cohesive_curve_history_h
#define _aspect_material_model_phase_field_fault_cohesive_curve_history_h
#include <aspect/material_model/rheology/friction_normal_stress.h>
#include <aspect/simulator/solver/dg_transport.h>
#include <aspect/reconstructed_fault/material_fault_trace.h>
#include <aspect/material_model/rheology/cohesive_maxwell.h>
#include <aspect/material_model/rheology/fault_resistance.h>
#include <aspect/material_model/phase_field_fault/stationary_cut_history.h>

#include <deal.II/base/parsed_function.h>
#include <set>
#include <optional>

namespace aspect::GrowingFault
{
  /** A stage is the midpoint of a physical step. Tensors retain zz in plane
   * strain. This state belongs to one native point on the current material mesh. */
  struct PointHistory : MaxwellState
  {
    double signed_shear=0., absolute_shear=0.;
    template <class Archive> void serialize(Archive &ar, const unsigned int)
    {
      ar &stress &cohesive_strain &signed_shear &absolute_shear;
    }
  };

  /** Attempt-local histories on the native quadrature. Compare the transported
   * energy at phase to the old Eulerian energy at accepted_phase. */
  struct IncomingPoint : PointHistory
  {
    double phase = 0.;
    double accepted_phase = 0.;
  };

  /** The material vertices are replicated. Each rank owns its cell quadrature history. */
  struct History
  {
    unsigned int step=0;
    double time=0.;
    // Signed midpoint speed (m/s), conjugate traction (Pa) and accumulated
    // slip (m), indexed by material vertex on a prescribed cohesive curve.
    std::vector<double> vertex_rates, vertex_tractions, vertex_slip;
    std::map<CellId,std::vector<PointHistory>> cells;
    std::optional<StationaryState> stationary; //!< Alternative collocated history, no vertex unknowns.
  };

  /** Full-step energies and work per unit out-of-plane thickness (J/m).
   * Prescribed-velocity work includes both wall and interior reactions. */
  struct Balance
  {
    double bulk = 0., cohesive = 0., fracture = 0.;
    double prescribed_velocity_work = 0.;
    double bulk_loss = 0., cohesive_loss = 0., friction_work = 0.;
    double compliance_remainder = 0., phase_work = 0., storage_change = 0.;
    double transport_energy = 0.; //!< Sum of the stored-energy changes on both transport legs (J/m).
    double outgoing_transport_energy = 0.; //!< Endpoint leg of transport_energy (J/m).
    double projection_energy = 0.; //!< Stored-energy change in the endpoint DG projection (J/m).
    double adjoint_defect = 0.;   //!< Native friction work minus curve work (J/m).
    double mechanical = 0., kkt = 0.; //!< Scaled mechanical and phase convergence measures.
    unsigned int iterations=0;
    template <class Archive> void serialize(Archive &ar, const unsigned int)
    {
      ar &bulk &cohesive &fracture &prescribed_velocity_work &bulk_loss &cohesive_loss &friction_work
      &compliance_remainder &phase_work &storage_change &adjoint_defect &mechanical &kkt &iterations &transport_energy &projection_energy;
    }
  };

  /**
   * The material owns accepted native tensor records indexed by cell and quadrature
   * point, replicated vertex records and the constitutive state at curve stations.
   *
   * The midpoint solver uses the same accepted parent for every assembly and
   * retry. It stages one endpoint, including its work ledger. The material
   * promotes that endpoint only after the simulator accepts the step.
   */
  template <int dim>
  class CohesiveCurveHistory
  {
    public:
      CohesiveCurveHistory(const SimulatorAccess<dim> &simulator,
                           ParameterHandler           &prm,
                           unsigned int                phase_field_index);

      /** Declare geometry, Maxwell and resistance inputs for a prescribed cohesive curve. */
      static void declare_parameters(ParameterHandler &prm);

      /**
       * Bind native stress (Pa) to the initialized xx, yy and xy DG fields
       * after each startup mesh pass, before observers and mechanics. On
       * restart, restore the saved native tensors, replicated vertex records
       * and law-owned state once the mesh is available. Collective.
       */
      void initialize_native_history(const std::array<unsigned int,3> &stress_fields);

      /** Query the prescribed curve at physical time in seconds. Check its
       * single shear plane, interior support vertices and material ordering
       * against the simulation box and bound vertex count. Local operation. */
      MaterialFaultTrace<2> curve_at(double time) const;

      /** Before mesh refinement, attach accepted point history to its owning
       * cells for migration by p4est. A rejected trial is disposable. Collective. */
      void prepare_history_transfer(parallel::distributed::Triangulation<dim> &mesh);

      /** Rebuild cell rules and recover accepted records on the new owners
       * after FE prolongation. Physical time and vertex history stay fixed. Collective. */
      void finish_history_transfer(parallel::distributed::Triangulation<dim> &mesh,
                                   const std::array<unsigned int,3>            &stress_fields);

      /** Null for transported nodal mechanics. */
      const StationaryLayout *stationary_layout() const
      {
        return layout.get();
      }
      /** Publish the diagnostic cell averages to the supplied field vector.
       * Collective on the simulator communicator. */
      void write_stationary_fields(const History &state,
                                   const std::array<unsigned int,3> &stress_fields,
                                   LinearAlgebra::BlockVector &fields) const;

      /** Whether the incoming parcel phase is prescribed during mechanics. */
      bool phase_is_fixed() const
      {
        return fix_phase;
      }

      /** Check the spacing, quadrature and coarsening policy required to
       * transfer the accepted native history. Local, with no state change. */
      void validate_refinement() const;

      /** Whether the cell rules and accepted point history exist on this mesh. Local. */
      bool has_native_history() const
      {
        return cell_rules.has_value();
      }

      /** Native points and reference weights on an owned Cartesian cell. */
      const Quadrature<2> &native_quadrature(const CellId &id) const
      {
        return cell_rules->at(id);
      }

      const History *staged_endpoint() const
      {
        return trial.get();
      }

      /** Publish the staged endpoint and advance law-owned state by the accepted duration (s). */
      void accept_endpoint(double duration);

      /** Discard the preceding trial before rebuilding from the accepted parent. */
      void begin_attempt();

      /** Collectively carry accepted phase, stress (Pa) and mobile strain
       * to the midpoint over the first half-step (s). Keep this incoming
       * material state fixed during every evaluation of the mechanics. */
      void transport_accepted_to_midpoint(const std::array<unsigned int,3>  &stress_fields,
                                          const LinearAlgebra::BlockVector &accepted_fields,
                                          const Transport::StressInflow    &inflow,
                                          double                            start,
                                          double                            half_step);

      /** Collectively transport the converged trial from the midpoint over
       * the remaining half-step (s). Both the updated native trial and the
       * private DG endpoint fields remain provisional until acceptance. */
      void transport_trial_to_endpoint(const std::array<unsigned int,3>  &stress_fields,
                                       const LinearAlgebra::BlockVector &stage_fields,
                                       const Transport::StressInflow    &inflow,
                                       double                            midpoint,
                                       double                            half_step,
                                       LinearAlgebra::BlockVector       &endpoint_fields);

      /** Full FE parent for geometry queries. The phase block has been advected
       * from the accepted parent to the midpoint with its velocity. */
      const LinearAlgebra::BlockVector &incoming_phase_field() const
      {
        return parcel_fields;
      }

      /** Read the incoming material tensors at native points in quadrature order.
       * Valid from the field stage until acceptance or mesh replacement. Local. */
      const std::vector<IncomingPoint> &transported_parent(const CellId &cell) const
      {
        return parcel_parent.at(cell);
      }

      /** Keep a converged endpoint and its full-interval work (J/m) until the repeat decision. */
      void stage_candidate(History &&candidate, const Balance &ledger);

      /** Collectively gather accepted native records and write their checkpoint on rank zero. */
      void save(std::map<std::string,std::string> &status) const;

      /** Read the checkpoint metadata. The mesh-restoration callback rebinds the native points. */
      void load(const std::map<std::string,std::string> &status);

      /** Read the accepted endpoint once the native rules have been built. */
      const History &history() const
      {
        require_native_history();
        return accepted;
      }
      /** False at initialization and for legacy checkpoints without work data. */
      bool has_accepted_balance() const
      {
        return balance_available;
      }
      const Balance &balance() const
      {
        AssertThrow(balance_available,ExcMessage("No accepted balance is available for this growing fault checkpoint or initial state."));
        return last_balance;
      }
      /** Prescribed positive compression (Pa) for signed curve and stationary cut resistance. */
      double curve_compression() const
      {
        AssertThrow(!normal_stress.uses_adiabat(),ExcMessage("Signed curve resistance requires prescribed compression."));
        return prescribed_compression;
      }

      unsigned int phase_field() const
      {
        return phase_field_index;
      }
      const CohesiveMaxwell &maxwell() const
      {
        return point_law;
      }
      const MaterialModel::Rheology::FaultResistance &friction() const
      {
        return *resistance_law;
      }
    private:
      /** Bind native stress to the DG polynomial on all owned cells at startup,
       * or only the supplied children after refinement. The other native
       * history variables retain their values. Collective. */
      void sample_stress_fields(const LinearAlgebra::BlockVector &solution,
                                const std::array<unsigned int,3> &stress_fields,
                                const std::set<CellId>           *children = nullptr);

      void require_native_history() const
      {
        AssertThrow(has_native_history(), ExcMessage("Native rules and history are available after initial composition "
                                                     "setup or checkpoint mesh restoration."));
      }

      /** The owning material supplies the fixed mesh, reference pressure and MPI communicator. */
      const SimulatorAccess<dim> &simulator;

      bool fix_phase;
      bool stationary;
      std::unique_ptr<StationaryLayout> layout;
      unsigned int quadrature_order;
      const unsigned int phase_field_index;
      unsigned int transfer_handle = numbers::invalid_unsigned_int;
      double prescribed_compression; //!< Constant compression in Pa when that source is selected.
      MaterialModel::Rheology::FrictionNormalStress normal_stress;
      CohesiveMaxwell point_law;
      std::unique_ptr<MaterialModel::Rheology::FaultResistance> resistance_law;
      std::optional<std::map<CellId,Quadrature<2>>> cell_rules;
      void build_cartesian_cell_rules();
      History accepted;
      std::map<CellId,std::vector<IncomingPoint>> parcel_parent;
      std::unique_ptr<History> trial;
      Balance last_balance,trial_balance;
      bool balance_available=false;
      /** Deferred until ASPECT restores the mesh and reconstructs native rules. */
      std::string checkpoint_bytes;
      Functions::ParsedFunction<dim> inlet_strain {3};
      LinearAlgebra::BlockVector parcel_fields; //!< Scratch for this attempt, never checkpointed.
      std::vector<double> checkpoint_parameters() const;

      /** Projection, unresolved native values and conjugate bounds for one
       * transport leg. Neither leg retains scratch data from its predecessor. */
      struct MobileStrainLeg;
      MobileStrainLeg project_mobile_strain(unsigned int                     stress_field,
                                            const History                   &source,
                                            const LinearAlgebra::BlockVector &fields,
                                            double                           time);
      Transport::ScalarInflow<dim> phase_inflow() const;
      /** Advect both tensors with the accepted velocity. On return the
       * strain argument contains the resolved increment for reconstruction. */
      Transport::CellStress advect_tensors(const std::array<unsigned int,3>   &stress_fields,
                                           const Transport::StressInflow     &stress_inflow,
                                           const Transport::ScalarInflow<dim> &phase_boundary,
                                           double                             start,
                                           double                             duration,
                                           MobileStrainLeg                   &mobile_strain,
                                           const Transport::CellStress       *projected_stress = nullptr);
      std::map<CellId,std::vector<IncomingPoint>>
      transported_native_history(const Transport::CellStress      &stress,
                                 const MobileStrainLeg            &mobile_strain,
                                 unsigned int                     stress_field,
                                 const History                    &source,
                                 const LinearAlgebra::BlockVector &fields,
                                 const LinearAlgebra::BlockVector &arriving,
                                 double                           end_time,
                                 double                           duration);
  };
}
#endif
