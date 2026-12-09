/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#ifndef _aspect_material_model_phase_field_fault_strip_material_history_h
#define _aspect_material_model_phase_field_fault_strip_material_history_h
#include <aspect/material_model/rheology/friction_normal_stress.h>
#include <aspect/simulator/solver/dg_transport.h>
#include <aspect/material_model/rheology/cohesive_maxwell.h>
#include <aspect/reconstructed_fault/material_sections.h>
#include <aspect/material_model/rheology/fault_resistance.h>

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

  /** Replicated, ordered material-strip history. Slip is signed and in metres. */
  struct SectionHistory
  {
    double slip = 0.;       //!< Accumulated signed slip (m).
    double angle = 0.;      //!< Plane angle relative to the seed tangent (rad).
    double rate = 0.;       //!< Signed midpoint rate of the accepted interval (m/s).
    double resistance = 0.; //!< Signed resistance at that rate and stage age (Pa).
    bool formed=false;
    template <class Archive> void serialize(Archive &ar, const unsigned int)
    {
      ar &slip &angle &rate &resistance &formed;
    }
  };

  /** Pressures (Pa) at which the signed strip roots are solved. Spatial
   * prescriptions also retain their physical stations for endpoint output. */
  struct SectionPressures
  {
    std::vector<double> values;
    std::vector<Point<2>> stations;
  };

  /** Accepted or trial endpoint at one physical clock. Every rank has all
   * strip records and pressure stations. Each rank owns the native points in
   * its cells, ordered by the material quadrature rule. */
  struct History
  {
    unsigned int step=0;
    double time=0.;
    std::vector<SectionHistory> sections;
    // Signed midpoint speed (m/s), conjugate traction (Pa) and accumulated
    // slip (m), indexed by material vertex on a prescribed cohesive curve.
    std::vector<double> vertex_rates, vertex_tractions, vertex_slip;
    SectionPressures friction_pressures;
    std::map<CellId,std::vector<PointHistory>> cells;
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
    double adjoint_defect = 0.;   //!< Native friction work minus signed strip work (J/m).
    double mechanical = 0., kkt = 0.; //!< Scaled mechanical and phase convergence measures.
    unsigned int iterations=0;
    template <class Archive> void serialize(Archive &ar, const unsigned int)
    {
      ar &bulk &cohesive &fracture &prescribed_velocity_work &bulk_loss &cohesive_loss &friction_work
      &compliance_remainder &phase_work &storage_change &adjoint_defect &mechanical &kkt &iterations &transport_energy &projection_energy;
    }
  };

  /**
   * Material state for the growing fault. Native tensor records
   * follow the owned (CellId, quadrature point) pairs. Ordered strip records
   * and their pressure stations are replicated on every rank. The selected
   * signed resistance law owns any additional strip state, including RSF age.
   *
   * The midpoint solver uses the same accepted parent for every assembly and
   * retry. It stages one endpoint, including its work ledger. The material
   * promotes that endpoint only after the simulator accepts the step.
   */
  template <int dim>
  class StripMaterialHistory
  {
    public:
      StripMaterialHistory(const SimulatorAccess<dim> &simulator,
                           ParameterHandler           &prm,
                           unsigned int                phase_field_index);

      /** Declare geometry, Maxwell and resistance inputs for the strip formulation. */
      static void declare_parameters(ParameterHandler &prm);

      /**
       * Bind native stress (Pa) to the initialized xx, yy and xy DG fields
       * after each startup mesh pass, before observers and mechanics. On
       * restart, restore the saved native tensors, replicated strip records
       * and law-owned state once the mesh is available. Collective.
       */
      void initialize_native_history(const std::array<unsigned int,3> &stress_fields);

      /** Before mesh refinement, attach accepted point history to its owning
       * cells for migration by p4est. A rejected trial is disposable. Collective. */
      void prepare_history_transfer(parallel::distributed::Triangulation<dim> &mesh);

      /** Rebuild cell rules and recover accepted records on the new owners
       * after FE prolongation. Physical time and strip history stay fixed. Collective. */
      void finish_history_transfer(parallel::distributed::Triangulation<dim> &mesh,
                                   const std::array<unsigned int,3>            &stress_fields);

      /** Whether the incoming parcel phase and established strip planes are prescribed during mechanics. */
      bool phase_is_fixed() const
      {
        return fix_phase;
      }

      /** Maximum physical station width (m), or zero for the legacy uniform grid. Local. */
      double target_strip_width() const
      {
        return requested_strip_width;
      }

      /** Check the spacing, quadrature and coarsening policy required to
       * transfer the accepted native history. Local, with no state change. */
      void validate_refinement() const;

      /** Tangent projection (m) one phase length behind the prescribed seed
       * tip. Mechanics starts at the first strip midpoint at or beyond this
       * coordinate, including when the nominal point is outside the box.
       * Local; requires the native station partition. */
      double incoming_seed_coordinate() const;

      /** Physical incoming seed point used to anchor phase connectivity.
       * Follow the incoming seed tangent back for one phase length, stopping
       * at the wall if reached first. Local and available before native rules. */
      Point<2> incoming_seed_anchor() const;

      /** Unit seed tangent available before native rule construction. Local. */
      Tensor<1,2> seed_tangent() const
      {
        return MaterialSections::seed_tangent(seed_angle_degrees);
      }

      /** Whether the material-strip rules and accepted point history exist on this mesh. Local. */
      bool has_native_history() const
      {
        return geometry || cell_rules.has_value();
      }

      /** Native points and reference weights on an owned cell. Ordinary growing
       * faults integrate strip intersections. Prescribed curves use a tensor rule. */
      const Quadrature<2> &native_quadrature(const CellId &id) const
      {
        return cell_rules ? cell_rules->at(id) : sections().cells.at(id).quadrature;
      }

      bool has_material_sections() const
      {
        return geometry != nullptr;
      }

      const History *staged_endpoint() const
      {
        return trial.get();
      }

      /** Publish the staged endpoint and advance law-owned state by the accepted duration (s). */
      void accept_endpoint(double duration);

      /** Discard the preceding trial and prepare the pressure for this midpoint solve. */
      void begin_attempt();

      /** Advance damage, both tensors and native inventories together from the
       * specified source. The first leg supplies the immutable midpoint parent,
       * the second leg completes the trial for publication on acceptance. */
      void transport_history_leg(const std::array<unsigned int,3> &stress_fields,
                                 const LinearAlgebra::BlockVector &source_fields,
                                 const Transport::StressInflow    &inflow,
                                 double                           start,
                                 double                           duration,
                                 bool                             outgoing,
                                 LinearAlgebra::BlockVector       &destination);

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

      /** Replicated section endpoints awaiting publication, or null on initialization/failure. */
      const std::vector<SectionHistory> *staged_sections() const
      {
        return trial ? &trial->sections : nullptr;
      }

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
      /**
       * Read the fixed material rules built in the first midpoint attempt or
       * in the checkpoint mesh-restoration callback. Local, including on MPI.
       */
      const MaterialSections &sections() const
      {
        require_native_history();
        AssertThrow(geometry, ExcMessage("This material has no strip partition."));
        return *geometry;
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
      /** Prescribed positive compression (Pa) for the rate-strengthening curve pilot. */
      double curve_compression() const
      {
        AssertThrow(!normal_stress.uses_adiabat(),ExcMessage("Signed curve RSF requires prescribed compression."));
        return prescribed_compression;
      }

      /** Freeze the per-strip compression (Pa) from the accepted graph for one attempt. */
      SectionPressures section_pressures() const;
      /** Furthest seed-connected formed station with phase trace at least 0.05.
       * Both traces at a DG interface are considered. The caller supplies the
       * FE solution and planes at the same clock. Collective on the mesh. */
      Point<2> phase_supported_tip(const std::vector<double>           &angles,
                                   const std::vector<unsigned int>     &formed,
                                   const LinearAlgebra::BlockVector    &solution) const;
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
      const Point<2> &seed_tip() const
      {
        return seed_tip_position;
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
      unsigned int quadrature_order;
      const unsigned int phase_field_index;
      double seed_angle_degrees=0.;
      double requested_strip_width=0.;
      unsigned int transfer_handle = numbers::invalid_unsigned_int;
      double prescribed_compression; //!< Constant compression in Pa when that source is selected.
      MaterialModel::Rheology::FrictionNormalStress normal_stress;
      /** Local friction pressure lookup for the current attempt, in Pa. */
      std::function<double(const Point<dim> &)> stage_pressure;
      Point<2> seed_tip_position;
      CohesiveMaxwell point_law;
      std::unique_ptr<MaterialModel::Rheology::FaultResistance> resistance_law;
      std::unique_ptr<MaterialSections> geometry;
      std::optional<std::map<CellId,Quadrature<2>>> cell_rules;
      void build_cartesian_cell_rules();
      History accepted;
      std::map<CellId,std::vector<IncomingPoint>> parcel_parent;
      std::unique_ptr<History> trial;
      Balance last_balance,trial_balance;
      bool balance_available=false;
      /** Deferred until ASPECT restores the mesh and reconstructs native rules. */
      std::string checkpoint_bytes;
      std::map<CellId,std::vector<Tensor<1,5>>> native_remainder;
      Functions::ParsedFunction<dim> inlet_strain {3};
      // Range of signed elastic shear traction/G among accepted and inflowing
      // damaged parcels. This passive scalar is invariant during transport.
      double minimum_conjugate, maximum_conjugate;
      Transport::CellStress project_mobile_strain(unsigned int                     stress_field,
                                                  const History                   &source,
                                                  const LinearAlgebra::BlockVector &fields,
                                                  double                           time);
      std::map<CellId,std::vector<IncomingPoint>>
      transported_native_history(const Transport::CellStress      &stress,
                                 const Transport::CellStress      &strain_increment,
                                 unsigned int                     stress_field,
                                 const History                    &source,
                                 const LinearAlgebra::BlockVector &fields,
                                 const LinearAlgebra::BlockVector &arriving,
                                 double                           end_time,
                                 double                           duration);
      /** Cartesian recoverable strain per mobile fraction on an incoming
       * physical face, evaluated with its prescribed damage at stage time (s). */
      void inflow_mobile_strain(const History    &source,
                               const Point<dim> &point,
                               double            time,
                               double            phase,
                               Vector<double>   &values);

      void include_parcel_traction(double phase, const Stress &strain, const Stress &plane);
      LinearAlgebra::BlockVector parcel_fields; //!< Scratch for this attempt, never checkpointed.
      std::vector<double> checkpoint_parameters() const;
  };
}
#endif
