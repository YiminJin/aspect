/*
  This file is part of ASPECT, distributed under the GNU General Public
  License version 2 or later. See the file LICENSE for details.
*/

#ifndef _aspect_material_model_phase_field_fault_h
#define _aspect_material_model_phase_field_fault_h

#include <aspect/material_model/rheology/fault_maxwell.h>
#include <aspect/material_model/equation_of_state/linearized_incompressible.h>
#include <aspect/simulator/solver/fault_stokes_coupling.h>
#include <aspect/material_model/rheology/friction_normal_stress.h>

namespace aspect
{
  namespace GrowingFault
  {
    template <int dim> class StripMaterialHistory;
    struct History;
    struct Balance;
  }

  namespace MaterialModel
  {
    /**
     * Plane-strain phase-field fault material. The method of the configured
     * phase composition selects the mechanical formulation. A prescribed
     * trace stores positive slip speeds on ordered material vertices and
     * accepted spatial deviatoric stresses (xx, yy, xy in Pa) in DG fields.
     * Midpoint evolution of an AT1 or CZM phase couples signed rates on strips to
     * the same transported DG stress and a recoverable cohesive strain at
     * native integration points.
     * The selected resistance law owns its optional constitutive state.
     * Both formulations publish history after the simulator accepts the step.
     *
     * @ingroup MaterialModels
     */
    template <int dim>
    class PhaseFieldFault : public Interface<dim>, public SimulatorAccess<dim>
    {
      public:
        PhaseFieldFault();
        ~PhaseFieldFault() override;

        /** Return the mature section operator when the simulator should solve the
         * boundary-spanning fault and bulk equations in one Newton correction. */
        FaultStokesCoupling<dim> *coupled_newton_operator()
        {
          return use_coupled_newton ? coupling.get() : nullptr;
        }

        /**
         * After parsing, return whether this composition is one of the three
         * DG fields carrying the material's accepted physical stress.
         */
        bool owns_stress_field(const unsigned int compositional_index) const
        {
          return std::find(stress_fields.begin(), stress_fields.end(), compositional_index) != stress_fields.end();
        }

        /** Collectively prepare the incoming stress for one plane-strain mechanics
         * attempt. Use the accepted velocity and DG stresses (xx, yy, xy in Pa)
         * to the midpoint receivers. Cohesive strips also carry recoverable
         * strain. Preparation rebuilds trial data from the accepted parent. */
        void prepare_stress_history_for_attempt();

        /** Give the Stokes iterate its midpoint phase after the ordinary
         * composition sweep has supplied the mature endpoint phase. */
        void use_midpoint_phase(LinearAlgebra::BlockVector &fields);

        /** Transport the recovered full-duration histories from their
         * midpoint locations to the endpoint before the repeat decision. */
        void stage_transported_endpoint(const LinearAlgebra::BlockVector &fields);

        /** Whether the midpoint phase method selects coupled bulk mechanics and
         * native cohesive history. This includes frozen damage on a prescribed
         * cohesive curve, whose free rates are nodal rather than per strip. */
        bool uses_coupled_phase_mechanics() const
        {
          return strips != nullptr;
        }

        /** Compatibility query for plugins written against the original strip solver. */
        bool uses_growing_strips() const
        {
          return uses_coupled_phase_mechanics();
        }

        /**
         * Read the strip material after parameter parsing. Its mesh-dependent
         * rules and history are available after initial composition setup on
         * a fresh run, or after mesh restoration on a resumed run.
         */
        const GrowingFault::StripMaterialHistory<dim> &strip_history() const;

        /** Stage the jointly converged strip endpoint and work ledger.
         * The material publishes them only when ASPECT accepts the timestep. */
        void stage_strip_endpoint(GrowingFault::History &&endpoint, const GrowingFault::Balance &balance);

        static void declare_parameters(ParameterHandler &prm);
        void parse_parameters(ParameterHandler &prm) override;

        void initialize() override;
        void update() override;
        bool is_compressible() const override;
        void evaluate(const MaterialModelInputs<dim> &in,
                      MaterialModelOutputs<dim>      &out) const override;
        void create_additional_named_outputs(MaterialModelOutputs<dim> &out) const override;

        /** Return the accepted trace geometry, slip (m) and rate (m/s) in material ID order. */
        const std::vector<typename MaterialFaultTrace<dim>::Label> &labels() const;

        /** Return the time-independent prescribed speeds (m/s) in material ID order.
         * An empty entry identifies a free station. The array is replicated and
         * can be read locally after parameter setup. */
        const std::vector<std::optional<double>> &prescribed_slip_speeds() const
        {
          require_accepted_trace();
          return station_speed_targets;
        }

        /** Replicated material-ID rates (m/s) for timestep selection before publication.
         * The completed vector is empty when the attempt has no converged candidate.
         * Reading either vector leaves the accepted state and the candidate intact. */
        struct RatePrediction
        {
          const Rheology::FaultResistance &law;
          std::vector<double> parent, completed;
        };
        RatePrediction timestep_rates() const;

        /** Return accepted ages (s) in material ID order, or an empty vector for a state-free law. */
        const std::vector<double> &label_ages() const;

        /** Accepted consistent Q1 tractions in Pa, ordered by material ID.
         * The arrays contain raw compression, friction compression, and shear
         * (including radiation damping). Read-only and noncollective. */
        const std::array<std::vector<double>,3> &section_tractions() const
        {
          require_accepted_trace();
          return coupling->accepted_tractions();
        }

        /** Return the accepted surface Maxwell memory (Pa m) in material ID order. */
        const std::vector<double> &label_memory() const
        {
          require_accepted_trace();
          return maxwell_memory;
        }

        /** Return the normalized slip distribution associated with the accepted trace. */
        const FaultPhaseProfile<dim> &phase_profile() const
        {
          require_accepted_trace();
          return accepted->profile;
        }

        /** Profile currently used by the mature mechanics rows, including
         * their material stations and projected normal integrals. */
        const FaultPhaseProfile<dim> &mechanical_phase_profile() const
        {
          require_accepted_trace();
          return candidate ? candidate->profile : accepted->profile;
        }

        /** Check pressure anchoring against the number of independent prescribed
         * stage pressure coefficients, the traction boundaries and the friction model. */
        void check_stage_pressure_datum(unsigned int n_data) const;

        /** Mature stage stress (Pa), including signed slip, for the supplied
         * symmetric stage velocity gradient (1/s). Uses the current attempt's
         * rotated parent and trial rates, before the boundary slip projection. */
        SymmetricTensor<2,dim>
        stage_stress(const typename DoFHandler<dim>::active_cell_iterator &cell,
                     const Point<dim> &position,
                     double phase,
                     const SymmetricTensor<2,dim> &strain_rate) const;

        /**
         * Evaluate the deviatoric endpoint stress (Pa) at a point in the
         * given cell using its phase and symmetric velocity gradient (1/s).
         * For a boundary-spanning trace this uses the local slip response
         * before projection onto the stress element for Stokes assembly.
         */
        SymmetricTensor<2,dim>
        endpoint_stress(const typename DoFHandler<dim>::active_cell_iterator &cell,
                        const Point<dim> &position,
                        double phase,
                        const SymmetricTensor<2,dim> &strain_rate) const;

        /**
         * Return the mature material's bulk Maxwell viscosity (Pa s) at the
         * given physical position. Requires a parsed prescribed-trace material.
         */
        virtual double bulk_viscosity(const Point<dim> &) const
        {
          require_accepted_trace();
          return viscosity;
        }

        void save(std::map<std::string,std::string> &status) const override;
        void load(const std::map<std::string,std::string> &status) override;

      protected:
        /** Which strip input convention a material registration supports. */
        enum class StripInputs
        {
          trace_only, //!< An extension of mature trace mechanics, including a spatial viscosity override.
          current,    //!< The midpoint solver uses the configured homogeneous strip Maxwell response.
          historical  //!< Same strip mechanics, with the original growing input's ignored Simple viscosity.
        };

        /**
         * Parse the selected phase and configure its mechanics. A derived material
         * that implements the strip contract calls this from its parameter reader
         * with the input convention it supports. The inherited parameter reader
         * treats an independently registered material as a mature trace extension.
         */
        void parse_fault_parameters(ParameterHandler &prm, StripInputs strip_inputs);

        /**
         * Return positive-in-compression normal stress (Pa) for friction.
         * The adiabatic pressure is evaluated at the physical foot on the
         * trace. Resolved traction uses the bulk pressure and the normal
         * component of deviatoric stress at the section quadrature point.
         * Requires a parsed prescribed-trace material.
         */
        double normal_compression(const Point<dim> &trace_position,
                                  double            pressure,
                                  double            normal_deviatoric_stress) const;

        /** Couples the local Maxwell response and the section balance to the Stokes equations. */
        std::unique_ptr<FaultStokesCoupling<dim>> coupling;

      private:
        friend class aspect::FaultStokesCoupling<dim>;

        /** Accepted native strip history and the pending endpoint. */
        std::unique_ptr<GrowingFault::StripMaterialHistory<dim>> strips;

        /** Configure the trace, its Maxwell response and RSF inputs after field selection. */
        void parse_trace_parameters(ParameterHandler &prm);

        void require_accepted_trace() const
        {
          AssertThrow(accepted, ExcMessage("This operation requires mature trace mechanics."));
        }

        using Stress = SymmetricTensor<2,dim>;

        /** Stress (Pa) due to the deviatoric strain rate over the current Maxwell interval. */
        Stress viscous_stress(const Stress     &strain_rate,
                              const Point<dim> &position) const;

        /** Mature midpoint coefficients for the local viscosity and this attempt's
         * mechanical interval. Initialization has a finite solve interval but
         * zero physical duration for transport and accepted history. */
        Rheology::MaxwellStageCoefficients maxwell_stage_coefficients(const Point<dim> &position) const;

        /**
         * On the first Stokes iterate of an interior-seed attempt, copy the
         * accepted trace, advect its vertices if requested, and normalize its
         * slip profile using the phase in the supplied fields.
         */
        void prepare_trial_section(const LinearAlgebra::BlockVector &fields);

        /** Collectively rebuild the derived normal integrals from the accepted trace and old FE phase. */
        void initialize_accepted_profile();

        /**
         * Rotate the parent stress (Pa) over the physical timestep (s) using
         * the spin of the accepted velocity gradient minus the slip gradient.
         * At initialization the physical timestep is zero.
         */
        Stress rotate_parent_stress(const Stress        &parent_stress,
                                    const Tensor<2,dim> &velocity_gradient,
                                    const Tensor<2,dim> &slip_gradient,
                                    double               physical_dt) const;

        /** Publish the converged rates (m/s) in material ID order and advance history by dt (s). */
        void accept_section_rates(const std::vector<double> &rates,
                                  double                     dt);

        /** Return the checkpoint key for the selected resistance law's label records. */
        std::string label_checkpoint_key() const;

        /** Encode prescribed (material ID, speed) pairs; an empty signature denotes all stations free. */
        std::string slip_speed_checkpoint_signature() const;

        /**
         * The phase profile borrows the trace on which it was normalized.
         * Moving the owning pointer publishes both together after acceptance.
         */
        struct Section
        {
          explicit Section(const int slip_sense) : profile(trace, slip_sense) {}

          MaterialFaultTrace<dim> trace;
          FaultPhaseProfile<dim> profile;
          std::vector<double> endpoint_memory; //!< Maxwell memory recovered at midpoint stations (Pa m).
        };

        /** Use the trial section when present, otherwise the accepted section. */
        Section &active_section()
        {
          return candidate ? *candidate : *accepted;
        }

        EquationOfState::LinearizedIncompressible<dim> eos;
        std::unique_ptr<Rheology::FaultResistance> friction;
        /** Persistent background shear traction (Pa) in material ID order. */
        std::vector<double> label_background_shear;
        std::vector<double> maxwell_memory;
        Transport::StressInflow stress_inflow() const;
        LinearAlgebra::BlockVector midpoint_phase_fields, endpoint_fields;
        LinearAlgebra::Vector advected_endpoint_phase;
        std::unique_ptr<Section> accepted, candidate;

        /** Both fixed and advected interior seeds use the projected Maxwell response. */
        bool interior_seed = false;
        bool advect_vertices = false;

        /** Maxwell integration interval (s), including the nonzero initialization interval at step zero. */
        double interval;
        double degradation_magnitude;
        /** Compositional indices for xx, yy and xy, in tensor component order. */
        std::array<unsigned int,3> stress_fields;
        unsigned int phase_field;

        /** Ordered input positions (m), before any fit or material motion, for checkpoint identity. */
        std::vector<Point<dim>> prescribed_vertices;
        /** Evaluate the kinematic rule on the reference vertices once, before any fit or solve. */
        std::vector<std::optional<double>> station_speed_targets;
        /** Initial material support radius (m). Zero denotes the full in-box normal. */
        double prescribed_half_width;
        bool fit_trace;
        bool trace_initialized = false;
        double conductivity;           // Thermal conductivity (W/(m K)).
        double viscosity;              // Bulk Maxwell viscosity (Pa s).
        double modulus;                // Elastic shear modulus (Pa).
        double background_shear;       // Uniform fallback for the vertex shear tractions (Pa).
        unsigned int normal_integral_subdivisions;
        double normal_filter_length = 0.;
        bool report_section_convergence = false;
        bool use_coupled_newton = false;
        bool record_section_tractions = false;
        bool complete_contacts = false;
        double background_compression; // Additional compression for resolved traction (Pa).
        Rheology::FrictionNormalStress normal_stress;
        /** Local friction pressure lookup for the current attempt, in Pa. */
        std::function<double(const Point<dim> &)> stage_pressure;
        double initial_interval;       // Maxwell interval for the initial Stokes solve (s).
        double minimum_speed;          // Lower bound for the positive section slip rate (m/s).
    };
  }
}
#endif
