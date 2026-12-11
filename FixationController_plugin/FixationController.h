#ifndef OPENSIM_FIXATION_CONTROLLER_H_
#define OPENSIM_FIXATION_CONTROLLER_H_

#include <OpenSim/Simulation/Control/Controller.h>
#include <OpenSim/Simulation/Model/Muscle.h>
#include <OpenSim/Common/ComponentOutput.h>
#include <SimTKcommon.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <deque>
#include <random>
#include <string>
#include <utility>
#include <vector>
#include "OculomotorBrainstemNuclei.h"
#include "osimFixationDLL.h"

namespace OpenSim {

class Coordinate;
class Body;

/**
 * Coordinate-Free Binocular Oculomotor, Visual-Transduction & Reflex Controller on SO(3) x SO(3).
 *
 * Implements primate binocular oculomotor neurophysiology strictly without coordinate-axis branches
 * (zero Euler/Cardan decomposition) and without reading simulator ground-truth kinematics inside
 * any neural estimation or control law:
 *   1. Physical Retinal Optical Projection & Motion Detection (S^2 foveal ray error + 2D angular
 *      retinal image slip + optional extended-scene horizon cue, gated by eyes_open, filtered by
 *      phototransduction lag tau_ret, and delayed across retino-pretectal/cortical latency tau_vis).
 *   2. Zero-Ground-Truth Eye-in-Orbit State Observer fusing Brainstem Corollary Discharge (NPH/INC
 *      efference copy + internal viscoelastic plant forward model) with Trigeminal V1 Extraocular
 *      Muscle (EOM) spindle Ia/II proprioception.
 *   3. Listing's Law + Binocular L2 Vergence Plane Tilt on SO(3) x SO(3) with non-commutative
 *      half-angle velocity kinematics.
 *   4. Five-Pathway Brainstem/Cerebellar Velocity & Burst-Tonic Generator:
 *        - 3-neuron Angular VOR (aVOR, ~7 ms delay + EOM activation lead + PVP active-gaze gating),
 *        - Otolith/Observer Translational VOR (tVOR, ~12 ms delay + orbital lever-arm velocity +
 *          online scalar inverse-depth belief 1/D_hat),
 *        - Cervico-Ocular Reflex (COR, ~15 ms delay from decoded neck spindle velocity),
 *        - Floccular/MSTd Internal-Feedback Smooth Pursuit & Optokinetic Reflex (SP/OKR),
 *        - Superior Colliculus -> PPRF/riMLF Local-Feedback Saccadic Burst (Bahill main sequence)
 *          + Supraoculomotor Area (SOA) Hering Conjugate-Disconjugate Binocular Vergence.
 *   5. Online Scalar Inverse Fixation-Depth Estimator mu_D = 1/D_hat fusing binocular vergence
 *      triangulation, context prior, and otolith-optic-flow motion parallax cross-calibration.
 *   6. Leaky Brainstem Neural Integrator (NPH/INC) + Robinson Pulse-Slide-Step Covariant Plant
 *      Inverse + QP-Free Continuous Sherrington Reciprocal Extraocular Motor Pool Allocator
 *      (Oculomotor Nuclei III, IV, VI) with two-stage EOM fusimotor drive.
 */
class OSIMFIXATION_API FixationController : public Controller {
    OpenSim_DECLARE_CONCRETE_OBJECT(FixationController, Controller);

public:
    // --- 1. World-Space Visual Target, Scene Motion & Eyes-Open Gating ---
    OpenSim_DECLARE_PROPERTY(target_location, SimTK::Vec3,
        "3D fixation target coordinates [m] in Ground/World frame (default: (2.0, 1.55, 0.0))");
    OpenSim_DECLARE_PROPERTY(target_velocity_world, SimTK::Vec3,
        "3D fixation target linear velocity [m/s] in Ground/World frame for smooth pursuit (default: (0,0,0))");
    OpenSim_DECLARE_PROPERTY(target_is_head_relative_offset, bool,
        "If true, target_location is interpreted as a world-aligned offset from initial cyclopean eye station at t=0 (default: true)");
    OpenSim_DECLARE_PROPERTY(eyes_open, bool,
        "Master visual transduction gate: true=Eyes Open (EO), false=Eyes Closed / Darkness (EC) (default: true)");
    OpenSim_DECLARE_PROPERTY(enable_visual_horizon, bool,
        "Enable peripheral/full-field visual horizon orientation cue in addition to point foveation (default: true)");
    OpenSim_DECLARE_PROPERTY(visual_scene_omega_world, SimTK::Vec3,
        "Virtual surround rotational velocity [rad/s] in Ground frame for moving-room conflict protocols (default: (0,0,0))");
    OpenSim_DECLARE_PROPERTY(visual_scene_vel_world, SimTK::Vec3,
        "Virtual surround linear velocity [m/s] in Ground frame for optic-flow conflict protocols (default: (0,0,0))");

    // --- 2. Brainstem Reflex & Pursuit/Saccade/Vergence Gains (Coordinate-Free Scalars) ---
    OpenSim_DECLARE_PROPERTY(K_avor, double,
        "3-neuron Angular Vestibulo-Ocular Reflex (aVOR) dimensionless gain (default: 0.98)");
    OpenSim_DECLARE_PROPERTY(avor_torsion_gain, double,
        "Torsional ocular counter-rotation fraction along line of sight in [0, 1] (human ~0.60; default: 0.65)");
    OpenSim_DECLARE_PROPERTY(K_tvor, double,
        "Otolith/observer Translational VOR (tVOR) dimensionless gain scaled by 1/D_hat (default: 0.95)");
    OpenSim_DECLARE_PROPERTY(K_cor, double,
        "Cervico-Ocular Reflex (COR) dimensionless gain from decoded cervical spindle velocity (default: 0.08)");
    OpenSim_DECLARE_PROPERTY(K_pursuit, double,
        "Floccular/MSTd smooth pursuit & optokinetic retinal-slip velocity gain (default: 0.92)");
    OpenSim_DECLARE_PROPERTY(K_foveal_pos, double,
        "Continuous foveal fixation vernier drift-correction gain [1/s] (default: 8.5)");
    OpenSim_DECLARE_PROPERTY(saccade_vmax, double,
        "PPRF/riMLF burst-neuron asymptotic peak angular speed [rad/s] (~550 deg/s = 9.6 rad/s; default: 9.6)");
    OpenSim_DECLARE_PROPERTY(saccade_theta0, double,
        "Bahill main-sequence burst saturation scale [rad] (~8 deg = 0.14 rad; default: 0.14)");
    OpenSim_DECLARE_PROPERTY(saccade_deadzone_rad, double,
        "Foveal deadzone radius [rad] below which omnipause neurons suppress saccadic bursts (~0.6 deg; default: 0.010)");
    OpenSim_DECLARE_PROPERTY(K_vergence, double,
        "Supraoculomotor Area (SOA) binocular disparity vergence velocity gain [1/s] (default: 6.5)");
    OpenSim_DECLARE_PROPERTY(listing_L2_vergence_tilt, double,
        "Binocular L2 extension coefficient tilting Listing's plane temporally with vergence (default: 0.25)");
    OpenSim_DECLARE_PROPERTY(K_listing_plane, double,
        "Donders/Listing plane torsional restoring rate [1/s] orthogonal to S^2 sightline (default: 14.0)");

    // --- 3. Axonal Latencies, Neural Integrator & Depth Estimation Time Constants ---
    OpenSim_DECLARE_PROPERTY(tau_retinal_filter, double,
        "Retinal photoreceptor/ganglion transduction low-pass time constant [s] (default: 0.010)");
    OpenSim_DECLARE_PROPERTY(tau_visual_delay, double,
        "Retino-pretectal/cortical visual processing delay for pursuit, OFR & vergence [s] (default: 0.060)");
    OpenSim_DECLARE_PROPERTY(tau_saccade_extra_delay, double,
        "Additional collicular/frontal decision & OPN gating delay for visually-guided saccades [s] (default: 0.055)");
    OpenSim_DECLARE_PROPERTY(tau_avor_delay, double,
        "Central 3-neuron vestibulo-ocular arc (CN VIII + MVN/SVN + MLF) axonal/synaptic delay [s] (default: 0.0035)");
    OpenSim_DECLARE_PROPERTY(tau_tvor_delay, double,
        "Central otolith-ocular translational reflex relay delay [s] (default: 0.0065)");
    OpenSim_DECLARE_PROPERTY(tau_cor_delay, double,
        "Propriospinal cervico-ocular reflex ascending delay [s] (default: 0.011)");
    OpenSim_DECLARE_PROPERTY(tau_eom_prop_delay, double,
        "Trigeminal V1 extraocular spindle afferent delay [s] (default: 0.004)");
    OpenSim_DECLARE_PROPERTY(tau_eom_motor_delay, double,
        "Oculomotor/trochlear/abducens (CN III/IV/VI) efferent axonal conduction delay to EOM NMJ [s] (default: 0.0020)");
    OpenSim_DECLARE_PROPERTY(tau_eom_emd, double,
        "Extraocular muscle neuromuscular transmission & fast excitation-contraction electromechanical delay [s] (default: 0.0025)");
    OpenSim_DECLARE_PROPERTY(tau_eom_gamma_delay, double,
        "Extraocular fusimotor gamma-efferent axonal conduction delay to EOM spindles [s] (default: 0.0035)");
    OpenSim_DECLARE_PROPERTY(tau_ocular_lead_pole, double,
        "Shared causal fractional lead filter high-frequency pole tau_p [s] across ocular tracts (default: 0.010)");
    OpenSim_DECLARE_PROPERTY(alpha_lead_avor, double,
        "Fractional cerebellar floccular/MVP predictive lead strength on aVOR in [0, 0.45] (default: 0.14)");
    OpenSim_DECLARE_PROPERTY(alpha_lead_tvor, double,
        "Fractional predictive lead strength on tVOR linear velocity in [0, 0.40] (default: 0.12)");
    OpenSim_DECLARE_PROPERTY(alpha_lead_eom_motor, double,
        "Fractional burst-tonic motoneuron predictive lead strength over efferent+EMD+activation lag in [0, 0.35] (default: 0.12)");
    OpenSim_DECLARE_PROPERTY(tau_neural_integrator, double,
        "Brainstem NPH/INC oculomotor neural integrator dark-drift leak time constant [s] (default: 22.0)");
    OpenSim_DECLARE_PROPERTY(tau_slide, double,
        "Robinson post-saccadic glissade/slide viscoelastic relaxation time constant [s] (default: 0.045)");
    OpenSim_DECLARE_PROPERTY(K_ocular_pulse, double,
        "Robinson brainstem saccadic/VOR viscous pulse feedforward gain (default: 0.80)");
    OpenSim_DECLARE_PROPERTY(K_ocular_slide, double,
        "Robinson antagonist-braking viscoelastic slide feedforward gain (default: 0.40)");
    OpenSim_DECLARE_PROPERTY(prior_fixation_distance, double,
        "Context/prior viewing distance D_prior [m] used as weak tether in darkness (default: 1.5)");
    OpenSim_DECLARE_PROPERTY(tau_depth_est, double,
        "Binocular vergence + motion-parallax inverse-depth estimator time constant [s] (default: 0.080)");
    OpenSim_DECLARE_PROPERTY(w_parallax_depth, double,
        "Online otolith-retinal-slip motion parallax cross-calibration gain for 1/D_hat (default: 1.5)");

    // --- 4. QP-Free Motoneuron Pool, EOM Proprioception & Noise Properties ---
    OpenSim_DECLARE_PROPERTY(eom_tonus_excitation, double,
        "Primary-position resting tonic excitation target for extraocular muscles in [0.02, 0.20] (default: 0.06)");
    OpenSim_DECLARE_PROPERTY(tau_motoneuron_ode, double,
        "Oculomotor nuclei (III, IV, VI) motoneuron synaptic time constant [s] (default: 0.002)");
    OpenSim_DECLARE_PROPERTY(k_eom_act_lead, double,
        "Legacy motoneuron pulse-lead scale [s]; preserved for XML compatibility alongside alpha_lead_avor/eom_motor (default: 0.010)");
    OpenSim_DECLARE_PROPERTY(K_eom_gamma, double,
        "Extraocular fusimotor coactivation gain in [0, 1] scaling [0, 100] imp/s EOM spindle gamma drive (default: 0.45)");
    OpenSim_DECLARE_PROPERTY(w_eom_spindle_obs, double,
        "Trigeminal EOM spindle proprioceptive calibration rate [1/s] into corollary-discharge eye observer (default: 1.5)");
    OpenSim_DECLARE_PROPERTY(enable_eom_fusimotor, bool,
        "Enable alpha-gamma coactivation of extraocular muscle spindles (default: true)");
    OpenSim_DECLARE_PROPERTY(enable_saccades, bool,
        "Enable PPRF/riMLF fast saccadic burst pathway (default: true)");
    OpenSim_DECLARE_PROPERTY(enable_avor_pvp_gating, bool,
        "Enable Roy & Cullen PVP vestibular suppression during active gaze shifts (default: true)");
    OpenSim_DECLARE_PROPERTY(enable_sensor_noise, bool,
        "Enable retinal & extraocular sensory/motor noise (default: false)");
    OpenSim_DECLARE_PROPERTY(noise_seed, int,
        "Deterministic PRNG seed for ocular noise bank (default: 108)");
    OpenSim_DECLARE_PROPERTY(noise_scale, double,
        "Global amplitude scale for ocular sensory/motor noise (default: 1.0)");

    // --- 5. Unified Lesionable Cerebellar-Brainstem (Flocculus <-> MVN/SVN) Adaptation ---
    OpenSim_DECLARE_PROPERTY(enable_cerebellar_adaptation, bool,
        "Master structural gate enabling Flocculus-MVN 4-timescale cerebellar adaptation (default: false; 0 extra states when false)");
    OpenSim_DECLARE_PROPERTY(enable_cerebellar_plasticity, bool,
        "PF->PC LTD/LTP plasticity switch (false freezes cortical learning while preserving learned readout; default: true)");
    OpenSim_DECLARE_PROPERTY(enable_cerebellar_output, bool,
        "Acute floccular Purkinje output gate (false models flocculectomy while preserving consolidated MVN weights; default: true)");
    OpenSim_DECLARE_PROPERTY(enable_brainstem_consolidation, bool,
        "Enable slow systems consolidation transferring persistent floccular weights into MVN/SVN (default: true)");
    OpenSim_DECLARE_PROPERTY(tau_adapt_eligibility, double,
        "Suvrathan PF->PC 2-stage alpha eligibility peak time [s] matching delayed climbing-fiber slip (default: 0.105)");
    OpenSim_DECLARE_PROPERTY(tau_adapt_cortex, double,
        "Fast floccular Purkinje acquisition time constant [s] (default: 20.0)");
    OpenSim_DECLARE_PROPERTY(tau_adapt_consolidation, double,
        "Slow flocculus-to-MVN brainstem consolidation time constant [s] (default: 120.0)");
    OpenSim_DECLARE_PROPERTY(adapt_weight_limit, double,
        "Symmetric per-synapse weight box saturation [-L, +L] (default: 1.5)");
    OpenSim_DECLARE_PROPERTY(adapt_teaching_gain, double,
        "Climbing-fiber retinal-slip teaching gain multiplier (default: 1.0)");

    FixationController();

    // --- Stage::Velocity Inter-Controller & Diagnostic Outputs (Zero Algebraic Loops) ---
    OpenSim_DECLARE_OUTPUT(right_eye_rotvec_head, SimTK::Vec3, getRightEyeRotvecHead, SimTK::Stage::Velocity);
    OpenSim_DECLARE_OUTPUT(left_eye_rotvec_head, SimTK::Vec3, getLeftEyeRotvecHead, SimTK::Stage::Velocity);
    OpenSim_DECLARE_OUTPUT(conjugate_gaze_rotvec_head, SimTK::Vec3, getConjugateGazeRotvecHead, SimTK::Stage::Velocity);
    OpenSim_DECLARE_OUTPUT(conjugate_eye_omega_head, SimTK::Vec3, getConjugateEyeOmegaHead, SimTK::Stage::Velocity);
    OpenSim_DECLARE_OUTPUT(delayed_eye_omega_head, SimTK::Vec3, getDelayedEyeOmegaHead, SimTK::Stage::Velocity);
    OpenSim_DECLARE_OUTPUT(delayed_retinal_slip_head, SimTK::Vec3, getDelayedRetinalSlipHead, SimTK::Stage::Velocity);
    OpenSim_DECLARE_OUTPUT(delayed_foveal_error_head, SimTK::Vec3, getDelayedFovealErrorHead, SimTK::Stage::Velocity);
    OpenSim_DECLARE_OUTPUT(visual_up_head, SimTK::Vec3, getVisualUpHead, SimTK::Stage::Velocity);
    OpenSim_DECLARE_OUTPUT(estimated_inv_depth, double, getEstimatedInvDepth, SimTK::Stage::Velocity);
    OpenSim_DECLARE_OUTPUT(vergence_angle_rad, double, getVergenceAngleRad, SimTK::Stage::Velocity);
    OpenSim_DECLARE_OUTPUT(saccade_burst_gate, double, getSaccadeBurstGate, SimTK::Stage::Velocity);
    OpenSim_DECLARE_OUTPUT(eyes_open_gate, double, getEyesOpenGate, SimTK::Stage::Velocity);

    OpenSim_DECLARE_OUTPUT(dbg_right_gaze_err_deg, double, getDbgRightGazeErrDeg, SimTK::Stage::Velocity);
    OpenSim_DECLARE_OUTPUT(dbg_left_gaze_err_deg, double, getDbgLeftGazeErrDeg, SimTK::Stage::Velocity);
    OpenSim_DECLARE_OUTPUT(dbg_listing_torsion_deg, double, getDbgListingTorsionDeg, SimTK::Stage::Velocity);
    OpenSim_DECLARE_OUTPUT(dbg_avor_omega_head, SimTK::Vec3, getDbgAvorOmegaHead, SimTK::Stage::Velocity);
    OpenSim_DECLARE_OUTPUT(dbg_tvor_omega_head, SimTK::Vec3, getDbgTvorOmegaHead, SimTK::Stage::Velocity);
    OpenSim_DECLARE_OUTPUT(dbg_cor_omega_head, SimTK::Vec3, getDbgCorOmegaHead, SimTK::Stage::Velocity);

    // --- 9-Compartment Neuroanatomical Nucleus Telemetry Ports (Mirrors HeadNeckNeuralController) ---
    OpenSim_DECLARE_OUTPUT(port_cn2_foveal_err_eye, SimTK::Vec3, getPortCn2FovealErrEye, SimTK::Stage::Velocity);
    OpenSim_DECLARE_OUTPUT(port_cnv1_spindle_xi_head, SimTK::Vec3, getPortCnV1SpindleXiHead, SimTK::Stage::Velocity);
    OpenSim_DECLARE_OUTPUT(port_flocculus_pursuit_head, SimTK::Vec3, getPortFlocculusPursuitHead, SimTK::Stage::Velocity);
    OpenSim_DECLARE_OUTPUT(port_soa_vergence_head, SimTK::Vec3, getPortSoaVergenceHead, SimTK::Stage::Velocity);
    OpenSim_DECLARE_OUTPUT(port_sc_saccade_err_head, SimTK::Vec3, getPortScSaccadeErrHead, SimTK::Stage::Velocity);
    OpenSim_DECLARE_OUTPUT(port_pprf_rimlf_burst_head, SimTK::Vec3, getPortPprfRimlfBurstHead, SimTK::Stage::Velocity);
    OpenSim_DECLARE_OUTPUT(port_mvn_svn_vor_head, SimTK::Vec3, getPortMvnSvnVorHead, SimTK::Stage::Velocity);
    OpenSim_DECLARE_OUTPUT(port_nph_inc_xi_head, SimTK::Vec3, getPortNphIncXiHead, SimTK::Stage::Velocity);
    OpenSim_DECLARE_OUTPUT(port_cn346_torque_head, SimTK::Vec3, getPortCn346TorqueHead, SimTK::Stage::Velocity);

    // --- Unified Cerebellar-Brainstem Adaptive Telemetry Outputs ---
    OpenSim_DECLARE_OUTPUT(cb_adapt_w_pc_norm, double, getCbAdaptWPcNorm, SimTK::Stage::Velocity);
    OpenSim_DECLARE_OUTPUT(cb_adapt_w_bs_norm, double, getCbAdaptWBsNorm, SimTK::Stage::Velocity);
    OpenSim_DECLARE_OUTPUT(cb_adapt_pc_out, SimTK::Vec3, getCbAdaptPcOut, SimTK::Stage::Velocity);
    OpenSim_DECLARE_OUTPUT(cb_adapt_bs_out, SimTK::Vec3, getCbAdaptBsOut, SimTK::Stage::Velocity);
    OpenSim_DECLARE_OUTPUT(cb_adapt_total_out, SimTK::Vec3, getCbAdaptTotalOut, SimTK::Stage::Velocity);
    OpenSim_DECLARE_OUTPUT(cb_adapt_cf_err, SimTK::Vec3, getCbAdaptCfErr, SimTK::Stage::Velocity);

    SimTK::Vec3 getRightEyeRotvecHead(const SimTK::State& state) const;
    SimTK::Vec3 getLeftEyeRotvecHead(const SimTK::State& state) const;
    SimTK::Vec3 getConjugateGazeRotvecHead(const SimTK::State& state) const;
    SimTK::Vec3 getConjugateEyeOmegaHead(const SimTK::State& state) const;
    SimTK::Vec3 getDelayedEyeOmegaHead(const SimTK::State& state) const;
    SimTK::Vec3 getDelayedRetinalSlipHead(const SimTK::State& state) const;
    SimTK::Vec3 getDelayedFovealErrorHead(const SimTK::State& state) const;
    SimTK::Vec3 getVisualUpHead(const SimTK::State& state) const;
    double getEstimatedInvDepth(const SimTK::State& state) const;
    double getVergenceAngleRad(const SimTK::State& state) const;
    double getSaccadeBurstGate(const SimTK::State& state) const;
    double getEyesOpenGate(const SimTK::State& state) const;

    double getDbgRightGazeErrDeg(const SimTK::State& state) const;
    double getDbgLeftGazeErrDeg(const SimTK::State& state) const;
    double getDbgListingTorsionDeg(const SimTK::State& state) const;
    SimTK::Vec3 getDbgAvorOmegaHead(const SimTK::State&) const { return dbg_last_avor_omega_H; }
    SimTK::Vec3 getDbgTvorOmegaHead(const SimTK::State&) const { return dbg_last_tvor_omega_H; }
    SimTK::Vec3 getDbgCorOmegaHead(const SimTK::State&) const { return dbg_last_cor_omega_H; }

    SimTK::Vec3 getPortCn2FovealErrEye(const SimTK::State&) const {
        return 0.5 * (port_cn2_retina_state.filt_foveal_err_E[0] + port_cn2_retina_state.filt_foveal_err_E[1]);
    }
    SimTK::Vec3 getPortCnV1SpindleXiHead(const SimTK::State&) const {
        return 0.5 * (port_cnv1_trigeminal_state.decoded_xi_H[0] + port_cnv1_trigeminal_state.decoded_xi_H[1]);
    }
    SimTK::Vec3 getPortFlocculusPursuitHead(const SimTK::State&) const {
        return 0.5 * (port_cb_flocculus_state.pursuit_vel_H[0] + port_cb_flocculus_state.pursuit_vel_H[1]);
    }
    SimTK::Vec3 getPortSoaVergenceHead(const SimTK::State&) const {
        return port_soa_vergence_state.omega_verg_half_H;
    }
    SimTK::Vec3 getPortScSaccadeErrHead(const SimTK::State&) const {
        return port_sc_opn_state.e_sacc_conj_H;
    }
    SimTK::Vec3 getPortPprfRimlfBurstHead(const SimTK::State&) const {
        return port_pprf_rimlf_state.omega_burst_conj_H;
    }
    SimTK::Vec3 getPortMvnSvnVorHead(const SimTK::State&) const {
        return port_mvn_svn_state.avor_conj_H + port_mvn_svn_state.tvor_conj_H + port_mvn_svn_state.om_cor_H;
    }
    SimTK::Vec3 getPortNphIncXiHead(const SimTK::State&) const {
        return 0.5 * (port_nph_inc_state.ni_xi_H[0] + port_nph_inc_state.ni_xi_H[1]);
    }
    SimTK::Vec3 getPortCn346TorqueHead(const SimTK::State&) const {
        return 0.5 * (port_nph_inc_state.tau_des_H[0] + port_nph_inc_state.tau_des_H[1]);
    }
    double getCbAdaptWPcNorm(const SimTK::State& state) const;
    double getCbAdaptWBsNorm(const SimTK::State& state) const;
    SimTK::Vec3 getCbAdaptPcOut(const SimTK::State& state) const;
    SimTK::Vec3 getCbAdaptBsOut(const SimTK::State& state) const;
    SimTK::Vec3 getCbAdaptTotalOut(const SimTK::State& state) const;
    SimTK::Vec3 getCbAdaptCfErr(const SimTK::State& state) const;

    void computeControls(const SimTK::State& state, SimTK::Vector& controls) const override;
    void computeStateVariableDerivatives(const SimTK::State& state) const override;

protected:
    void extendAddToSystem(SimTK::MultibodySystem& system) const override;
    void extendConnectToModel(Model& model) override;
    void extendInitStateFromProperties(SimTK::State& state) const override;

private:
    void constructProperties();
    void initializeEyeGeometry(const SimTK::State& state) const;

    struct EyePlantCache {
        const Body* body = nullptr;
        std::vector<const Coordinate*> coords;            // 3 discovered intrinsic ocular coordinates
        SimTK::Vec3 orbit_pos_H{0.0};                     // Orbit center station in skull frame H [m]
        SimTK::Mat33 R_E0_H{1.0};                         // Resting eye-to-skull rotation matrix
        SimTK::Vec3 fovea_dir_E{1.0, 0.0, 0.0};           // Anatomical optical axis in local eye frame E
        SimTK::Mat33 J_omega_0{1.0};                      // 3x3 angular Jacobian qdot -> omega_{E/H}^H at q=0
        SimTK::Mat33 J_omega_inv_0{1.0};                  // 3x3 inverse of J_omega_0
        SimTK::Mat33 inertia_H{4.32e-7};                  // 3x3 globe rotational inertia in skull frame [kg*m^2]
        SimTK::Mat33 K_plant_H{0.005};                    // 3x3 total passive+tonic orbital stiffness [N*m/rad]
        SimTK::Mat33 K_cubic_H{0.0};                      // 3x3 nonlinear radial stiffening tensor [N*m/rad^3]
        SimTK::Mat33 B_plant_H{3.5e-4};                   // 3x3 passive+tonic orbital viscosity [N*m*s/rad]
        SimTK::Vec3 tau_bias_H{0.0};                      // Residual active+passive torque bias at q=0 in skull frame H
        SimTK::Vec3 tau_quad_q_cols[3] = {SimTK::Vec3(0.0), SimTK::Vec3(0.0), SimTK::Vec3(0.0)}; // Asymmetric quadratic orbital stiffness columns

        int num_muscles = 0;
        std::vector<int> actuator_slot;                   // Index in FixationController's actuator socket
        std::vector<const Muscle*> muscles;
        std::vector<double> f_max;                        // Active isometric force at rest [N]
        std::vector<double> fl_slope;                     // Resting d(log f_L)/d(l_norm) for internal length-tension scaling
        std::vector<double> f_pass_0;                     // Passive fiber force at q=0 [N]
        std::vector<double> u_min;                        // Muscle minimum activation
        std::vector<double> u0_tonus;                     // Balanced tonic resting excitation in [u_min, 0.25]
        std::vector<double> l_opt;
        std::vector<double> base_ia_rate;
        std::vector<double> base_ii_rate;
        std::vector<bool> spindle_active;
        std::vector<double> base_fs;
        std::vector<double> base_fc;
        std::vector<const OpenSim::Output<double>*> ia_outputs;
        std::vector<const OpenSim::Output<double>*> ii_outputs;
        std::vector<const StateVariable*> sv_gamma_dyn;
        std::vector<const StateVariable*> sv_gamma_stat;

        double ma_0[3][6] = {{0.0}};                      // Generalized moment arms d x 6 at q=0 [m]
        double ma_d1[3][6][3] = {{{0.0}}};                // 1st-order pulley/moment-arm slopes d(ma)/dq_k
        double decoder_prop[3][6] = {{0.0}};              // 3x6 spindle-to-q_eye kinematic pseudoinverse
    };

    struct OcularHistoryRecord {
        bool valid = false;
        SimTK::Vec3 ret_err_E[2] = {SimTK::Vec3(0.0), SimTK::Vec3(0.0)};
        SimTK::Vec3 ret_slip_E[2] = {SimTK::Vec3(0.0), SimTK::Vec3(0.0)};
        SimTK::Vec3 vis_up_E[2] = {SimTK::Vec3(0.0, 1.0, 0.0), SimTK::Vec3(0.0, 1.0, 0.0)};
        SimTK::Mat33 est_R_EH[2] = {SimTK::Mat33(1.0), SimTK::Mat33(1.0)};
        SimTK::Vec3 est_omega_EH_H[2] = {SimTK::Vec3(0.0), SimTK::Vec3(0.0)};
        SimTK::Mat33 est_R_HW{1.0};
        SimTK::Mat33 est_R_HW_ret{1.0};
        SimTK::Vec3 est_pos_W{0.0};
        SimTK::Vec3 vest_omega_H{0.0};
        SimTK::Vec3 vest_omega_ret_H{0.0};
        SimTK::Vec3 neck_omega_H{0.0};
        SimTK::Vec3 head_vel_H{0.0};
        SimTK::Vec3 head_vel_ret_H{0.0};
        SimTK::Vec3 eom_prop_xi_H[2] = {SimTK::Vec3(0.0), SimTK::Vec3(0.0)};
        SimTK::Vec3 eom_prop_om_H[2] = {SimTK::Vec3(0.0), SimTK::Vec3(0.0)};
        bool eom_prop_valid[2] = {false, false};
        double eom_motor_comp[2][6] = {{0.0}};
        double eom_gdyn_pps[2][6] = {{0.0}};
        double eom_gstat_pps[2][6] = {{0.0}};
        double eyes_open_env = 1.0;
        double sacc_blank = 0.0;
    };

    OcularHistoryRecord sampleHistory(double t_now, double delay_s) const;

    // --- 9 Neuroanatomical Compartment Evaluators (Central Compartments 3-9 Receive Zero SimTK::State!) ---
    void transduceRetinaCnIiOrgan(
        const SimTK::State& state,
        double t_now,
        bool use_noise,
        double n_scale,
        OculomotorNuclei::RetinaOpticNerveCnIiPort& out_cn2) const;

    void transduceTrigeminalV1SpindleOrgan(
        const SimTK::State& state,
        double k_fusi,
        const double gstat_sv[2][6],
        const SimTK::Vec3 fallback_xi_H[2],
        const SimTK::Vec3 fallback_om_H[2],
        OculomotorNuclei::TrigeminalV1EomProprioceptionPort& out_cnv1) const;

    void evaluateSoaDepthAndVergenceCompartment(
        double eyes_gate,
        double burst_env,
        const SimTK::Vec3 est_gaze_H[2],
        const OcularHistoryRecord& del_vis,
        OculomotorNuclei::SupraoculomotorVergenceDepthPort& io_soa) const;

    void evaluateSuperiorColliculusOpnCompartment(
        double tau_vis_s,
        double tau_sacc_s,
        double verg_angle_now,
        const SimTK::Mat33& est_R_HW,
        const SimTK::Vec3& est_pos_W,
        double inv_depth_hat,
        const SimTK::Vec3 ni_xi_H[2],
        const SimTK::Vec3 pursuit_vel_H[2],
        const OcularHistoryRecord& del_vis,
        const OcularHistoryRecord& del_sacc,
        OculomotorNuclei::SuperiorColliculusOpnPort& io_sc) const;

    void evaluateFlocculusPursuitAndObserverCompartment(
        double burst_env,
        double inv_depth_hat,
        double tau_eff_tot,
        double alpha_mot,
        double tau_ret,
        const SimTK::Vec3 ni_xi_H[2],
        const OcularHistoryRecord& del_vis,
        const OcularHistoryRecord& del_prop,
        OculomotorNuclei::CerebellarFlocculusObserverPort& io_floc,
        OculomotorNuclei::SupraoculomotorVergenceDepthPort& io_soa,
        const OculomotorNuclei::SuperiorColliculusOpnPort& sc_port) const;

    void evaluatePprfRimlfBurstCompartment(
        const OculomotorNuclei::SuperiorColliculusOpnPort& sc_port,
        OculomotorNuclei::PprfRimlfBurstGeneratorPort& out_burst) const;

    void evaluateVestibularNucleiVorCorCompartment(
        double tau_eff_tot,
        double tau_pole_base,
        double inv_depth_hat,
        const SimTK::Vec3& vest_avor_H,
        const SimTK::Vec3& vest_tvor_H,
        const SimTK::Vec3& hvel_tvor_H,
        const SimTK::Vec3& neck_cor_H,
        const SimTK::Vec3& vest_cor_H,
        const double avor_lead_sv[3],
        const double tvor_lead_sv[3],
        const SimTK::Vec3 est_gaze_H[2],
        const OculomotorNuclei::PprfRimlfBurstGeneratorPort& burst_port,
        const OculomotorNuclei::FloccularAdaptiveCircuitPort& cb_adapt,
        OculomotorNuclei::VestibularNucleiVorCorPort& out_vn) const;

    void evaluateFloccularAdaptiveCircuit(
        double burst_env,
        double inv_depth_hat,
        const SimTK::Vec3& vest_avor_H,
        const SimTK::Vec3& hvel_tvor_H,
        const SimTK::Vec3 est_gaze_H[2],
        const OcularHistoryRecord& del_vis,
        const double grc_sv[2][3][3],
        const double el1_sv[2][3][3],
        const double el2_sv[2][3][3],
        const double w_pc_sv[2][3][3][3],
        const double w_bs_sv[2][3][3][3],
        OculomotorNuclei::FloccularAdaptiveCircuitPort& out_cb) const;

    void evaluateNphIncIntegratorCompartment(
        double eyes_gate,
        double verg_angle_now,
        const OculomotorNuclei::CerebellarFlocculusObserverPort& floc_port,
        const OculomotorNuclei::SupraoculomotorVergenceDepthPort& soa_port,
        const OculomotorNuclei::PprfRimlfBurstGeneratorPort& burst_port,
        const OculomotorNuclei::VestibularNucleiVorCorPort& vn_port,
        OculomotorNuclei::NphIncNeuralIntegratorPort& io_ni) const;

    void evaluateOculomotorNuclei346PoolCompartment(
        double opn_release,
        double tau_eff_tot,
        double tau_pole_base,
        double alpha_mot,
        double k_fusi,
        const double mn_u_sv[2][6],
        const double eom_lead_sv[2][6],
        const double gdyn_sv[2][6],
        const double gstat_sv[2][6],
        const OculomotorNuclei::CerebellarFlocculusObserverPort& floc_port,
        const OculomotorNuclei::NphIncNeuralIntegratorPort& ni_port,
        OculomotorNuclei::OculomotorNuclei346PoolPort& out_pool) const;

    void evaluateOcularCore(
        const SimTK::State& state,
        SimTK::Vec3 out_tau_des_H[2],
        SimTK::Vec3 out_ni_dot_H[2],
        SimTK::Vec3 out_slide_dot_H[2],
        SimTK::Vec3 out_obs_xi_dot_H[2],
        SimTK::Vec3 out_obs_om_dot_H[2],
        SimTK::Vec3 out_ret_err_filt_dot_E[2],
        SimTK::Vec3 out_ret_slip_filt_dot_E[2],
        SimTK::Vec3 out_pursuit_vel_dot_H[2],
        double& out_inv_depth_dot,
        double& out_eyes_gate_dot,
        double& out_burst_gate_dot,
        double out_u_target[2][6]) const;

    void allocateEyeMuscles(
        int eye_idx,
        const SimTK::Vec3& est_xi_H,
        const SimTK::Vec3& est_om_H,
        const SimTK::Vec3& tau_des_H,
        double burst_gate,
        double out_u[6]) const;

    mutable bool is_initialized = false;
    mutable const Body* cached_skull = nullptr;
    mutable SimTK::Vec3 baseline_cyclopean_world{0.0};
    mutable SimTK::Mat33 baseline_R_HW{1.0};
    mutable SimTK::Mat33 baseline_R_TH{1.0};
    mutable SimTK::Vec3 primary_gaze_H{1.0, 0.0, 0.0};
    mutable SimTK::Vec3 interocular_axis_H{0.0, 0.0, 1.0};
    mutable double interpupillary_distance_m = 0.068;
    mutable double cached_eom_tau_act = 0.006;
    mutable EyePlantCache eye_cache[2];                   // 0 = Right Eye, 1 = Left Eye

    // Inter-controller sensory outputs from HeadNeckNeuralController (discovered dynamically, zero link dependency)
    mutable const OpenSim::Output<SimTK::Vec3>* hn_vest_omega_out = nullptr;
    mutable const OpenSim::Output<SimTK::Vec3>* hn_mahony_rot_out = nullptr;
    mutable const OpenSim::Output<SimTK::Vec3>* hn_obs_pos_out = nullptr;
    mutable const OpenSim::Output<SimTK::Vec3>* hn_obs_vel_out = nullptr;
    mutable const OpenSim::Output<SimTK::Vec3>* hn_neck_omega_out = nullptr;

    // Cached state variable pointers for O(1) runtime access
    mutable const StateVariable* sv_ni_xi[2][3] = {{nullptr}};
    mutable const StateVariable* sv_slide[2][3] = {{nullptr}};
    mutable const StateVariable* sv_obs_xi[2][3] = {{nullptr}};
    mutable const StateVariable* sv_obs_xi_ret[2][3] = {{nullptr}};
    mutable const StateVariable* sv_obs_om[2][3] = {{nullptr}};
    mutable const StateVariable* sv_ret_err_E[2][3] = {{nullptr}};
    mutable const StateVariable* sv_ret_slip_E[2][3] = {{nullptr}};
    mutable const StateVariable* sv_pursuit_vel_H[2][3] = {{nullptr}};
    mutable const StateVariable* sv_mn_u[2][6] = {{nullptr}};
    mutable const StateVariable* sv_eom_lead[2][6] = {{nullptr}};
    mutable const StateVariable* sv_inv_depth = nullptr;
    mutable const StateVariable* sv_eyes_gate = nullptr;
    mutable const StateVariable* sv_burst_gate = nullptr;
    mutable const StateVariable* sv_avor_lead[3] = {nullptr};
    mutable const StateVariable* sv_tvor_lead[3] = {nullptr};
    mutable const StateVariable* sv_vest_ret[3] = {nullptr};
    mutable const StateVariable* sv_hvel_ret[3] = {nullptr};
    mutable const StateVariable* sv_head_rot_ret[3] = {nullptr};
    mutable const StateVariable* sv_par_slip[3] = {nullptr};
    mutable const StateVariable* sv_par_basis[3] = {nullptr};
    mutable bool cb_adapt_states_allocated = false;
    mutable const StateVariable* sv_cb_grc[2][3][3]  = {{{nullptr}}};
    mutable const StateVariable* sv_cb_el1[2][3][3]  = {{{nullptr}}};
    mutable const StateVariable* sv_cb_el2[2][3][3]  = {{{nullptr}}};
    mutable const StateVariable* sv_cb_w_pc[2][3][3][3] = {{{{nullptr}}}};
    mutable const StateVariable* sv_cb_w_bs[2][3][3][3] = {{{{nullptr}}}};
    mutable SimTK::Vec3 last_vest_omega_H{0.0};
    mutable SimTK::Vec3 last_head_vel_H{0.0};
    mutable SimTK::Vec3 last_mahony_rot_vec{0.0};

    mutable std::deque<std::pair<double, OcularHistoryRecord>> history;
    mutable SimTK::Vector scratch_m_ctrl_1{1, 0.0};
    mutable SimTK::Vector scratch_m_ctrl_3{3, 0.0};

    mutable SimTK::Vec3 dbg_last_avor_omega_H{0.0};
    mutable SimTK::Vec3 dbg_last_tvor_omega_H{0.0};
    mutable SimTK::Vec3 dbg_last_cor_omega_H{0.0};

    // 9-Compartment Neuroanatomical Port Snapshots
    mutable OculomotorNuclei::RetinaOpticNerveCnIiPort          port_cn2_retina_state;
    mutable OculomotorNuclei::TrigeminalV1EomProprioceptionPort port_cnv1_trigeminal_state;
    mutable OculomotorNuclei::CerebellarFlocculusObserverPort   port_cb_flocculus_state;
    mutable OculomotorNuclei::SupraoculomotorVergenceDepthPort  port_soa_vergence_state;
    mutable OculomotorNuclei::SuperiorColliculusOpnPort         port_sc_opn_state;
    mutable OculomotorNuclei::PprfRimlfBurstGeneratorPort       port_pprf_rimlf_state;
    mutable OculomotorNuclei::VestibularNucleiVorCorPort        port_mvn_svn_state;
    mutable OculomotorNuclei::NphIncNeuralIntegratorPort        port_nph_inc_state;
    mutable OculomotorNuclei::OculomotorNuclei346PoolPort       port_cn346_pool_state;
    mutable OculomotorNuclei::FloccularAdaptiveCircuitPort      port_cb_adapt_state;

    struct OcularNoiseBank {
        static constexpr double kDt = 0.005;
        static constexpr int kChannels = 28;              // 12 retinal + 12 EOM motor + 4 EOM spindle
        int cached_seed = -1;
        int num_knots = 0;
        std::mt19937_64 rng;
        double alpha = 0.78;
        double sigma = 0.625;
        double bspline_norm = 1.0;
        double state_vals[kChannels] = {0.0};
        std::vector<double> knots;

        void ensureCapacity(double t_sec, int seed) {
            if (cached_seed != seed || num_knots == 0) {
                cached_seed = seed;
                num_knots = 0;
                knots.clear();
                rng.seed(static_cast<std::uint64_t>(static_cast<std::uint32_t>(seed)) + 0x517cc1b727220a95ULL);
                alpha = std::exp(-kDt / 0.015);
                sigma = std::sqrt(std::max(0.0, 1.0 - alpha * alpha));
                bspline_norm = 1.0 / std::sqrt(std::max(0.1, (18.0 + 16.0 * alpha + 2.0 * alpha * alpha) / 36.0));
                std::normal_distribution<double> n01(0.0, 1.0);
                for (int c = 0; c < kChannels; ++c) state_vals[c] = n01(rng);
                knots.insert(knots.end(), state_vals, state_vals + kChannels);
                num_knots = 1;
            }
            const int needed = static_cast<int>(std::floor(std::max(0.0, t_sec) / kDt)) + 4;
            if (num_knots >= needed) return;
            std::normal_distribution<double> n01(0.0, 1.0);
            const int add = std::max(128, needed - num_knots);
            const size_t old_sz = knots.size();
            knots.resize(old_sz + static_cast<size_t>(add * kChannels));
            for (int k = 0; k < add; ++k) {
                double* dst = knots.data() + old_sz + static_cast<size_t>(k * kChannels);
                for (int c = 0; c < kChannels; ++c) {
                    state_vals[c] = alpha * state_vals[c] + sigma * n01(rng);
                    dst[c] = state_vals[c];
                }
            }
            num_knots += add;
        }

        double eval(double t_sec, int ch) const {
            if (ch < 0 || ch >= kChannels || num_knots < 4) return 0.0;
            const double u = std::max(0.0, t_sec) / kDt;
            const int k = std::clamp(static_cast<int>(std::floor(u)), 0, num_knots - 3);
            const double f = u - static_cast<double>(k);
            const int k0 = std::max(0, k - 1);
            const double p0 = knots[static_cast<size_t>(k0 * kChannels + ch)];
            const double p1 = knots[static_cast<size_t>(k * kChannels + ch)];
            const double p2 = knots[static_cast<size_t>((k + 1) * kChannels + ch)];
            const double p3 = knots[static_cast<size_t>((k + 2) * kChannels + ch)];
            const double f2 = f * f, f3 = f2 * f, omf = 1.0 - f;
            return bspline_norm * (
                (omf * omf * omf) * p0
                + (3.0 * f3 - 6.0 * f2 + 4.0) * p1
                + (-3.0 * f3 + 3.0 * f2 + 3.0 * f + 1.0) * p2
                + f3 * p3) / 6.0;
        }
    };
    mutable OcularNoiseBank noise_bank;
};

} // namespace OpenSim

#endif // OPENSIM_FIXATION_CONTROLLER_H_
