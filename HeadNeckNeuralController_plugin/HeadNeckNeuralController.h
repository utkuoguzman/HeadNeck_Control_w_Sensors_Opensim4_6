#ifndef OPENSIM_HEAD_NECK_NEURAL_CONTROLLER_H_
#define OPENSIM_HEAD_NECK_NEURAL_CONTROLLER_H_

#include <OpenSim/OpenSim.h>
#include <OpenSim/Common/Function.h>
#include "BrainstemSpinalNuclei.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <deque>
#include <random>
#include <string>
#include <utility>
#include <vector>

#ifdef _WIN32
  #ifdef OSIMHEADNECKNEURAL_EXPORTS
    #define OSIMHEADNECKNEURAL_API __declspec(dllexport)
  #else
    #define OSIMHEADNECKNEURAL_API __declspec(dllimport)
  #endif
#else
  #define OSIMHEADNECKNEURAL_API
#endif

namespace OpenSim {

/**
 * Coordinate-Free Geometric & Tensor-Network Head-Neck Neuromuscular Controller.
 *
 * All sensory observers, cortical commands, brainstem reflexes (VCR), spinal reflexes (CCR/Ia/Ib/Renshaw/Ligament),
 * intersegmental chain anti-buckling, and bounded muscle synergy allocation operate intrinsically on:
 *   - SO(3) / Sp(1) & Lie algebra so(3) (resolved in the anatomical skull/trunk spatial triad [e1=X, e2=Y, e3=Z]),
 *   - Covariant (0,2) physical plant tensors { I_3(q), K_g,3(q), K_disc,3(q), G_mu,3(q) } pulled back from Simbody,
 *   - GL(d)-invariant muscle-fiber Tucker/SVD synergy projectors P_syn = V_syn * V_syn^T on R^M,
 *   - Disc-metric-orthogonal kinematic chain nullspace Pi_null = I_d - P_comp * J_omega on T_q Q.
 *
 * Zero Euler/Cardan coordinate names exist anywhere in controller properties, states, outputs, or control laws.
 */
class OSIMHEADNECKNEURAL_API HeadNeckNeuralController : public Controller {
OpenSim_DECLARE_CONCRETE_OBJECT(HeadNeckNeuralController, Controller);

public:
    // --- 1. Voluntary SE(3) Command & Cortical Impedance Invariants ---
    OpenSim_DECLARE_PROPERTY(desired_rotation_vec, SimTK::Vec3,
        "Desired skull attitude rotation vector xi_d in so(3) [rad] relative to neutral (R_d = exp([xi_d x]) * R_0; default: (0,0,0))");
    OpenSim_DECLARE_PROPERTY(desired_translation_vec, SimTK::Vec3,
        "Desired horizontal skull/C1-on-trunk translation p_d in R^3 [m] (default: (0,0,0))");
    OpenSim_DECLARE_PROPERTY(w_translation, double,
        "Scalar Riemannian task-priority weight in [0, 1] for horizontal translation vs attitude (0=attitude-only; default: 0.0)");
    OpenSim_DECLARE_PROPERTY(urgency, double,
        "Unified CNS alertness & vigor dial u in [-1, 1]: -1=passive, 0=quiet/reflex baseline, (0,1]=voluntary/braced (default: 0.0)");
    OpenSim_DECLARE_PROPERTY(trajectory_tau, double,
        "Base time constant tau_0 [s] for 3rd-order critically-damped SE(3) trajectory planner (default: 0.28)");
    OpenSim_DECLARE_PROPERTY(fc_voluntary, double,
        "Cortical motor command 2nd-order low-pass cutoff frequency [Hz] (default: 2.15)");

    OpenSim_DECLARE_PROPERTY(omega_task, double,
        "Cortical SO(3) attitude impedance natural frequency [rad/s] multiplying I_3 (default: 12.0)");
    OpenSim_DECLARE_PROPERTY(k_iso_task, double,
        "SO(3)-invariant isotropic cortical rotational stiffness floor [Nm/rad] multiplying E_3 = diag(1,1,1) (default: 0.0)");
    OpenSim_DECLARE_PROPERTY(zeta_task, double,
        "Cortical SO(3) attitude impedance damping ratio [-] (default: 1.05)");
    OpenSim_DECLARE_PROPERTY(c_grav_task, double,
        "Cortical SO(3) attitude stiffness multiple on gravitational Hessian K_g,3 [-] (default: 1.40)");
    OpenSim_DECLARE_PROPERTY(c_musc_task, double,
        "Cortical SO(3) attitude stiffness weight on muscle capacity tensor G_mu,3 [-] (default: 2.20)");
    OpenSim_DECLARE_PROPERTY(c_disc_task, double,
        "Cortical SO(3) attitude stiffness multiple on osteoligamentous tensor K_disc,3 [-] (default: 1.20)");
    OpenSim_DECLARE_PROPERTY(ki_task, double,
        "Cortical SO(3) attitude integral rate [1/s] multiplying task stiffness tensor (default: 2.20)");

    OpenSim_DECLARE_PROPERTY(omega_shift, double,
        "Cortical nullspace translation stiffness scale [-] multiplying K_disc,d (default: 1.20)");
    OpenSim_DECLARE_PROPERTY(zeta_shift, double,
        "Cortical nullspace translation derivative time constant [s] multiplying K_disc,d (default: 0.06)");
    OpenSim_DECLARE_PROPERTY(ki_shift, double,
        "Cortical nullspace translation integral rate [1/s] multiplying K_disc,d (default: 3.50)");
    OpenSim_DECLARE_PROPERTY(c_ff_shift, double,
        "Voluntary nullspace S-bend feedforward stiffness multiple on K_disc,d [-] (default: 1.00)");
    OpenSim_DECLARE_PROPERTY(k_trans_obs_pos, double,
        "Cortical attitude stabilization coupling from SE2(3) horizontal position [1/m] via u_up x p_obs (default: 0.0)");
    OpenSim_DECLARE_PROPERTY(k_trans_obs_vel, double,
        "Cortical attitude stabilization coupling from SE2(3) horizontal velocity [s/m] via u_up x v_obs (default: 0.0)");
    OpenSim_DECLARE_PROPERTY(k_shift_obs_pos, double,
        "SE2(3) observer horizontal position-to-shift counter-translation gain [m/m] (default: 0.0)");
    OpenSim_DECLARE_PROPERTY(k_shift_obs_vel, double,
        "SE2(3) observer horizontal velocity-to-shift counter-translation gain [s] (default: 0.0)");
    OpenSim_DECLARE_PROPERTY(shift_station_blend, double,
        "Horizontal shift station blend [0=atlanto-occipital skull origin, 1=skull COM] (default: 0.0)");
    OpenSim_DECLARE_PROPERTY(tau_obs_washout, double,
        "High-pass washout time constant [s] on SE2(3) observer position/velocity feeding shift loop (default: 4.0)");

    // --- 2. Brainstem Vestibulo-Collic Reflex (VCR) Covariant Tensor Pencil Invariants ---
    // K_ton = alpha_grav_ton * K_g,3 + omega_ton^2 * I_3 + gamma_musc_ton * G_mu,3 + c_disc_ton * K_disc,3
    OpenSim_DECLARE_PROPERTY(alpha_grav_ton, double,
        "Tonic VCR dimensionless multiple on gravitational Hessian K_g,3 (>=1 guarantees static tilt stability; default: 0.65)");
    OpenSim_DECLARE_PROPERTY(omega_ton, double,
        "Tonic VCR natural frequency [rad/s] on kinetic inertia tensor I_3 (default: 5.0)");
    OpenSim_DECLARE_PROPERTY(gamma_musc_ton, double,
        "Tonic VCR dimensionless weight on muscle capacity tensor G_mu,3 (default: 0.08)");
    OpenSim_DECLARE_PROPERTY(c_disc_ton, double,
        "Tonic VCR dimensionless multiple on osteoligamentous stiffness tensor K_disc,3 (default: 0.15)");
    OpenSim_DECLARE_PROPERTY(p_ton, double,
        "Tonic VCR 2nd-order filter primary pole [rad/s] (default: 12.0)");
    OpenSim_DECLARE_PROPERTY(ki_grav_ton, double,
        "Brainstem INC/MVN leaky verticality integrator rate [1/s] multiplying K_g,3 (identically 0 around gravity; default: 0.35)");
    OpenSim_DECLARE_PROPERTY(c_musc_ki_ton, double,
        "Covariant horizontal muscle-capacity weight [1/s] on G_mu,H inside brainstem tonic verticality integrator pencil (default: 0.0)");
    OpenSim_DECLARE_PROPERTY(tau_ton_int, double,
        "Brainstem tonic verticality integrator leak time constant [s] (default: 4.0)");
    OpenSim_DECLARE_PROPERTY(c_ton_schur, double,
        "Brainstem somatogravic horizontal Schur-complement unloading gain [-] on G_mu,H<-g * G_mu,gg^+ * G_mu,g<-H (default: 0.0)");
    OpenSim_DECLARE_PROPERTY(tau_ton_schur, double,
        "Brainstem somatogravic horizontal Schur-complement low-pass time constant [s] (default: 0.60)");
    OpenSim_DECLARE_PROPERTY(beta_ton_schur, double,
        "Brainstem band-limited tonic-velocity horizontal Schur-complement unloading time scale [s] in [0, 0.35] (default: 0.0)");
    OpenSim_DECLARE_PROPERTY(c_oto_schur, double,
        "Brainstem 3rd-order regular-otolith somatogravic tilt gain [-] on G_mu,H<-g * G_mu,gg^+ * G_mu,g<-H (default: 0.0)");
    OpenSim_DECLARE_PROPERTY(tau_oto_schur, double,
        "Brainstem 3rd-order regular-otolith somatogravic low-pass time constant [s] (default: 2.0)");

    // D_sc = omega_sc * I_3 + beta_musc_sc * G_mu,3 + c_disc_sc * K_disc,3 + c_grav_sc * K_g,3
    OpenSim_DECLARE_PROPERTY(omega_sc, double,
        "Semicircular canal VCR damping rate [rad/s] multiplying kinetic inertia tensor I_3 (default: 16.0)");
    OpenSim_DECLARE_PROPERTY(beta_musc_sc, double,
        "Semicircular canal VCR damping time scale [s] multiplying muscle capacity tensor G_mu,3 (default: 0.05)");
    OpenSim_DECLARE_PROPERTY(c_disc_sc, double,
        "Semicircular canal VCR damping time scale [s] multiplying osteoligamentous tensor K_disc,3 (default: 0.05)");
    OpenSim_DECLARE_PROPERTY(c_grav_sc, double,
        "Semicircular canal VCR gravito-rotational damping time scale [s] multiplying K_g,3 (default: 0.0)");
    OpenSim_DECLARE_PROPERTY(z_sc, double,
        "Semicircular canal VCR state-space lead zero time constant [s] (default: 0.010)");
    OpenSim_DECLARE_PROPERTY(p_sc, double,
        "Semicircular canal VCR 2nd-order filter primary pole [rad/s] (default: 18.0)");
    OpenSim_DECLARE_PROPERTY(c_omega_p_sc, double,
        "Covariant graviceptive canal pole weight [s] scaling I_3^-1 * K_g,3 inside PSD pole pencil (default: 0.0)");
    OpenSim_DECLARE_PROPERTY(c_musc_p_sc, double,
        "Covariant muscle-capacity canal pole weight [rad*s] scaling I_3^-1 * G_mu,3 inside PSD pole pencil (default: 0.0)");
    OpenSim_DECLARE_PROPERTY(c_inert_sc, double,
        "Semicircular canal calyx-afferent fractional inertial relief gain in [0, 0.65] on I_3 * alpha_canal (default: 0.0)");

    // Phasic otolith acts on coordinate-free cross product eta_a = u_up_head x delta_f_head in so(3):
    // K_phas = alpha_inert_phas * (K_g,3 / g) + gamma_musc_phas * (G_mu,3 / g) + c_disc_phas * (K_disc,3 / g)
    OpenSim_DECLARE_PROPERTY(alpha_inert_phas, double,
        "Phasic otolith dimensionless inertial-whiplash cancellation gain on (K_g,3 / g) * (u_up x df) (default: 0.35)");
    OpenSim_DECLARE_PROPERTY(gamma_musc_phas, double,
        "Phasic otolith dimensionless muscle-capacity gain on (G_mu,3 / g) * (u_up x df) (default: 0.05)");
    OpenSim_DECLARE_PROPERTY(c_disc_phas, double,
        "Phasic otolith dimensionless osteoligamentous gain on (K_disc,3 / g) * (u_up x df) (default: 0.0)");
    OpenSim_DECLARE_PROPERTY(z_phas, double,
        "Phasic otolith VCR state-space lead zero time constant [s] (default: 0.010)");
    OpenSim_DECLARE_PROPERTY(p_phas, double,
        "Phasic otolith VCR 2nd-order filter primary pole [rad/s] (default: 5.0)");

    // Smooth C^infty vestibular peripheral & high-G sensory reweighting invariants
    OpenSim_DECLARE_PROPERTY(oto_reweight_a0_mps2, double,
        "Somatogravic Hill-4 horizontal linear acceleration half-power scale a0 [m/s^2] (0=off; default: 10.0)");
    OpenSim_DECLARE_PROPERTY(oto_reweight_tau_s, double,
        "Somatogravic horizontal acceleration envelope recovery time constant [s] (default: 0.18)");
    OpenSim_DECLARE_PROPERTY(tau_oto_acc_filt, double,
        "Continuous state-space skull velocity washout time constant [s] for otolith linear acceleration sensing (default: 0.0040)");
    OpenSim_DECLARE_PROPERTY(rfn_reweight_tau_s, double,
        "Continuous rFN/Peterka sensory reweighting envelope release time constant [s] (default: 0.60)");
    OpenSim_DECLARE_PROPERTY(rfn_tilt_sigma_rad, double,
        "Continuous rFN bimodal trunk-in-space tilt threshold [rad] (default: 0.022)");
    OpenSim_DECLARE_PROPERTY(rfn_lin_acc_weight, double,
        "Peterka linear-acceleration variance weight against trunk tilt [(rad/(m/s^2))^2] (default: 0.0012)");
    OpenSim_DECLARE_PROPERTY(rfn_vcr_boost_gain, double,
        "Continuous VCR tonic verticality boost factor under trunk tilt (default: 2.0)");
    OpenSim_DECLARE_PROPERTY(rfn_ccr_soften_frac, double,
        "Continuous CCR head-on-trunk softening fraction under trunk tilt (default: 0.35)");
    OpenSim_DECLARE_PROPERTY(rfn_canal_lead_add_s, double,
        "Continuous rFN/Peterka semicircular canal velocity-lead boost during support tilt [s] (default: 0.30)");
    OpenSim_DECLARE_PROPERTY(rfn_psc_boost_gain, double,
        "Continuous rFN/Peterka semicircular canal washout pole boost factor during support tilt (default: 0.0)");
    OpenSim_DECLARE_PROPERTY(rfn_ccr_damp_boost, double,
        "Continuous rFN/Peterka dynamic cervical velocity damping boost during support tilt [s] (default: 1.20)");
    OpenSim_DECLARE_PROPERTY(rfn_kton_grav_gain, double,
        "Continuous rFN tilt-evoked tonic VCR stiffness weight on gravitational toppling tensor Kg3 (default: 0.0)");
    OpenSim_DECLARE_PROPERTY(rfn_kton_musc_gain, double,
        "Continuous rFN tilt-evoked tonic VCR stiffness weight on horizontal muscular capacity tensor Gmu_horiz (default: 0.0)");
    OpenSim_DECLARE_PROPERTY(rfn_dsc_grav_gain, double,
        "Continuous rFN tilt-evoked semicircular canal damping weight on Kg3 [s] (default: 0.0)");
    OpenSim_DECLARE_PROPERTY(rfn_dsc_musc_gain, double,
        "Continuous rFN tilt-evoked semicircular canal damping weight on Gmu_horiz [s] (default: 0.0)");
    OpenSim_DECLARE_PROPERTY(rfn_ccr_grav_gain, double,
        "Continuous rFN tilt-evoked cervical co-contraction stiffness weight on Kg3 (default: 0.0)");
    OpenSim_DECLARE_PROPERTY(rfn_ccr_musc_gain, double,
        "Continuous rFN tilt-evoked cervical co-contraction stiffness weight on Gmu_horiz (default: 0.0)");
    OpenSim_DECLARE_PROPERTY(rfn_dccr_grav_gain, double,
        "Continuous rFN tilt-evoked cervical velocity damping weight on Kg3 [s] (default: 0.0)");
    OpenSim_DECLARE_PROPERTY(rfn_dccr_musc_gain, double,
        "Continuous rFN tilt-evoked cervical velocity damping weight on Gmu_horiz [s] (default: 0.0)");
    OpenSim_DECLARE_PROPERTY(rfn_ccr_filt_hz, double,
        "2nd-order Butterworth synaptic bandwidth [Hz] for spinal tilt-CCR (K_ccr_rw/D_ccr_rw); 0=bypass (default: 0.0)");
    OpenSim_DECLARE_PROPERTY(p_sc_fast_pole, double,
        "Central MVST/rFN semicircular canal derivative bandwidth pole [rad/s] for v_sc (default: 250.0)");
    OpenSim_DECLARE_PROPERTY(phasic_oto_tanh_mps2, double,
        "C^infty utricular hair-bundle tangential shear tanh ceiling [m/s^2] before macular lead (0=off; default: 16.0)");
    OpenSim_DECLARE_PROPERTY(phasic_oto_sat_mps2, double,
        "Optional linear-below-knee C^1 phasic otolith input ceiling [m/s^2] (0=off; default: 0.0)");
    OpenSim_DECLARE_PROPERTY(phasic_torque_sat_nm, double,
        "Optional linear-below-knee C^1 sustained phasic VCR torque ceiling [Nm] (0=off; default: 0.0)");
    OpenSim_DECLARE_PROPERTY(phasic_lead_sat_nm, double,
        "Optional linear-below-knee C^1 phasic VCR lead torque ceiling [Nm] (0=off; default: 0.0)");
    OpenSim_DECLARE_PROPERTY(phasic_torque_tanh_nm, double,
        "Optional C^infty post-filter phasic VCR torque tanh ceiling [Nm] (0=off; default: 0.0)");
    OpenSim_DECLARE_PROPERTY(highg_oto_knee_mps2, double,
        "High-G translational acceleration threshold [m/s^2] (0=off; default: 0.0)");
    OpenSim_DECLARE_PROPERTY(highg_transition_mps2, double,
        "High-G quadratic attenuation half-width [m/s^2] (default: 0.65)");
    OpenSim_DECLARE_PROPERTY(highg_irr_knee_ratio, double,
        "Irregular otolith excess ratio relative to highg_oto_knee_mps2 (default: 1.90)");
    OpenSim_DECLARE_PROPERTY(highg_phas_pole_boost, double,
        "High-G phasic pole boost [rad/s] scaled by (1 - g_highg) (default: 0.0)");
    OpenSim_DECLARE_PROPERTY(highg_phas_sust_floor, double,
        "High-G floor in [0, 1] on sustained phasic gain (default: 0.0)");
    OpenSim_DECLARE_PROPERTY(highg_p_sc_floor, double,
        "High-G canal pole floor [rad/s] as g_highg -> 0 (default: 60.0)");
    OpenSim_DECLARE_PROPERTY(highg_tau_lead_add_s, double,
        "High-G additive synaptic lead pole relaxation [s] scaled by (1 - g_highg) (default: 0.0)");
    OpenSim_DECLARE_PROPERTY(highg_sc_gain_boost, double,
        "High-G otolith-to-canal sensory reweighting boost [-] scaled by (1 - g_highg) (default: 0.0)");
    OpenSim_DECLARE_PROPERTY(highg_brace_phas_suppress, double,
        "Ballistic high-urgency phasic suppression in [0, 0.90] for u > 0.5 (default: 0.0)");
    OpenSim_DECLARE_PROPERTY(vcr_compliant_share, double,
        "Chain distribution blend in [0, 1] from equal-wrench J_omega^T (0) to inertial wrench M_d*P_comp (1) (default: 0.0)");

    // --- 3. Spinal Proprioceptive CCR & Muscle-Fiber Synergy Tensor Network ---
    OpenSim_DECLARE_PROPERTY(kappa_ia_local, double,
        "Homonymous 1D muscle-fiber Ia stretch reflex gain [excitation / (imp/s)] (default: 0.003)");
    OpenSim_DECLARE_PROPERTY(kappa_ia_synergy, double,
        "GL(d)-invariant Tucker/SVD muscle-synergy Ia reflex gain on P_syn = V_syn * V_syn^T (default: 0.002)");
    OpenSim_DECLARE_PROPERTY(c_disc_ccr, double,
        "Covariant spinal CCR stiffness multiple on osteoligamentous tensor K_disc,3 [-] (default: 0.10)");
    OpenSim_DECLARE_PROPERTY(gamma_musc_ccr, double,
        "Covariant spinal CCR stiffness weight on muscle capacity tensor G_mu,3 [-] (default: 0.04)");
    OpenSim_DECLARE_PROPERTY(c_grav_ccr, double,
        "Covariant spinal CCR stiffness multiple on gravitational Hessian K_g,3 [-] (default: 0.0)");
    OpenSim_DECLARE_PROPERTY(kappa_obliq_ccr, double,
        "Covariant spinal CCR decoupling gain [-] on traceless off-diagonal muscle cross-coupling tensor G_mu,off = G_mu,3^raw - G_mu,3 (default: 0.0)");
    OpenSim_DECLARE_PROPERTY(beta_obliq_ccr, double,
        "Covariant spinal CCR velocity decoupling time scale [s] on traceless off-diagonal muscle coupling tensor G_mu,off (default: 0.0)");
    OpenSim_DECLARE_PROPERTY(c_schur_obliq_ccr, double,
        "Covariant spinal CCR horizontal Schur-complement unloading gain [-] on G_mu,H<-g * G_mu,gg^+ * G_mu,g<-H (default: 0.0)");
    OpenSim_DECLARE_PROPERTY(z_ccr, double,
        "Spinal CCR velocity lead time constant [s] (default: 0.008)");
    OpenSim_DECLARE_PROPERTY(p_ccr, double,
        "Spinal CCR 2nd-order interneuron filter pole [rad/s] (default: 85.0)");
    OpenSim_DECLARE_PROPERTY(K_recip_inhib, double,
        "Voluntary-gated Sherrington antagonist reciprocal inhibition floor in [0, 1] (0=full block; default: 0.0)");
    OpenSim_DECLARE_PROPERTY(K_gamma_dyn, double,
        "Dynamic fusimotor alpha-gamma coactivation gain in [0, 1] (default: 0.90)");
    OpenSim_DECLARE_PROPERTY(K_gamma_stat, double,
        "Static fusimotor alpha-gamma coactivation gain in [0, 1] (default: 0.70)");

    // --- 4. Chain Nullspace Curvature Anti-Buckling & Tier B Spinal Loops ---
    OpenSim_DECLARE_PROPERTY(kappa_buckle, double,
        "Dimensionless chain nullspace curvature stiffness multiple on K_disc,d (default: 0.15)");
    OpenSim_DECLARE_PROPERTY(beta_buckle, double,
        "Chain nullspace curvature damping time scale [s] multiplying K_disc,d (default: 0.006)");
    OpenSim_DECLARE_PROPERTY(beta_buckle_vol, double,
        "Voluntary-mode chain nullspace curvature damping time scale [s] multiplying K_disc,d (default: 0.004)");

    OpenSim_DECLARE_PROPERTY(tau_lead_pole, double,
        "Universal causal biproper 1st-order synaptic lead compensator pole [s] (default: 0.012)");

    OpenSim_DECLARE_PROPERTY(K_gto_ib, double,
        "Golgi Tendon Organ (Ib) autogenic inhibition gain [excitation / (imp/s)] (default: 0.00045)");
    OpenSim_DECLARE_PROPERTY(p_gto_ib, double,
        "Disynaptic Group Ib interneuron low-pass pole [rad/s] (default: 150.0)");
    OpenSim_DECLARE_PROPERTY(thresh_gto_ib, double,
        "C1-smooth Group Ib recruitment threshold above baseline [imp/s] (default: 0.50)");
    OpenSim_DECLARE_PROPERTY(K_gto_vol_suppress, double,
        "Voluntary-gated presynaptic suppression of Group Ib inhibition in [0, 1] (default: 0.85)");
    OpenSim_DECLARE_PROPERTY(K_renshaw, double,
        "Lamina IX Renshaw cell recurrent inhibition dimensionless gain (default: 0.16)");
    OpenSim_DECLARE_PROPERTY(tau_renshaw, double,
        "Renshaw cell membrane decay time constant [s] (default: 0.022)");
    OpenSim_DECLARE_PROPERTY(k_act_feedback, double,
        "Local inner activation feedback gain K_a (Goldfarb 2014 / Mansouri Fig. 5.1f) compensating muscle activation/deactivation asymmetry.");
    OpenSim_DECLARE_PROPERTY(K_lig_protective, double,
        "Articular ligamento-muscular protective reflex gain (default: 0.09)");
    OpenSim_DECLARE_PROPERTY(p_lig_reflex, double,
        "Polysynaptic articular ligament reflex pole [rad/s] (default: 40.0)");

    // --- 5. Sensory Recruitment Thresholds, SE2(3) Observer & Noise Invariants ---
    OpenSim_DECLARE_PROPERTY(thresh_spindle_ia, double, "Primary (Ia) spindle modulation threshold [imp/s] (default: 0.50)");
    OpenSim_DECLARE_PROPERTY(thresh_spindle_ii, double, "Secondary (II) spindle modulation threshold [imp/s] (default: 0.25)");
    OpenSim_DECLARE_PROPERTY(thresh_vest_tilt, double, "Vestibular graviceptive tilt threshold [rad] (default: 0.002)");
    OpenSim_DECLARE_PROPERTY(thresh_vest_scc, double, "Vestibular semicircular canal velocity threshold [rad/s] (default: 0.005)");
    OpenSim_DECLARE_PROPERTY(thresh_vest_oto, double, "Vestibular otolith specific-force threshold [m/s^2] (default: 0.005)");

    OpenSim_DECLARE_PROPERTY(Kp_mahony, double, "Mahony SO(3) proportional attitude fusion gain [rad/s] (default: 0.25)");
    OpenSim_DECLARE_PROPERTY(Ki_mahony, double, "Mahony SO(3) integral velocity-storage bias lock gain [rad/s^2] (default: 0.008)");
    OpenSim_DECLARE_PROPERTY(w_oto_mahony, double, "Mahony otolith gravity weight relative to proprioceptive FK (default: 0.50)");
    OpenSim_DECLARE_PROPERTY(vs_leak_rate, double, "Velocity-storage leak rate [1/s] (default: 0.05)");
    OpenSim_DECLARE_PROPERTY(tau_vel_leak, double, "Cerebellar SE2(3) linear velocity-storage leak time constant [s] (default: 15.0)");
    OpenSim_DECLARE_PROPERTY(tau_pos_leak, double, "Cerebellar SE2(3) linear position-tether leak time constant [s] (default: 5.0)");
    OpenSim_DECLARE_PROPERTY(enable_visual_fusion, bool, "Fuse binocular retinal slip, horizon & vergence depth into cerebellar SE2(3) observer when eyes are open (default: true)");
    OpenSim_DECLARE_PROPERTY(w_visual_mahony, double, "Mahony visual horizon/verticality innovation weight relative to proprioceptive FK (default: 0.85)");
    OpenSim_DECLARE_PROPERTY(Kp_visual_slip, double, "Floccular/nodular rotational retinal-slip fusion gain into observer & velocity storage (default: 1.60)");
    OpenSim_DECLARE_PROPERTY(Kv_visual_parallax, double, "Translational motion-parallax retinal-slip fusion gain into SE2(3) linear velocity (default: 2.40)");
    OpenSim_DECLARE_PROPERTY(visual_conflict_sigma, double, "Peterka Bayesian visual-vestibular conflict scale [rad/s] down-weighting moving-room slip (default: 0.18)");
    OpenSim_DECLARE_PROPERTY(enable_eye_head_synergy, bool, "Enable Superior Colliculus coordinated eye-head gaze shift recruitment beyond ocular comfort zone (default: false)");
    OpenSim_DECLARE_PROPERTY(eye_head_deadzone_rad, double, "Eye-only oculomotor comfort-zone radius [rad] before head gaze recruitment engages (default: 0.18)");
    OpenSim_DECLARE_PROPERTY(K_eye_head_synergy, double, "Fraction of eccentric binocular gaze shift transferred to cortical head gaze target (default: 0.85)");

    // --- 6. Subsystem Enable Switches (Zero Axis-Specific Booleans; All Subsystems ON in Full Model) ---
    OpenSim_DECLARE_PROPERTY(enable_ccr, bool, "Master switch enabling Cervico-Collic Reflex (default: true)");
    OpenSim_DECLARE_PROPERTY(enable_ccr_spinal, bool, "Switch enabling fiber/synergy Ia CCR reflex drive (default: true)");
    OpenSim_DECLARE_PROPERTY(enable_ccr_task, bool, "Switch enabling covariant tensor CCR wrench feedback (default: true)");
    OpenSim_DECLARE_PROPERTY(enable_vcr, bool, "Master switch enabling Brainstem Vestibulo-Collic Reflex (default: true)");
    OpenSim_DECLARE_PROPERTY(enable_vcr_tonic, bool, "Switch enabling tonic graviceptive VCR tensor pathway (default: true)");
    OpenSim_DECLARE_PROPERTY(enable_vcr_canal, bool, "Switch enabling semicircular canal VCR tensor pathway (default: true)");
    OpenSim_DECLARE_PROPERTY(enable_vcr_phasic, bool, "Switch enabling phasic otolith VCR tensor pathway (default: true)");
    OpenSim_DECLARE_PROPERTY(enable_task_controller, bool, "Master switch enabling Cortical SE(3) task controller (default: true)");
    OpenSim_DECLARE_PROPERTY(enable_task_integral, bool, "Switch enabling Cortical SE(3) integral action (default: true)");
    OpenSim_DECLARE_PROPERTY(enable_decoder, bool, "Switch enabling proprioceptive Jacobian state decoder (default: true)");
    OpenSim_DECLARE_PROPERTY(enable_mahony, bool, "Switch enabling cerebellar SE2(3) Mahony observer (default: true)");
    OpenSim_DECLARE_PROPERTY(enable_left_vestibular, bool,
        "Switch enabling left-ear peripheral 8th-nerve vestibular & GVS afferent transmission (false = complete left vestibular lesion; default: true)");
    OpenSim_DECLARE_PROPERTY(enable_right_vestibular, bool,
        "Switch enabling right-ear peripheral 8th-nerve vestibular & GVS afferent transmission (false = complete right vestibular lesion; default: true)");
    OpenSim_DECLARE_PROPERTY(enable_gvs, bool,
        "Master switch enabling Galvanic Vestibular Stimulation (GVS) peripheral current injection; false strictly zeroes all GVS paths (default: false)");
    OpenSim_DECLARE_PROPERTY(enable_efference_cancellation, bool, "Switch enabling spindle & vestibular efference cancellation (default: true)");
    OpenSim_DECLARE_PROPERTY(enable_fusimotor, bool, "Switch enabling two-stage dynamic/static fusimotor drive (default: true)");
    OpenSim_DECLARE_PROPERTY(enable_reciprocal_inhibition, bool, "Switch enabling Sherrington reciprocal inhibition (default: true)");
    OpenSim_DECLARE_PROPERTY(enable_antibuckling, bool, "Switch enabling chain nullspace curvature anti-buckling (default: true)");
    OpenSim_DECLARE_PROPERTY(enable_lead_compensators, bool, "Switch enabling causal biproper 1st-order branch lead compensators (default: true)");
    OpenSim_DECLARE_PROPERTY(enable_eye_afferents, bool, "Include extraocular muscles in controller state allocation (default: false)");
    OpenSim_DECLARE_PROPERTY(enable_gto_reflex, bool, "Switch enabling Group Ib Golgi Tendon Organ reflex (default: true)");
    OpenSim_DECLARE_PROPERTY(enable_renshaw, bool, "Switch enabling Lamina IX Renshaw recurrent inhibition (default: true)");
    OpenSim_DECLARE_PROPERTY(enable_ligament_reflex, bool, "Switch enabling articular ligamento-muscular reflex (default: true)");
    OpenSim_DECLARE_PROPERTY(enable_sensor_noise, bool, "Toggle Tier-1 physiological afferent noise (default: false)");
    OpenSim_DECLARE_PROPERTY(enable_motor_noise, bool, "Toggle Tier-1 physiological motor noise (default: false)");
    OpenSim_DECLARE_PROPERTY(noise_seed, int, "Deterministic PRNG seed for noise bank (default: 42)");
    OpenSim_DECLARE_PROPERTY(noise_scale, double, "Global amplitude scale for physiological noise (default: 1.0)");

    // --- 7. Generalized Manifold Topology & Per-Muscle u0 Properties (for arbitrary d-DOF / M-muscle models) ---
    OpenSim_DECLARE_LIST_PROPERTY(baseline_muscle_excitations, double,
        "Optional per-muscle static equilibrium baseline excitations u0 in [0, 1]^M (empty uses legacy table / default_activation)");
    OpenSim_DECLARE_PROPERTY(eps_musc_metric, double,
        "Dimensionless muscle-capacity metric regularization on W_d = K_disc,d + eps_musc_metric * G_mu,d (default: 0.0)");
    OpenSim_DECLARE_PROPERTY(decoder_tikhonov_eps, double,
        "Tikhonov regularization [m^2] on J_l * J_l^T inside kinematic spindle decoder (default: 1e-8)");
    OpenSim_DECLARE_PROPERTY(use_tonic_nullspace_posture, bool,
        "Use pure tendon-compensated Group II posture cuneate_neck_q inside anti-buckling stiffness (default: false)");

    // --- 8. 4-Priority Operational Space Control (OSC), S^2 Gaze Ray & Isometric Muscle Nullspace ---
    OpenSim_DECLARE_PROPERTY(task_station_body, std::string,
        "Target anatomical body name in BodySet for direct SE(3)* spatial wrench interface (empty='skull')");
    OpenSim_DECLARE_PROPERTY(task_station_offset, SimTK::Vec3,
        "Body-local station offset r_loc [m] on task_station_body where commanded_force_vec acts (default: (0,0,0))");
    OpenSim_DECLARE_PROPERTY(commanded_moment_vec, SimTK::Vec3,
        "Direct external SE(3)* moment vector [Nm] in neutral anatomical triad mapped via J_w,S^T (default: (0,0,0))");
    OpenSim_DECLARE_PROPERTY(commanded_force_vec, SimTK::Vec3,
        "Direct external SE(3)* linear force vector [N] in neutral anatomical triad mapped via J_v,S^T (default: (0,0,0))");
    OpenSim_DECLARE_PROPERTY(enable_gaze_ray_priority, bool,
        "Enable torsion-free Priority-1 sightline pointing on S^2 (Donders'/Listing's manifold; default: false)");
    OpenSim_DECLARE_PROPERTY(gaze_ray_local_dir, SimTK::Vec3,
        "Unit sightline direction fixed in anatomical skull frame (default: (1,0,0))");
    OpenSim_DECLARE_PROPERTY(desired_gaze_dir, SimTK::Vec3,
        "Desired unit sightline direction on S^2 in anatomical trunk triad (default: (1,0,0))");
    OpenSim_DECLARE_PROPERTY(use_dynamically_consistent_osc, bool,
        "Use Khatib M_d^-1 dynamically-consistent Priority-1 nullspace projector N_1^T (default: false)");
    OpenSim_DECLARE_PROPERTY(premotor_allocator_mode, int,
        "Muscle allocator: 0=Exact Bounded QP, 1=Pure-ReLU E/I Rate-RNN (live A(q)), 2=Pure-ReLU Static-Weight E/I Rate-RNN (fixed A0), 3=Real-Time Alpha-Pool Activation-Closed Pure-ReLU E/I Rate-RNN (fixed A0), 4=Proprioceptive ReLU Gain-Field E/I Rate-RNN (spindle-inferred A_hat(q), P_hat(q)) (default: 4)");
    OpenSim_DECLARE_PROPERTY(tau_premotor_ode, double,
        "Lamina VII premotor E/I rate-neuron membrane time constant [s] (default: 0.005)");
    OpenSim_DECLARE_PROPERTY(gamma_premotor_ode, double,
        "Lamina VII premotor E/I recurrent error gain (default: 3.0)");
    OpenSim_DECLARE_PROPERTY(tau_gf_ode, double,
        "Proprioceptive S^2 gain-field ReLU neuron membrane time constant [s] (default: 0.005)");
    OpenSim_DECLARE_PROPERTY(premotor_unilateral_ff_gain, double,
        "Unilateral pull-only agonist feedforward compensation scale in [0, 1] for premotor RNN (default: 1.0)");
    OpenSim_DECLARE_PROPERTY(premotor_ff_passes, int,
        "Matrix-free P-NCG multi-DOF active-set pure-ReLU feedforward passes in premotor allocator (0=diagonal/legacy, 1..12=P-NCG passes; default: 2)");
    OpenSim_DECLARE_PROPERTY(enable_premotor_diagnostics, bool,
        "Compute ground-truth A_hat/P_hat verification metrics against Simbody (default: false)");

    // --- 8B. Size-Principle Histology, Ascending Spinovestibular (C5-T1) & Reticulospinal (PRF/MRF) Tracts ---
    OpenSim_DECLARE_PROPERTY(enable_size_principle_recruitment, bool,
        "Enable Henneman size-principle slow/fast motor recruitment and per-muscle activation time constant sync (default: false)");
    OpenSim_DECLARE_PROPERTY(k_size_principle, double,
        "Dimensionless Henneman slow-vs-fast recruitment modulation strength in [0, 1] (default: 0.35)");
    OpenSim_DECLARE_PROPERTY(k_spinovest_pos, double,
        "Lower-cervical (C5-T1) ascending spinovestibular stiffness multiple on K_disc,3 feeding MVN/LVN (default: 0.0)");
    OpenSim_DECLARE_PROPERTY(d_spinovest_vel, double,
        "Lower-cervical (C5-T1) ascending spinovestibular damping rate [rad/s] on I_3 feeding MVN/LVN (default: 0.0)");
    OpenSim_DECLARE_PROPERTY(c_spinovest_rfn, double,
        "Lower-cervical base-shear velocity weight [s] feeding rFN sensory reweighting envelope (default: 0.0)");
    OpenSim_DECLARE_PROPERTY(tau_spinovest_filt, double,
        "Medullary spinovestibular ascending low-pass filter time constant [s] (default: 0.015)");
    OpenSim_DECLARE_PROPERTY(enable_retic_dynamics, bool,
        "Filter reticulospinal anti-buckling tone through 1st-order PRF/MRF nucleus state (default: false)");
    OpenSim_DECLARE_PROPERTY(tau_retic_ode, double,
        "PRF/MRF reticulospinal tone transition time constant [s] (default: 0.045)");
    OpenSim_DECLARE_PROPERTY(retic_ccr_compliant_share, double,
        "Fraction in [0, 1] of 3D CCR wrench routed through compliant chain mode K_disc * P_comp * K_disc,3^-1 (default: 0.0)");
    OpenSim_DECLARE_PROPERTY(d_retic_postural, double,
        "PRF/MRF reticulospinal intersegmental viscous postural damping scale [s] multiplying K_disc,d (default: 0.0)");

    // --- 8C. Literature-Bounded Inter-Block Neural Delays & Pathway Lead-Compensation Strengths ---
    OpenSim_DECLARE_PROPERTY(tau_2a_vn, double,
        "Primary irregular vestibular afferent delay to MVN/LVN [s] (default: 0.0020; human lit: 0.0015-0.0045)");
    OpenSim_DECLARE_PROPERTY(tau_2b_cb, double,
        "Vestibular mossy-fiber afferent delay to cerebellum rFN/Mahony [s] (default: 0.0030; human lit: 0.0020-0.0060)");
    OpenSim_DECLARE_PROPERTY(tau_3b_cun, double,
        "Cuneate/ECN proprioceptive ascending delay to cerebellum [s] (default: 0.0030; human lit: 0.0025-0.0080)");
    OpenSim_DECLARE_PROPERTY(tau_4a_unc, double,
        "Uncinate fasciculus cerebellar rFN-to-VN delay [s] (default: 0.0015; human lit: 0.0010-0.0040)");
    OpenSim_DECLARE_PROPERTY(tau_4b_thal, double,
        "Cerebello-thalamo-cortical delay rFN-to-M1 [s] (default: 0.0130; human lit: 0.0100-0.0180)");
    OpenSim_DECLARE_PROPERTY(tau_5_mvst, double,
        "Medial vestibulospinal tract delay VN-to-cervical cord [s] (default: 0.0025; human lit: 0.0020-0.0120)");
    OpenSim_DECLARE_PROPERTY(tau_spindle_ia, double,
        "Muscle spindle Group Ia afferent delay to spinal cord [s] (default: 0.0010; human lit: 0.0010-0.0080)");
    OpenSim_DECLARE_PROPERTY(tau_spindle_ii, double,
        "Muscle spindle Group II afferent delay to cuneate/spinal cord [s] (default: 0.0025; human lit: 0.0020-0.0150)");
    OpenSim_DECLARE_PROPERTY(tau_7a_alpha, double,
        "Ventral root A-alpha motor axon conduction delay to NMJ [s] (default: 0.0025; human lit: 0.0020-0.0045)");
    OpenSim_DECLARE_PROPERTY(tau_7b_gamma, double,
        "Ventral root A-gamma fusimotor axon conduction delay to spindle [s] (default: 0.0025 legacy; human lit: 0.0040-0.0100)");
    OpenSim_DECLARE_PROPERTY(tau_emd_s, double,
        "Neuromuscular electromechanical delay (NMJ + E-C coupling + slack) added to tau_7a_alpha [s] (default: 0.0; human lit: 0.008-0.022)");
    OpenSim_DECLARE_PROPERTY(alpha_lead_vestib, double,
        "Proper lead-compensation fraction in [0, 1.2] on vestibular afferent tracts 2a/2b (default: 1.0)");
    OpenSim_DECLARE_PROPERTY(alpha_lead_mvst, double,
        "Proper lead-compensation fraction in [0, 1.2] on MVST brainstem-to-cord tract 5 (default: 1.0)");
    OpenSim_DECLARE_PROPERTY(alpha_lead_cb, double,
        "Proper lead-compensation fraction in [0, 1.2] on cerebellar/cuneate/cortical/spinovest tracts (default: 1.0)");
    OpenSim_DECLARE_PROPERTY(alpha_lead_motor, double,
        "Proper lead-compensation fraction in [0, 1.2] on spinal motor excitation & muscle-activation pre-compensation (default: 1.0)");

    // --- 9. Galvanic Vestibular Stimulation (GVS) Peripheral Afferent Model (Kwan 2019 + Allred 2024 + Forbes 2023) ---
    OpenSim_DECLARE_PROPERTY(gvs_reid_pitch_offset_deg, double,
        "Optional Reid's plane nose-up pitch offset relative to skull ISB frame [deg] (default: 0.0 for natural-motion bit-compatibility; ~7.0 for Reid alignment)");
    OpenSim_DECLARE_PROPERTY(gvs_posterior_canal_gain, double,
        "Day et al. (2011) posterior semicircular canal relative GVS sensitivity G_p (default: 1.38)");
    OpenSim_DECLARE_PROPERTY(gvs_human_shunt_scale, double,
        "Macaque-to-human mastoid current shunt calibration factor k_human (~2.5 deg/s/mA peak, ~1.0 deg/s/mA DC bipolar; default: 0.14)");
    OpenSim_DECLARE_PROPERTY(gvs_cathode_asymmetry, double,
        "Forbes et al. (2023) cathodal excitation vs anodal inhibition sensitivity asymmetry alpha in [0, 0.5] (default: 0.12)");
    OpenSim_DECLARE_PROPERTY(gvs_saturation_mA, double,
        "Smooth tanh high-current afferent saturation ceiling I_max [mA] (<=0 disables saturation; default: 5.0)");
    OpenSim_DECLARE_PROPERTY(gvs_adapt_pole_rad_s, double,
        "Allred et al. (2024) sub-0.1 Hz neural GVS adaptation pole p_adp [rad/s] (~4s time constant; <=0 disables adaptation; default: 0.25)");
    OpenSim_DECLARE_PROPERTY(gvs_adapt_zero_rad_s, double,
        "Allred et al. (2024) sub-0.1 Hz neural GVS adaptation zero z_adp [rad/s] (~40% DC plateau at 0.10/0.25; default: 0.10)");
    OpenSim_DECLARE_PROPERTY(gvs_fast_pole_rad_s, double,
        "Explicit-integrator fast pole clamp [rad/s] replacing Kwan's ~2600-2740 rad/s pole while preserving DC/midband gain (default: 1000.0)");
    OpenSim_DECLARE_PROPERTY(gvs_otolith_residual_gain, double,
        "Optional residual interaural utricular specific-force sensitivity [m/s^2 per mA] (default: 0.0 = pure canal GVS)");
    OpenSim_DECLARE_PROPERTY(gvs_waveform_type, std::string,
        "GVS stimulus generator mode: 'step' | 'sine' | 'multisine' | 'table' | 'function' (default: 'step')");
    OpenSim_DECLARE_PROPERTY(gvs_I_left_mA, double,
        "Left mastoid GVS current amplitude/polarity [mA] (+ = cathodal excitation, - = anodal inhibition; default: 0.0)");
    OpenSim_DECLARE_PROPERTY(gvs_I_right_mA, double,
        "Right mastoid GVS current amplitude/polarity [mA] (+ = cathodal excitation, - = anodal inhibition; default: 0.0)");
    OpenSim_DECLARE_PROPERTY(gvs_t_onset, double,
        "GVS stimulus onset time [s] (default: 0.20)");
    OpenSim_DECLARE_PROPERTY(gvs_t_ramp, double,
        "Raised-cosine ramp-on / ramp-off duration [s] (default: 0.10)");
    OpenSim_DECLARE_PROPERTY(gvs_duration, double,
        "GVS plateau/active duration [s] after onset (<=0 holds indefinitely; default: -1.0)");
    OpenSim_DECLARE_PROPERTY(gvs_sine_freq_hz, double,
        "Sinusoidal GVS frequency [Hz] when gvs_waveform_type='sine' (default: 1.0)");
    OpenSim_DECLARE_PROPERTY(gvs_sine_phase_rad, double,
        "Sinusoidal GVS initial phase [rad] when gvs_waveform_type='sine' (default: 0.0)");
    OpenSim_DECLARE_LIST_PROPERTY(gvs_multisine_freqs_hz, double,
        "Component frequencies [Hz] when gvs_waveform_type='multisine'");
    OpenSim_DECLARE_LIST_PROPERTY(gvs_multisine_amps, double,
        "Optional per-component relative weights when gvs_waveform_type='multisine' (empty = uniform 1/sqrt(N))");
    OpenSim_DECLARE_LIST_PROPERTY(gvs_multisine_phases_rad, double,
        "Optional per-component phases [rad] when gvs_waveform_type='multisine' (empty = deterministic Schroeder phases)");
    OpenSim_DECLARE_PROPERTY(gvs_table_file, std::string,
        "Path to .csv or .sto time-series file for gvs_waveform_type='table' (columns: time, I_left_mA, I_right_mA or time, I_mA)");
    OpenSim_DECLARE_OPTIONAL_PROPERTY(gvs_left_function, Function,
        "Optional in-memory OpenSim::Function providing I_left_mA(t)");
    OpenSim_DECLARE_OPTIONAL_PROPERTY(gvs_right_function, Function,
        "Optional in-memory OpenSim::Function providing I_right_mA(t)");
    OpenSim_DECLARE_PROPERTY(gvs_irr_to_reg_norm, double,
        "Irregular-to-regular rotational firing-rate normalization scaling GVS irregular canal injection (default: 0.35)");
    OpenSim_DECLARE_PROPERTY(vor_dimorphic_irr_share, double,
        "Optional dimorphic irregular afferent convergence weight in [0, 0.5] blended into fused_vestibular_omega_head (default: 0.0)");
    OpenSim_DECLARE_PROPERTY(gvs_vs_dump_rate, double,
        "Nodulus/uvula central velocity-storage dump/habituation rate [1/s] active when enable_gvs=true (default: 0.70)");
    OpenSim_DECLARE_PROPERTY(w_prop_mahony, double,
        "Proprioceptive FK Mahony innovation weight (default: 1.0; set 0.0 for blind rotary-chair protocols)");
    OpenSim_DECLARE_PROPERTY(enable_auditory_fusion, bool,
        "Fuse stationary world-speaker auditory orientation anchor into Mahony attitude observer (default: false for 0 ULP parity)");
    OpenSim_DECLARE_PROPERTY(w_auditory_mahony, double,
        "Mahony auditory world-anchor innovation weight (default: 0.45)");
    OpenSim_DECLARE_PROPERTY(auditory_conflict_sigma, double,
        "Bayesian auditory-vestibular conflict scale [rad] down-weighting moving-speaker disagreement (default: 0.30)");

    // --- 9. Unified Lesionable Cerebellar-Brainstem (Anterior Vermis <-> Vestibulospinal VN) Adaptation ---
    OpenSim_DECLARE_PROPERTY(enable_cerebellar_adaptation, bool,
        "Master structural gate enabling Anterior-Vermis-to-VN 4-timescale cerebellar adaptation (default: false; 0 extra states when false)");
    OpenSim_DECLARE_PROPERTY(enable_cerebellar_plasticity, bool,
        "PF->PC LTD/LTP plasticity switch (false freezes cortical learning while preserving learned readout; default: true)");
    OpenSim_DECLARE_PROPERTY(enable_cerebellar_output, bool,
        "Acute anterior vermal Purkinje output gate (false models cortical lesion while preserving consolidated VN weights; default: true)");
    OpenSim_DECLARE_PROPERTY(enable_brainstem_consolidation, bool,
        "Enable slow systems consolidation transferring persistent vermal weights into VN/MVST (default: true)");
    OpenSim_DECLARE_PROPERTY(tau_adapt_eligibility, double,
        "Suvrathan PF->PC 2-stage alpha eligibility peak time [s] matching delayed vestibulospinal error (default: 0.050)");
    OpenSim_DECLARE_PROPERTY(tau_adapt_cortex, double,
        "Fast cerebellar cortical acquisition time constant [s] (default: 15.0)");
    OpenSim_DECLARE_PROPERTY(tau_adapt_consolidation, double,
        "Slow vermis-to-VN brainstem consolidation time constant [s] (default: 90.0)");
    OpenSim_DECLARE_PROPERTY(adapt_weight_limit, double,
        "Symmetric per-synapse weight box saturation [-L, +L] (default: 4.0)");
    OpenSim_DECLARE_PROPERTY(adapt_teaching_gain, double,
        "Climbing-fiber stabilization-error teaching gain multiplier (default: 1.0)");

    HeadNeckNeuralController();

    // --- Coordinate-Free 3D Geometric & Diagnostic Outputs (All Vec3s in Unified Spatial/Anatomical Basis [X, Y, Z]) ---
    OpenSim_DECLARE_OUTPUT(vestibular_omega, SimTK::Vec3, getVestibularAngularVelocity, SimTK::Stage::Velocity);
    OpenSim_DECLARE_OUTPUT(fused_vestibular_omega_head, SimTK::Vec3, getFusedVestibularOmegaHead, SimTK::Stage::Velocity);
    OpenSim_DECLARE_OUTPUT(mahony_rotvec, SimTK::Vec3, getMahonyRotationVector, SimTK::Stage::Velocity);
    OpenSim_DECLARE_OUTPUT(mahony_omega, SimTK::Vec3, getMahonyAngularVelocity, SimTK::Stage::Velocity);
    OpenSim_DECLARE_OUTPUT(est_neck_rotvec, SimTK::Vec3, getEstimatedNeckRotationVector, SimTK::Stage::Velocity);
    OpenSim_DECLARE_OUTPUT(est_neck_omega, SimTK::Vec3, getEstimatedNeckAngularVelocity, SimTK::Stage::Velocity);
    OpenSim_DECLARE_OUTPUT(cuneate_rotvec, SimTK::Vec3, getCuneateRotationVector, SimTK::Stage::Velocity);
    OpenSim_DECLARE_OUTPUT(cuneate_shift_vec, SimTK::Vec3, getCuneateShiftVector, SimTK::Stage::Velocity);
    OpenSim_DECLARE_OUTPUT(obs_pos_vec, SimTK::Vec3, getObserverPositionVector, SimTK::Stage::Velocity);
    OpenSim_DECLARE_OUTPUT(obs_vel_vec, SimTK::Vec3, getObserverVelocityVector, SimTK::Stage::Velocity);

    OpenSim_DECLARE_OUTPUT(dbg_vcr_torque, SimTK::Vec3, getDbgVcrTorque, SimTK::Stage::Dynamics);
    OpenSim_DECLARE_OUTPUT(dbg_vol_torque, SimTK::Vec3, getDbgVolTorque, SimTK::Stage::Dynamics);
    OpenSim_DECLARE_OUTPUT(dbg_ccr_torque, SimTK::Vec3, getDbgCcrTorque, SimTK::Stage::Dynamics);
    OpenSim_DECLARE_OUTPUT(dbg_buckle_torque, SimTK::Vec3, getDbgBuckleTorque, SimTK::Stage::Dynamics);
    OpenSim_DECLARE_OUTPUT(dbg_qp_delivered_3dof, SimTK::Vec3, getDbgQpDelivered3Dof, SimTK::Stage::Dynamics);
    OpenSim_DECLARE_OUTPUT(dbg_oto_luen_head, SimTK::Vec3, getDbgOtoLuenHead, SimTK::Stage::Dynamics);
    OpenSim_DECLARE_OUTPUT(dbg_oto_irr_head, SimTK::Vec3, getDbgOtoIrrHead, SimTK::Stage::Dynamics);
    OpenSim_DECLARE_OUTPUT(dbg_phasic_oto_input, SimTK::Vec3, getDbgPhasicOtoInput, SimTK::Stage::Dynamics);
    OpenSim_DECLARE_OUTPUT(dbg_canal_irr_head, SimTK::Vec3, getDbgCanalIrrHead, SimTK::Stage::Dynamics);
    OpenSim_DECLARE_OUTPUT(dbg_vol_shift_wrench, SimTK::Vec3, getDbgVolShiftWrench, SimTK::Stage::Dynamics);
    OpenSim_DECLARE_OUTPUT(dbg_osc_accel_leak, double, getDbgOscAccelLeak, SimTK::Stage::Dynamics);
    OpenSim_DECLARE_OUTPUT(dbg_w_oto_rw, double, getDbgWOtoRw, SimTK::Stage::Dynamics);
    OpenSim_DECLARE_OUTPUT(dbg_rfn_tilt_env, double, getDbgRfnTiltEnv, SimTK::Stage::Dynamics);
    OpenSim_DECLARE_OUTPUT(dbg_peterka_s_rw, double, getDbgPeterkaSRw, SimTK::Stage::Dynamics);
    OpenSim_DECLARE_OUTPUT(dbg_peterka_vcr_scale, double, getDbgPeterkaVcrScale, SimTK::Stage::Dynamics);
    OpenSim_DECLARE_OUTPUT(dbg_vol_gate, double, getDbgVolGate, SimTK::Stage::Dynamics);
    OpenSim_DECLARE_OUTPUT(dbg_tensor_inertia_diag, SimTK::Vec3, getDbgInertiaDiag, SimTK::Stage::Velocity);
    OpenSim_DECLARE_OUTPUT(dbg_tensor_kgrav_diag, SimTK::Vec3, getDbgKgravDiag, SimTK::Stage::Velocity);
    OpenSim_DECLARE_OUTPUT(dbg_tensor_kdisc_diag, SimTK::Vec3, getDbgKdiscDiag, SimTK::Stage::Velocity);
    OpenSim_DECLARE_OUTPUT(dbg_tensor_gmusc_diag, SimTK::Vec3, getDbgGmuscDiag, SimTK::Stage::Velocity);
    OpenSim_DECLARE_OUTPUT(dbg_premotor_a_frob_err, double, getDbgPremotorAFrobErr, SimTK::Stage::Dynamics);
    OpenSim_DECLARE_OUTPUT(dbg_premotor_p_ortho_err, double, getDbgPremotorPOrthoErr, SimTK::Stage::Dynamics);
    OpenSim_DECLARE_OUTPUT(dbg_premotor_torque_err_rel, double, getDbgPremotorTorqueErrRel, SimTK::Stage::Dynamics);
    OpenSim_DECLARE_OUTPUT(dbg_premotor_relu_min_rate, double, getDbgPremotorReluMinRate, SimTK::Stage::Dynamics);
    OpenSim_DECLARE_OUTPUT(dbg_premotor_relu_overlap, double, getDbgPremotorReluOverlap, SimTK::Stage::Dynamics);
    OpenSim_DECLARE_OUTPUT(dbg_visual_conflict_weight, double, getDbgVisualConflictWeight, SimTK::Stage::Dynamics);
    OpenSim_DECLARE_OUTPUT(dbg_visual_omega_innov_head, SimTK::Vec3, getDbgVisualOmegaInnovHead, SimTK::Stage::Dynamics);
    OpenSim_DECLARE_OUTPUT(dbg_auditory_conflict_weight, double, getDbgAuditoryConflictWeight, SimTK::Stage::Dynamics);
    OpenSim_DECLARE_OUTPUT(dbg_auditory_att_err_head, SimTK::Vec3, getDbgAuditoryAttErrHead, SimTK::Stage::Dynamics);
    OpenSim_DECLARE_OUTPUT(dbg_auditory_locked_anchor_world, SimTK::Vec3, getDbgAuditoryLockedAnchorWorld, SimTK::Stage::Dynamics);
    OpenSim_DECLARE_OUTPUT(dbg_gvs_currents_mA, SimTK::Vec3, getDbgGvsCurrentsMA, SimTK::Stage::Velocity);
    OpenSim_DECLARE_OUTPUT(dbg_gvs_omega_reg_head, SimTK::Vec3, getDbgGvsOmegaRegHead, SimTK::Stage::Velocity);
    OpenSim_DECLARE_OUTPUT(dbg_gvs_omega_irr_head, SimTK::Vec3, getDbgGvsOmegaIrrHead, SimTK::Stage::Velocity);

    // --- 9-Nucleus Port Telemetry Outputs for 1-by-1 NEST Replacement ---
    OpenSim_DECLARE_OUTPUT(port_inc_torque, SimTK::Vec3, getPortIncTorque, SimTK::Stage::Dynamics);
    OpenSim_DECLARE_OUTPUT(port_mvn_lvn_torque, SimTK::Vec3, getPortMvnLvnTorque, SimTK::Stage::Dynamics);
    OpenSim_DECLARE_OUTPUT(port_spinovest_torque, SimTK::Vec3, getPortSpinovestTorque, SimTK::Stage::Dynamics);
    OpenSim_DECLARE_OUTPUT(port_prf_mrf_torque, SimTK::Vec3, getPortPrfMrfTorque, SimTK::Stage::Dynamics);
    OpenSim_DECLARE_OUTPUT(port_bg_ppn_gates, SimTK::Vec3, getPortBgPpnGates, SimTK::Stage::Dynamics);
    OpenSim_DECLARE_OUTPUT(port_sc_target_rotvec, SimTK::Vec3, getPortScTargetRotvec, SimTK::Stage::Dynamics);

    // --- Unified Cerebellar-Brainstem Adaptive Telemetry Outputs ---
    OpenSim_DECLARE_OUTPUT(cb_adapt_w_pc_norm, double, getCbAdaptWPcNorm, SimTK::Stage::Velocity);
    OpenSim_DECLARE_OUTPUT(cb_adapt_w_bs_norm, double, getCbAdaptWBsNorm, SimTK::Stage::Velocity);
    OpenSim_DECLARE_OUTPUT(cb_adapt_pc_out, SimTK::Vec3, getCbAdaptPcOut, SimTK::Stage::Velocity);
    OpenSim_DECLARE_OUTPUT(cb_adapt_bs_out, SimTK::Vec3, getCbAdaptBsOut, SimTK::Stage::Velocity);
    OpenSim_DECLARE_OUTPUT(cb_adapt_total_out, SimTK::Vec3, getCbAdaptTotalOut, SimTK::Stage::Velocity);
    OpenSim_DECLARE_OUTPUT(cb_adapt_cf_err, SimTK::Vec3, getCbAdaptCfErr, SimTK::Stage::Velocity);

    SimTK::Vec3 getVestibularAngularVelocity(const SimTK::State& state) const;
    SimTK::Vec3 getFusedVestibularOmegaHead(const SimTK::State& state) const;
    SimTK::Vec3 getMahonyRotationVector(const SimTK::State& state) const;
    SimTK::Vec3 getMahonyAngularVelocity(const SimTK::State& state) const;
    SimTK::Vec3 getEstimatedNeckRotationVector(const SimTK::State&) const { return estimated_neck_rotvec; }
    SimTK::Vec3 getEstimatedNeckAngularVelocity(const SimTK::State&) const { return estimated_neck_omega; }
    SimTK::Vec3 getCuneateRotationVector(const SimTK::State& state) const;
    SimTK::Vec3 getCuneateShiftVector(const SimTK::State& state) const;
    SimTK::Vec3 getObserverPositionVector(const SimTK::State& state) const;
    SimTK::Vec3 getObserverVelocityVector(const SimTK::State& state) const;

    SimTK::Vec3 getDbgVcrTorque(const SimTK::State&) const { return dbg_last_vcr_torque; }
    SimTK::Vec3 getDbgVolTorque(const SimTK::State& state) const;
    SimTK::Vec3 getDbgCcrTorque(const SimTK::State&) const { return dbg_last_ccr_torque; }
    SimTK::Vec3 getDbgBuckleTorque(const SimTK::State&) const { return dbg_last_buckle_torque; }
    SimTK::Vec3 getDbgQpDelivered3Dof(const SimTK::State&) const { return dbg_last_qp_delivered_3dof; }
    SimTK::Vec3 getDbgOtoLuenHead(const SimTK::State&) const { return dbg_last_oto_luen_head; }
    SimTK::Vec3 getDbgOtoIrrHead(const SimTK::State&) const { return dbg_last_oto_irr_head; }
    SimTK::Vec3 getDbgPhasicOtoInput(const SimTK::State&) const { return dbg_last_phasic_oto_input; }
    SimTK::Vec3 getDbgCanalIrrHead(const SimTK::State&) const { return dbg_last_canal_irr_head; }
    SimTK::Vec3 getDbgVolShiftWrench(const SimTK::State&) const { return dbg_last_vol_shift_wrench; }
    double getDbgOscAccelLeak(const SimTK::State&) const { return dbg_last_osc_accel_leak; }
    double getDbgWOtoRw(const SimTK::State&) const { return dbg_last_w_oto_rw; }
    double getDbgRfnTiltEnv(const SimTK::State&) const { return dbg_last_rfn_tilt_env; }
    double getDbgPeterkaSRw(const SimTK::State&) const { return dbg_last_peterka_s_rw; }
    double getDbgPeterkaVcrScale(const SimTK::State&) const { return dbg_last_peterka_vcr_scale; }
    double getDbgVolGate(const SimTK::State&) const { return dbg_last_vol_gate; }
    SimTK::Vec3 getDbgInertiaDiag(const SimTK::State&) const { return SimTK::Vec3(tensor_I3(0,0), tensor_I3(1,1), tensor_I3(2,2)); }
    SimTK::Vec3 getDbgKgravDiag(const SimTK::State&) const { return SimTK::Vec3(tensor_Kg3(0,0), tensor_Kg3(1,1), tensor_Kg3(2,2)); }
    SimTK::Vec3 getDbgKdiscDiag(const SimTK::State&) const { return SimTK::Vec3(tensor_Kdisc3(0,0), tensor_Kdisc3(1,1), tensor_Kdisc3(2,2)); }
    SimTK::Vec3 getDbgGmuscDiag(const SimTK::State&) const { return SimTK::Vec3(tensor_Gmu3(0,0), tensor_Gmu3(1,1), tensor_Gmu3(2,2)); }
    double getDbgPremotorAFrobErr(const SimTK::State&) const { return dbg_last_premotor_a_frob_err; }
    double getDbgPremotorPOrthoErr(const SimTK::State&) const { return dbg_last_premotor_p_ortho_err; }
    double getDbgPremotorTorqueErrRel(const SimTK::State&) const { return dbg_last_premotor_torque_err_rel; }
    double getDbgPremotorReluMinRate(const SimTK::State&) const { return dbg_last_premotor_relu_min_rate; }
    double getDbgPremotorReluOverlap(const SimTK::State&) const { return dbg_last_premotor_relu_overlap; }
    double getDbgVisualConflictWeight(const SimTK::State&) const { return dbg_last_visual_conflict_weight; }
    SimTK::Vec3 getDbgVisualOmegaInnovHead(const SimTK::State&) const { return dbg_last_visual_omega_innov_H; }
    double getDbgAuditoryConflictWeight(const SimTK::State&) const { return dbg_last_auditory_conflict_weight; }
    SimTK::Vec3 getDbgAuditoryAttErrHead(const SimTK::State&) const { return dbg_last_auditory_att_err_H; }
    SimTK::Vec3 getDbgAuditoryLockedAnchorWorld(const SimTK::State&) const { return aud_anchor_W_locked; }
    SimTK::Vec3 getDbgGvsCurrentsMA(const SimTK::State& state) const;
    SimTK::Vec3 getDbgGvsOmegaRegHead(const SimTK::State& state) const;
    SimTK::Vec3 getDbgGvsOmegaIrrHead(const SimTK::State& state) const;
    SimTK::Vec3 getPortIncTorque(const SimTK::State&) const { return port_inc_last_torque; }
    SimTK::Vec3 getPortMvnLvnTorque(const SimTK::State&) const { return port_mvn_lvn_last_torque; }
    SimTK::Vec3 getPortSpinovestTorque(const SimTK::State&) const { return port_spinovest_last_torque; }
    SimTK::Vec3 getPortPrfMrfTorque(const SimTK::State&) const { return port_prf_mrf_last_torque; }
    SimTK::Vec3 getPortBgPpnGates(const SimTK::State&) const { return port_bg_ppn_last_gates; }
    SimTK::Vec3 getPortScTargetRotvec(const SimTK::State&) const { return port_sc_last_target_rotvec; }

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

    struct CanalFilterParameters {
        double denominator_constant_a0;
        double denominator_linear_a1;
        double numerator_zero_b1;
        double state_space_output_c0;
        double state_space_output_c1;
        double direct_feedthrough_d;
    };
    CanalFilterParameters canal_filter_parameters[2];

    struct HistoryRecord {
        bool valid = false;
        SimTK::Vec3 est_head_rotvec_4b{0.0};                  // Branch 3->4 (13.0 ms): lead-compensated Mahony log(R_A^W)
        SimTK::Vec3 est_head_rotvec_4a{0.0};                  // Branch 3->2B (1.5 ms): lead-compensated Mahony log(R_A^W)
        SimTK::Vec3 canal_irr_omega_2a{0.0};                  // Branch 2A (2.0 ms): irregular canal omega in frame A
        SimTK::Vec3 canal_alpha_2a{0.0};                      // Branch 2A (2.0 ms): band-limited canal angular accel in frame A
        SimTK::Vec3 canal_luen_omega_2b{0.0};                 // Branch 2B (3.0 ms): regular canal Luenberger omega in skull H
        SimTK::Vec3 oto_irr_force_2a{0.0};                    // Branch 2A (2.0 ms): irregular otolith specific force in skull H
        SimTK::Vec3 oto_luen_force_2b{0.0};                   // Branch 2B (3.0 ms): regular Luenberger specific force in skull H
        SimTK::Mat33 estimated_rotation_head_to_world{1.0};   // Observer R_hat_H^W
        SimTK::Mat33 trunk_rotation_world{1.0};               // Trunk R_T^W
        SimTK::Vec3 trunk_omega_world{0.0};                   // Trunk spatial angular velocity
        SimTK::Vec3 head_linear_velocity{0.0};                // Skull spatial linear velocity in ground
        SimTK::Vec3 est_neck_rotvec_1a3{0.0};                 // Branch 1A->3 (3.0 ms): decoded neck rotation vector J_omega * q_hat
        SimTK::Vec3 est_neck_omega_1a3{0.0};                  // Branch 1A->3 (3.0 ms): decoded neck angular velocity
        SimTK::Vec3 mahony_omega_4b{0.0};                     // Branch 3->4 (13.0 ms): fused angular velocity in frame A
        SimTK::Vec3 est_lin_vel{0.0};                         // SE2(3) linear velocity in ground
        SimTK::Vec3 est_lin_pos{0.0};                         // SE2(3) linear position in ground
        SimTK::Vec3 cuneate_shift_3b{0.0};                    // Branch 3->4 (13.0 ms): decoded horizontal station shift [m]
        SimTK::Vec3 cuneate_shift_vel_3b{0.0};                // Branch 3->4 (13.0 ms): decoded horizontal station shift speed [m/s]
        SimTK::Vec3 cortical_vol_torque{0.0};                 // Branch 1C (14.5 ms): cortical 3D wrench in frame A
        std::vector<double> cortical_vol_null_wrench;         // Branch 1C (14.5 ms): d-DOF nullspace translation wrench
        SimTK::Vec3 traj_rot_1a{0.0};                         // Branch 1A (9.0 ms): planned rotation vector in so(3)
        SimTK::Vec3 traj_vel_1b{0.0};                         // Branch 1B (10.0 ms): planned angular velocity in so(3)
        SimTK::Vec3 traj_acc_1b{0.0};                         // Branch 1B (10.0 ms): planned angular acceleration in so(3)
        SimTK::Vec3 traj_trans_acc_1b{0.0};                   // Branch 1B (10.0 ms): planned station linear accel [m/s^2]
        SimTK::Vec3 eff_tonic_tilt_3a{0.0};                   // Branch 3->2B (1.5 ms): cerebellar tonic tilt efference in so(3)
        SimTK::Vec3 eff_canal_vel_3a{0.0};                    // Branch 3->2B (1.5 ms): cerebellar canal vel efference in so(3)
        SimTK::Vec3 eff_phasic_eta_3a{0.0};                   // Branch 3->2B (1.5 ms): cerebellar phasic specific-force efference in H
        SimTK::Vec3 traj_rot_1c{0.0};                         // Branch 1C (14.5 ms): planned rotation vector at spinal cord
        SimTK::Vec3 traj_vel_1c{0.0};                         // Branch 1C (14.5 ms): planned angular velocity at spinal cord
        std::vector<double> traj_q_null_1c;                   // Branch 1C (14.5 ms): planned d-DOF nullspace S-bend q_null*
        std::vector<double> traj_qd_null_1c;                  // Branch 1C (14.5 ms): planned d-DOF nullspace S-bend qd_null*
        SimTK::Vec3 brainstem_vcr_torque{0.0};                // Path 5 (2.5 ms MVST): brainstem 3D VCR wrench in frame A
        SimTK::Vec3 spinovest_xi_low{0.0};                    // Spinovestibular (C5-T1): delayed lower-cervical attitude deflection
        SimTK::Vec3 spinovest_om_low{0.0};                    // Spinovestibular (C5-T1): delayed lower-cervical angular velocity
        std::vector<double> raw_spindle_ia_rate;
        std::vector<double> raw_spindle_ii_rate;
        std::vector<double> spinal_ccr_drive;
        std::vector<double> spinal_motor_excitations;
        std::vector<double> spinal_alpha_excitations;
        std::vector<double> spinal_gamma_dyn_commands;
        std::vector<double> spinal_gamma_stat_commands;
        std::vector<double> expected_normalized_fiber_lengths;
        std::vector<double> expected_normalized_fiber_velocities;
        std::vector<double> raw_gto_ib_rate;
        std::vector<double> planned_voluntary_alpha;
        SimTK::Vec4 raw_lig_pac{0.0};
        SimTK::Vec4 raw_lig_golgi{0.0};
        double voluntary_activity_gate = 0.0;
    };

    struct DelayedData {
        HistoryRecord record;
        SimTK::Vec3 linear_acceleration{0.0};
    };

    mutable std::deque<std::pair<double, HistoryRecord>> history;
    mutable std::vector<HistoryRecord> history_pool;
    DelayedData getDelayedData(double current_time, double delay_duration, bool interpolate_vectors = false, bool need_lin_acc = false) const;
    bool sampleDelayedVector(
        double current_time,
        double delay_duration,
        const std::vector<double> HistoryRecord::* field,
        double* out_buf,
        int expected_size) const;

    // --- Intrinsic Discovered Neck Manifold (d generalized coordinates, M active muscles) & Physical (0,2) Tensors ---
    mutable int num_neck_dofs = 0;
    mutable std::vector<const Coordinate*> neck_coords;
    mutable std::vector<double> neck_q0;
    mutable std::vector<double> neck_qmin;
    mutable std::vector<double> neck_qmax;
    mutable std::vector<double> neck_dipole_sign;             // +1 upper cervical, -1 lower cervical (purely from joint station height)

    mutable SimTK::Matrix J_omega_d;                          // 3 x d angular Jacobian mapping qdot -> omega_neck in frame A
    mutable SimTK::Matrix J_omega_low_d;                      // 3 x d lower-cervical (dipole_sign < 0) Jacobian for Spinovestibular tract
    mutable SimTK::Matrix J_omega_pinv;                       // d x 3 kinematic right pseudoinverse J_w^T * (J_w * J_w^T)^-1
    mutable SimTK::Matrix J_c1_d;                             // 3 x d linear Jacobian of skull origin relative to trunk
    mutable SimTK::Matrix J_com_d;                            // 3 x d linear Jacobian of skull COM relative to trunk
    mutable SimTK::Matrix P_comp_d;                           // d x 3 compliant-equilibrium chain distribution (J_w * P_comp = I_3)
    mutable SimTK::Matrix Pi_null_d;                          // d x d compliant nullspace projector I_d - P_comp * J_w
    mutable SimTK::Matrix Pi_null_wrench_d;                   // d x d zero-net-attitude wrench projector I_d - J_w^T * P_comp^T
    mutable SimTK::Matrix N_dyn_wrench_d;                     // d x d Khatib dynamically-consistent nullspace wrench projector I_d - J_w^T * Lambda_w * J_w * M_d^-1

    mutable SimTK::Matrix M_neck_d;                           // d x d constrained Riemannian mass-inertia tensor
    mutable SimTK::Matrix M_neck_inv_d;                       // d x d inverse inertia tensor M_d^-1
    mutable SimTK::Matrix Kg_neck_d;                          // d x d gravitational destabilizing Hessian -nabla^2 V_g
    mutable SimTK::Matrix Kdisc_neck_d;                       // d x d passive osteoligamentous stiffness tensor
    mutable SimTK::Matrix Ddisc_neck_d;                       // d x d passive osteoligamentous damping tensor
    mutable SimTK::Matrix Gmu_neck_d;                         // d x d muscle structural capacity tensor J_l * F_max * J_l^T

    mutable std::vector<std::string> cached_body_names;
    mutable std::vector<SimTK::Vec3> cached_body_com_loc;
    mutable std::vector<SimTK::Mat33> cached_body_R0_W;
    mutable SimTK::Mat33 cached_R_A0_W{1.0};
    mutable std::vector<std::vector<SimTK::Vec3>> cached_body_v_cols;
    mutable std::vector<std::vector<SimTK::Vec3>> cached_body_w_cols;

    mutable SimTK::Mat33 tensor_I3{1.0};                      // 3 x 3 kinetic metric I_3 on so(3)*
    mutable SimTK::Mat33 tensor_Kg3{0.0};                     // 3 x 3 PSD gravitational Hessian K_g,3 on so(3)*
    mutable SimTK::Mat33 tensor_Kdisc3{1.0};                  // 3 x 3 osteoligamentous stiffness K_disc,3 on so(3)*
    mutable SimTK::Mat33 tensor_Gmu3{1.0};                    // 3 x 3 muscle capacity tensor G_mu,3 on so(3)*
    mutable SimTK::Mat33 tensor_Omega_sq{0.0};                // 3 x 3 graviceptive squared frequency I_3^-1 * K_g,3
    mutable SimTK::Mat33 tensor_Omega_musc_sq{0.0};           // 3 x 3 muscle-capacity rate operator I_3^-1 * G_mu,3
    mutable SimTK::Mat33 tensor_I3_horiz{0.0};                // 3 x 3 horizontal graviceptive inertia Pi_H * I_3 * Pi_H
    mutable SimTK::Mat33 tensor_Gmu_horiz{0.0};               // 3 x 3 horizontal graviceptive restriction Pi_H * G_mu,3 * Pi_H
    mutable SimTK::Mat33 tensor_Gmu_off{0.0};                 // 3 x 3 directed oblique muscle coupling Pi_g * G_mu,3^raw * Pi_H
    mutable SimTK::Mat33 tensor_Gmu_schur{0.0};               // 3 x 3 horizontal Schur-complement oblique stiffness G_Hg * G_gg^+ * G_gH

    mutable SimTK::Matrix moment_arm_q0;                      // d x M baseline muscle moment arms
    mutable std::vector<SimTK::Matrix> moment_arm_d1;         // d elements of (d x M) 1st-order Taylor slopes
    mutable std::vector<SimTK::Matrix> moment_arm_d2;         // d elements of (d x M) 2nd-order Taylor curvatures
    mutable std::vector<double> flat_ma_q0;                   // Contiguous M*d baseline moment arms [m*d + r]
    mutable std::vector<double> flat_ma_d1;                   // Contiguous M*d*d Taylor 1st-order slopes [(m*d + r)*d + k]
    mutable std::vector<double> flat_ma_d2;                   // Contiguous M*d*d Taylor 2nd-order curvatures [(m*d + r)*d + k]
    mutable std::vector<double> flat_J_curr;                  // Contiguous M*d evaluated moment arms [m*d + r]
    mutable SimTK::Matrix scratch_J_curr;                     // Preallocated d x M matrix for periodic SVD/decoder refresh
    mutable std::vector<double> scratch_A_qp;                 // Preallocated M*d capacity-weighted moment arms for QP
    mutable std::vector<double> cached_A0_premotor;           // Fixed rest M*d capacity-weighted moment arms for Static-Weight E/I Rate-RNN
    mutable std::vector<double> cached_P0_premotor;           // Fixed rest d*d Gramian inverse (A0*A0^T + rho*I)^-1 for Premotor Rate-RNN
    static constexpr int NUM_GF_PROTOS = 26;                  // 6 cardinal axes + 12 edge diagonals + 8 octant corners on S^2
    mutable SimTK::Vec3 gf_unit_dirs[NUM_GF_PROTOS];
    mutable double gf_thetas[NUM_GF_PROTOS] = {0.0};
    mutable bool gf_initialized = false;
    mutable bool is_calibrating_baseline = false;
    mutable SimTK::Vec3 gf_xi_true_dir[NUM_GF_PROTOS];
    mutable double gf_theta_mid[NUM_GF_PROTOS] = {0.0};
    mutable double gf_theta_hi[NUM_GF_PROTOS] = {0.0};
    mutable SimTK::Vec3 gf_tau_eq3_mid[NUM_GF_PROTOS];
    mutable SimTK::Vec3 gf_tau_eq3_hi[NUM_GF_PROTOS];
    mutable std::vector<double> gf_w_eq_null_mid[NUM_GF_PROTOS];
    mutable std::vector<double> gf_w_eq_null_hi[NUM_GF_PROTOS];
    mutable std::vector<double> gf_A[NUM_GF_PROTOS];
    mutable std::vector<double> gf_P[NUM_GF_PROTOS];
    mutable SimTK::Matrix W_chain_inv_d;                        // d x d inverse of (Kdisc + eps_musc_metric * Gmu)
    mutable std::vector<double> gf_J_omega[NUM_GF_PROTOS];      // 3*d geometric Jacobian J_omega(q_k) in trunk frame
    mutable std::vector<double> gf_Pi_null[NUM_GF_PROTOS];      // d*d kinematic nullspace projector Pi_null(q_k)
    mutable std::vector<double> gf_N_dyn[NUM_GF_PROTOS];        // d*d Khatib dynamic nullspace projector N_dyn(q_k)
    mutable std::vector<double> gf_dq[NUM_GF_PROTOS];           // d compliant prototype displacement dq_k
    mutable std::vector<double> scratch_A_gf;
    mutable std::vector<double> scratch_P_gf;
    mutable std::vector<double> cached_D0_kin;
    mutable std::vector<double> gf_D_kin[NUM_GF_PROTOS];
    mutable std::vector<double> scratch_D_kin_gf;
    mutable SimTK::Vector scratch_m_ctrl;                     // Preallocated muscle control vector for addInControls
    mutable SimTK::Matrix exact_moment_arm_cache;             // d x M exact OpenSim moment arms cached at large angles
    mutable double last_exact_jacobian_time = -1.0;
    mutable std::vector<double> last_exact_q;

    mutable SimTK::Matrix proprioceptive_decoder_d;           // d x M kinematic pseudoinverse -(J_l * J_l^T)^-1 * J_l
    mutable SimTK::Matrix synergy_proj_V;                     // M x r orthonormal Tucker/SVD fiber synergy basis (P_syn = V * V^T)
    mutable std::vector<double> ccr_hemispheric_weights;      // M GL(d)-invariant agonist/antagonist ray capacity weights

    mutable SimTK::Vector estimated_neck_q;                   // Decoded d-DOF neck displacement q - q0
    mutable SimTK::Vector estimated_neck_qd;                  // Decoded d-DOF neck speed qdot
    mutable SimTK::Vector cuneate_neck_q;                     // Tendon-compensated static II d-DOF neck posture
    mutable SimTK::Vec3 estimated_neck_rotvec{0.0};           // J_omega_d * estimated_neck_q in so(3)
    mutable SimTK::Vec3 estimated_neck_omega{0.0};            // J_omega_d * estimated_neck_qd in so(3)
    mutable SimTK::Vec3 cuneate_posture_rotvec{0.0};          // J_omega_d * cuneate_neck_q in so(3)
    mutable SimTK::Vec3 cuneate_posture_shift_m{0.0};         // J_sta * cuneate_neck_q in R^3 [m]
    mutable SimTK::Vec3 mahony_omega_cached{0.0};             // Cached fused angular velocity in frame A

    mutable const Body* cached_skull = nullptr;
    mutable const Body* cached_trunk = nullptr;
    mutable SimTK::Rotation baseline_R_head_to_world;
    mutable SimTK::Rotation baseline_R_trunk_to_world;
    mutable SimTK::Rotation baseline_R_head_to_trunk;         // Constant anatomical resting offset R_H0^T
    mutable SimTK::Vec3 cached_cyclopean_orbit_H{0.077, 0.051, 0.0};

    // Dynamically discovered Stage::Velocity visual/oculomotor outputs from FixationController (zero link dependency)
    mutable const OpenSim::Output<SimTK::Vec3>* fix_conj_rot_out = nullptr;
    mutable const OpenSim::Output<SimTK::Vec3>* fix_conj_omega_out = nullptr;
    mutable const OpenSim::Output<SimTK::Vec3>* fix_ret_slip_out = nullptr;
    mutable const OpenSim::Output<SimTK::Vec3>* fix_fov_err_out = nullptr;
    mutable const OpenSim::Output<SimTK::Vec3>* fix_vis_up_out = nullptr;
    mutable const OpenSim::Output<double>* fix_inv_depth_out = nullptr;
    mutable const OpenSim::Output<double>* fix_sacc_gate_out = nullptr;
    mutable const OpenSim::Output<double>* fix_eyes_gate_out = nullptr;
    // Dynamically discovered Stage::Velocity outputs from BinauralAuditorySensor (zero link dependency)
    mutable const OpenSim::Output<SimTK::Vec3>* aud_dir_head_out = nullptr;
    mutable const OpenSim::Output<SimTK::Vec3>* aud_anchor_world_out = nullptr;
    mutable const OpenSim::Output<double>* aud_certainty_out = nullptr;
    mutable bool aud_anchor_locked = false;
    mutable SimTK::Vec3 aud_anchor_W_locked{1.0, 0.0, 0.0};
    mutable const StateVariable* state_variable_synergy_xi[3] = {nullptr};

    void updateDecoderAndSynergies(const SimTK::Matrix& J_curr) const;
    void evaluateMomentArmMatrix(const SimTK::State& state, double& out_w_exact) const;
    void solveNullspaceShiftIK(
        double w_trans,
        double shift_gate,
        double station_blend,
        const SimTK::Vec3& xi_ref,
        const SimTK::Vec3& omega_ref,
        const SimTK::Vec3& alpha_ref,
        const SimTK::Vec3& p_ref_m,
        const SimTK::Vec3& v_ref_m,
        const SimTK::Vec3& a_ref_m,
        std::vector<double>& out_q_null,
        std::vector<double>& out_qd_null,
        std::vector<double>& out_qdd_null,
        double& out_gamma_ik) const;
    void solveActiveSetAttitudeIK(
        const SimTK::Vec3& xi_in,
        std::vector<double>& out_dq_rom_null,
        std::vector<double>& out_dq_star,
        SimTK::Vec3& out_lam3_rom) const;
    void evalPoseNullspaceFromGF(
        const SimTK::State& state,
        int d_cap,
        double* out_J_om,
        double* out_Pi_null,
        double* out_N_dyn,
        double& out_w0_gf) const;
    void evalKinematicDecoderFromGF(
        const SimTK::State& state,
        int d_cap,
        int M_cap,
        double* out_D_kin) const;

    // --- Muscle, Spindle, GTO, Renshaw, Ligament & State Caches ---
    mutable std::vector<int> active_muscle_indices;
    mutable std::vector<int> inactive_muscle_indices;
    mutable std::vector<const StateVariable*> inactive_muscle_svs;
    mutable std::vector<std::string> muscle_names;
    mutable std::vector<const StateVariable*> state_variable_cervico_collic;
    mutable std::vector<const StateVariable*> state_variable_cervico_collic_vel;
    mutable std::vector<const StateVariable*> state_variable_spindle_length_change;
    mutable std::vector<const StateVariable*> state_variable_spindle_velocity;
    mutable std::vector<const StateVariable*> state_variable_spindle_dynamic_fusimotor;
    mutable std::vector<const StateVariable*> state_variable_spindle_static_fusimotor;

    mutable const StateVariable* state_variable_semicircular_canal[6][2][2] = {{{nullptr}}};
    mutable const StateVariable* state_variable_traj_rot[3] = {nullptr};
    mutable const StateVariable* state_variable_traj_vel[3] = {nullptr};
    mutable const StateVariable* state_variable_traj_acc[3] = {nullptr};
    mutable const StateVariable* state_variable_traj_pos[3] = {nullptr};
    mutable const StateVariable* state_variable_traj_tvel[3] = {nullptr};
    mutable const StateVariable* state_variable_traj_tacc[3] = {nullptr};
    mutable const StateVariable* state_variable_rot_err_int[3] = {nullptr};
    mutable const StateVariable* state_variable_shift_err_int[3] = {nullptr};
    mutable const StateVariable* state_variable_vol_filt_pos[3] = {nullptr};
    mutable const StateVariable* state_variable_vol_filt_vel[3] = {nullptr};
    mutable const StateVariable* state_variable_vol_shift_filt_pos[3] = {nullptr};
    mutable const StateVariable* state_variable_vol_shift_filt_vel[3] = {nullptr};

    mutable const StateVariable* state_variable_luen_omega[3] = {nullptr};
    mutable const StateVariable* state_variable_vs_omega[3] = {nullptr};
    mutable const StateVariable* state_variable_highg_acc_env = nullptr;
    mutable const StateVariable* state_variable_oto_reweight_env = nullptr;
    mutable const StateVariable* state_variable_oto_vel_track[3] = {nullptr};
    mutable const StateVariable* state_variable_rfn_tilt_env = nullptr;
    mutable const StateVariable* state_variable_rfn_lin_env  = nullptr;
    mutable const StateVariable* state_variable_rfn_tilt_vec[3] = {nullptr};
    mutable const StateVariable* state_variable_drive_cov[7] = {nullptr};
    mutable const StateVariable* state_variable_cuneate_rot[3] = {nullptr};
    mutable const StateVariable* state_variable_bkl_null[32] = {nullptr};
    mutable const StateVariable* state_variable_cuneate_q[32] = {nullptr};
    mutable const StateVariable* state_variable_premotor_pos[32] = {nullptr};
    mutable const StateVariable* state_variable_premotor_neg[32] = {nullptr};
    mutable double premotor_err_curr[32] = {0.0};
    mutable const StateVariable* state_variable_gf_rate[NUM_GF_PROTOS] = {nullptr};
    mutable const StateVariable* state_variable_cuneate_shift[3] = {nullptr};
    mutable const StateVariable* state_variable_obs_pos_wash[3] = {nullptr};
    mutable const StateVariable* state_variable_obs_vel_wash[3] = {nullptr};

    mutable const StateVariable* state_variable_regular_otolith_adapt[3] = {nullptr};
    mutable const StateVariable* state_variable_regular_otolith[3] = {nullptr};
    mutable const StateVariable* state_variable_irregular_otolith_adapt[3] = {nullptr};
    mutable const StateVariable* state_variable_irregular_otolith[3] = {nullptr};
    mutable const StateVariable* state_variable_luenberger_otolith[3] = {nullptr};
    mutable const StateVariable* state_variable_luenberger_otolith_adapt[3] = {nullptr};

    mutable const StateVariable* state_variable_observer_quaternion[4] = {nullptr};
    mutable const StateVariable* state_variable_observer_velocity[3] = {nullptr};
    mutable const StateVariable* state_variable_observer_position[3] = {nullptr};

    mutable const StateVariable* state_variable_tonic_state[3] = {nullptr};
    mutable const StateVariable* state_variable_tonic_vel[3] = {nullptr};
    mutable const StateVariable* state_variable_tonic_int[3] = {nullptr};
    mutable const StateVariable* state_variable_tonic_sg[3] = {nullptr};
    mutable const StateVariable* state_variable_oto_sg1[3] = {nullptr};
    mutable const StateVariable* state_variable_oto_sg2[3] = {nullptr};
    mutable const StateVariable* state_variable_oto_sg3[3] = {nullptr};
    mutable const StateVariable* state_variable_canal_state[3] = {nullptr};
    mutable const StateVariable* state_variable_canal_vel[3] = {nullptr};
    mutable const StateVariable* state_variable_phasic_state[3] = {nullptr};
    mutable const StateVariable* state_variable_phasic_vel[3] = {nullptr};
    mutable const StateVariable* state_variable_cb_grav_adapt[3] = {nullptr};
    mutable const StateVariable* state_variable_spinovest_vel[3] = {nullptr};
    mutable const StateVariable* state_variable_rfn_ccr_f0[3] = {nullptr};
    mutable const StateVariable* state_variable_rfn_ccr_f1[3] = {nullptr};
    mutable const StateVariable* state_variable_rfn_tr_xi[3] = {nullptr};
    mutable const StateVariable* state_variable_rfn_tr_om[3] = {nullptr};
    mutable const StateVariable* state_variable_retic_tone = nullptr;

    mutable const StateVariable* state_variable_gvs_adp[2] = {nullptr, nullptr};
    mutable const StateVariable* state_variable_gvs_reg[2][2] = {{nullptr, nullptr}, {nullptr, nullptr}};
    mutable const StateVariable* state_variable_gvs_irr[2][2] = {{nullptr, nullptr}, {nullptr, nullptr}};

    struct GvsTableCache {
        std::string loaded_path;
        bool valid = false;
        bool two_channel = false;
        std::vector<double> t;
        std::vector<double> i_left;
        std::vector<double> i_right;
    };
    mutable GvsTableCache gvs_table_cache;

    mutable SimTK::Mat33 right_canal_projection_matrix;
    mutable SimTK::Mat33 left_canal_projection_matrix;
    mutable SimTK::Mat33 right_canal_inverse_matrix;
    mutable SimTK::Mat33 left_canal_inverse_matrix;

    void rebuildCanalProjectionMatrices() const;
    void evaluateGvsRawCurrents(double t, double& out_I_left_mA, double& out_I_right_mA) const;
    double shapeGvsEarCurrent(double I_raw_mA) const;
    void evaluateGvsEarOutputs(const SimTK::State& state, int ear, double I_tilde_mA, double& out_y_reg_spks, double& out_y_irr_spks,
                               double* d_adp = nullptr, double* d_reg_s1 = nullptr, double* d_reg_s2 = nullptr,
                               double* d_irr_s1 = nullptr, double* d_irr_s2 = nullptr) const;
    void evaluateBilateralCanalAfferents(const SimTK::State& state, double reg_out[6], double irr_out[6],
                                         bool compute_irregular, bool use_snoise, double noise_time, double s_scale,
                                         bool set_canal_derivatives = false) const;

    mutable std::vector<const OpenSim::Output<double>*> cached_primary_afferent_outputs;
    mutable std::vector<const OpenSim::Output<double>*> cached_secondary_afferent_outputs;
    mutable std::vector<const OpenSim::Output<double>*> cached_tendon_afferent_outputs;
    mutable std::vector<double> cached_fiber_length_scales;
    mutable std::vector<double> cached_primary_afferent_velocity_scales;
    mutable std::vector<double> cached_maximum_isometric_forces;
    mutable std::vector<double> cached_minimum_excitations;
    mutable std::vector<double> cached_optimal_fiber_lengths;
    mutable std::vector<double> cached_tendon_slack_lengths;
    mutable std::vector<double> cached_cosine_pennation_angles;
    mutable std::vector<double> cached_tau_act;
    mutable std::vector<double> cached_tau_deact;
    mutable std::vector<double> cached_slow_twitch_frac;
    mutable std::vector<double> baseline_normalized_fiber_lengths;
    mutable std::vector<double> baseline_reference_ia_rates;
    mutable std::vector<double> baseline_reference_ii_rates;
    mutable std::vector<double> baseline_muscle_activations;
    mutable std::vector<double> baseline_primary_afferent_rates;
    mutable std::vector<double> baseline_secondary_afferent_rates;
    mutable std::vector<double> baseline_tendon_afferent_rates;
    mutable std::vector<const StateVariable*> state_variable_gto_ib;
    mutable std::vector<const StateVariable*> state_variable_renshaw;
    mutable std::vector<const StateVariable*> state_variable_eff_act;
    mutable const StateVariable* state_variable_lig_reflex[4] = {nullptr};

    struct LigamentCacheEntry {
        const OpenSim::Output<double>* strain_out = nullptr;
        const OpenSim::Output<double>* rate_out = nullptr;
        double toe_strain = 1.15;
        int cluster = 0;
        SimTK::Vector strain_grad_d;                          // d-DOF geometric strain gradient d(strain)/dq at q0
    };
    mutable std::vector<LigamentCacheEntry> cached_ligaments;
    mutable SimTK::Matrix lig_to_muscle_weights;              // M x 4 coordinate-free protective recruitment matrix

    mutable std::vector<double> last_alpha_motor_excitations;
    mutable std::vector<double> last_voluntary_alpha_excitations;
    mutable SimTK::Vec3 last_qp_torque_deficit{0.0};
    mutable double last_qp_max_u = 0.0;

    mutable SimTK::Vec3 dbg_last_vcr_torque{0.0};
    mutable SimTK::Vec3 dbg_last_vol_torque{0.0};
    mutable SimTK::Vec3 dbg_last_ccr_torque{0.0};
    mutable SimTK::Vec3 dbg_last_buckle_torque{0.0};
    mutable SimTK::Vec3 dbg_last_qp_delivered_3dof{0.0};
    mutable SimTK::Vec3 dbg_last_oto_luen_head{0.0};
    mutable SimTK::Vec3 dbg_last_oto_irr_head{0.0};
    mutable SimTK::Vec3 dbg_last_phasic_oto_input{0.0};
    mutable SimTK::Vec3 dbg_last_canal_irr_head{0.0};
    mutable SimTK::Vec3 dbg_last_vol_shift_wrench{0.0};
    mutable double dbg_last_osc_accel_leak = 0.0;
    mutable double dbg_last_w_oto_rw = 1.0;
    mutable double dbg_last_rfn_tilt_env = 0.0;
    mutable double dbg_last_peterka_s_rw = 0.0;
    mutable double dbg_last_peterka_vcr_scale = 1.0;
    mutable double dbg_last_vol_gate = 0.0;
    mutable double dbg_last_premotor_a_frob_err = 0.0;
    mutable double dbg_last_premotor_p_ortho_err = 0.0;
    mutable double dbg_last_premotor_torque_err_rel = 0.0;
    mutable double dbg_last_premotor_relu_min_rate = 0.0;
    mutable double dbg_last_premotor_relu_overlap = 0.0;
    mutable double dbg_last_visual_conflict_weight = 0.0;
    mutable SimTK::Vec3 dbg_last_visual_omega_innov_H{0.0};
    mutable double dbg_last_auditory_conflict_weight = 0.0;
    mutable SimTK::Vec3 dbg_last_auditory_att_err_H{0.0};
    mutable NucleiPorts::InferiorColliculusAuditoryPort port_ic_auditory_state;

    // 9-Nucleus Explicit Port Buffers & NEST Telemetry Snapshots
    mutable NucleiPorts::SpinovestibularC5T1Port    port_spinovest_state;
    mutable NucleiPorts::CerebellarRfnEcnPort       port_cb_rfn_state;
    mutable NucleiPorts::InterstitialNucleusCajalPort port_inc_state;
    mutable NucleiPorts::VestibularNucleiMvnLvnPort port_mvn_lvn_state;
    mutable NucleiPorts::SuperiorColliculusGazePort port_sc_state;
    mutable NucleiPorts::BasalGangliaPpnPort        port_bg_ppn_state;
    mutable NucleiPorts::ReticularFormationPrfMrfPort port_prf_mrf_state;
    mutable NucleiPorts::SpinalLaminaViiiCcrPort    port_lam8_ccr_state;
    mutable NucleiPorts::SpinalLaminaViiIxPoolPort  port_lam7_9_state;
    mutable SimTK::Vec3 port_inc_last_torque{0.0};
    mutable SimTK::Vec3 port_mvn_lvn_last_torque{0.0};
    mutable SimTK::Vec3 port_spinovest_last_torque{0.0};
    mutable SimTK::Vec3 port_prf_mrf_last_torque{0.0};
    mutable SimTK::Vec3 port_bg_ppn_last_gates{0.0};
    mutable SimTK::Vec3 port_sc_last_target_rotvec{0.0};

    struct NeckCbAdaptSnapshot {
        SimTK::Vec3 cf_err_T{0.0};
        SimTK::Vec3 pc_out_T{0.0};
        SimTK::Vec3 bs_out_T{0.0};
        SimTK::Vec3 total_out_T{0.0};
        double d_grc[3][3][3]     = {{{0.0}}};
        double d_el1[3][3][3]     = {{{0.0}}};
        double d_el2[3][3][3]     = {{{0.0}}};
        double d_w_pc[3][3][3][3] = {{{{0.0}}}};
        double d_w_bs[3][3][3][3] = {{{{0.0}}}};
    };
    mutable bool cb_adapt_states_allocated = false;
    mutable double cb_adapt_last_s_supra = 1.0;
    mutable SimTK::Vec3 cb_adapt_last_cf_err{0.0};
    mutable const StateVariable* sv_cb_grc[3][3][3]     = {{{nullptr}}};
    mutable const StateVariable* sv_cb_el1[3][3][3]     = {{{nullptr}}};
    mutable const StateVariable* sv_cb_el2[3][3][3]     = {{{nullptr}}};
    mutable const StateVariable* sv_cb_w_pc[3][3][3][3] = {{{{nullptr}}}};
    mutable const StateVariable* sv_cb_w_bs[3][3][3][3] = {{{{nullptr}}}};

    void evaluateNeckCerebellarAdaptation(
        const SimTK::State& state,
        const SimTK::Vec3& xi_err_T,
        const SimTK::Vec3& om_err_T,
        const SimTK::Vec3& ccr_pos_err,
        const SimTK::Vec3& ccr_vel_err,
        const SimTK::Vec3& u_up_T,
        double s_supra,
        NeckCbAdaptSnapshot& out_snap) const;

    mutable bool is_initialized = false;
    mutable double last_jacobian_update_time = -1.0;

    static constexpr int NUM_FIXED_LEAD_SLOTS = 80;
    mutable std::vector<const StateVariable*> state_variable_lead_comp;
    mutable std::vector<double> lead_u0;
    mutable std::vector<double> lead_u_curr;
    mutable std::vector<double> lead_tau_p;
    mutable bool lead_u0_initialized = false;
    double evalProperLead(int slot, double u_val, double tau_d, const SimTK::State& state, double pole_override = -1.0, double alpha_lead = 1.0) const;

    void initializeGeometryAndBaseline(const SimTK::State& state) const;
    void evaluateReferenceMileusnicSpindle(
        int muscle_index,
        double expected_norm_length,
        double expected_norm_velocity,
        double dynamic_fusimotor_activation,
        double static_fusimotor_activation,
        double static_gamma_pps,
        double& out_ref_ia,
        double& out_ref_ii,
        double& out_kappa_gain) const;

    // Lazy 200 Hz Delta_t-invariant OU noise bank evaluated via variance-normalized C^2 cubic B-spline
    struct BiologicalNoiseBank {
        static constexpr double kDt = 0.005;
        static constexpr int kChunkKnots = 200;
        int cached_seed = -1;
        int n_muscles = 0;
        bool include_gto = false;
        int n_channels = 0;
        int num_knots = 0;
        std::mt19937_64 rng;
        std::vector<double> alphas;
        std::vector<double> sigmas;
        std::vector<double> bspline_norms;
        std::vector<double> state_vals;
        std::vector<double> knots;

        static double tauForChannel(int ch, int n_mus, bool with_gto = false) {
            if (ch < 6) return 0.015;
            if (ch < 12) return 0.012;
            if (ch < 18) return 0.020;
            if (ch < 24) return 0.015;
            if (ch < 24 + n_mus) return 0.020;
            if (ch < 24 + 2 * n_mus) return 0.030;
            if (ch < 24 + 3 * n_mus) return 0.060;
            if (ch < 24 + (with_gto ? 4 : 3) * n_mus) return 0.020;
            return 0.025;
        }

        void reset(int seed, int n_mus, bool with_gto) {
            cached_seed = seed;
            n_muscles = std::max(0, n_mus);
            include_gto = with_gto;
            n_channels = 24 + (include_gto ? 4 : 3) * n_muscles + 4;
            num_knots = 0;
            rng.seed(static_cast<std::uint64_t>(static_cast<std::uint32_t>(seed)) + 0x9e3779b97f4a7c15ULL);
            alphas.resize(n_channels);
            sigmas.resize(n_channels);
            bspline_norms.resize(n_channels);
            state_vals.resize(n_channels);
            knots.clear();
            std::normal_distribution<double> std_norm(0.0, 1.0);
            for (int ch = 0; ch < n_channels; ++ch) {
                const double tau = tauForChannel(ch, n_muscles, include_gto);
                const double a = std::exp(-kDt / std::max(1e-4, tau));
                alphas[ch] = a;
                sigmas[ch] = std::sqrt(std::max(0.0, 1.0 - a * a));
                bspline_norms[ch] = 1.0 / std::sqrt(std::max(0.1, (18.0 + 16.0 * a + 2.0 * a * a) / 36.0));
                state_vals[ch] = std_norm(rng);
            }
            knots.insert(knots.end(), state_vals.begin(), state_vals.end());
            num_knots = 1;
        }

        void ensureCapacity(double t_sec, int seed, int n_mus, bool with_gto = false) {
            const int target_n_mus = std::max(0, n_mus);
            if (cached_seed != seed || n_muscles != target_n_mus || include_gto != with_gto || n_channels == 0) {
                reset(seed, target_n_mus, with_gto);
            }
            const int needed = static_cast<int>(std::floor(std::max(0.0, t_sec) / kDt)) + 4;
            if (num_knots >= needed) return;
            std::normal_distribution<double> std_norm(0.0, 1.0);
            while (num_knots < needed) {
                const int add = std::max(kChunkKnots, needed - num_knots);
                const int old_size = static_cast<int>(knots.size());
                knots.resize(static_cast<size_t>(old_size + add * n_channels));
                for (int k = 0; k < add; ++k) {
                    double* dst = knots.data() + static_cast<size_t>(old_size + k * n_channels);
                    for (int ch = 0; ch < n_channels; ++ch) {
                        state_vals[ch] = alphas[ch] * state_vals[ch] + sigmas[ch] * std_norm(rng);
                        dst[ch] = state_vals[ch];
                    }
                }
                num_knots += add;
            }
        }

        double eval(double t_sec, int ch) const {
            if (ch < 0 || ch >= n_channels || num_knots < 4) return 0.0;
            const double u = std::max(0.0, t_sec) / kDt;
            const int k = std::clamp(static_cast<int>(std::floor(u)), 0, num_knots - 3);
            const double f = u - static_cast<double>(k);
            const int k0 = std::max(0, k - 1);
            const double p0 = knots[static_cast<size_t>(k0) * n_channels + ch];
            const double p1 = knots[static_cast<size_t>(k) * n_channels + ch];
            const double p2 = knots[static_cast<size_t>(k + 1) * n_channels + ch];
            const double p3 = knots[static_cast<size_t>(k + 2) * n_channels + ch];
            const double f2 = f * f, f3 = f2 * f, omf = 1.0 - f;
            const double w0 = (omf * omf * omf) / 6.0;
            const double w1 = (3.0 * f3 - 6.0 * f2 + 4.0) / 6.0;
            const double w2 = (-3.0 * f3 + 3.0 * f2 + 3.0 * f + 1.0) / 6.0;
            const double w3 = f3 / 6.0;
            return bspline_norms[ch] * (w0 * p0 + w1 * p1 + w2 * p2 + w3 * p3);
        }
    };
    mutable BiologicalNoiseBank noise_bank;

    void applyVestibularCanalNoise(double& val, double pass_gain, int ch_idx, double base_sd, double rel_sd, double t_sec, double s_scale) const {
        if (s_scale <= 0.0 || std::abs(pass_gain) < 1e-12) return;
        const double r_phys = val / pass_gain;
        val += pass_gain * s_scale * std::hypot(base_sd, rel_sd * r_phys) * noise_bank.eval(t_sec, ch_idx);
    }
    void applyRegularOtolithNoise(double& rate, double pass_gain, int axis_idx, double t_sec, double s_scale) const {
        if (s_scale <= 0.0 || std::abs(pass_gain) < 1e-12) return;
        const double eta_reg = 0.5 * (noise_bank.eval(t_sec, 12 + axis_idx) + noise_bank.eval(t_sec, 15 + axis_idx));
        const double a_phys = rate / pass_gain;
        rate += pass_gain * s_scale * std::hypot(0.030, 0.004 * a_phys) * eta_reg;
    }
    void applyIrregularOtolithForceNoise(double& force_phys, int axis_idx, double t_sec, double s_scale) const {
        if (s_scale <= 0.0) return;
        const double eta_irr = 0.5 * (noise_bank.eval(t_sec, 18 + axis_idx) + noise_bank.eval(t_sec, 21 + axis_idx));
        force_phys += s_scale * std::hypot(0.055, 0.015 * force_phys) * eta_irr;
    }
    void applySpindleNoise(double& rate, int ch_offset, double base_sd, double rel_sd, int mus_idx, double t_sec, double s_scale) const {
        if (s_scale <= 0.0 || rate <= 1e-9) return;
        const double active_env = rate / (rate + 1.5);
        const double sig = s_scale * std::hypot(base_sd * active_env, rel_sd * rate);
        rate = std::max(0.0, rate + sig * noise_bank.eval(t_sec, ch_offset + mus_idx));
    }
    bool isV2PlantMode() const {
        return (get_premotor_allocator_mode() == 4) && get_enable_size_principle_recruitment();
    }
    void evalEquilibriumFeedforwardFromGF(const SimTK::Vec3& xi_des_T, int d_cap,
                                          SimTK::Vec3& out_tau_eq3, double* out_w_eq_null) const;
    SimTK::Vec3 computeRfnTrunkTiltVec(const SimTK::State& state, const SimTK::Rotation& R_est_HW) const;
    void evalPoENeckKinematics(const double* q_d, const double* qd_d, int n_d,
                               SimTK::Vec3& out_xi, SimTK::Vec3* out_om = nullptr) const;
    void evalSensorNeckKinematics(const SimTK::State& state, SimTK::Vec3& out_xi_neck, SimTK::Vec3& out_om_neck,
                                  double* out_q_d = nullptr, double* out_qd_d = nullptr) const;
    void applyMotorNoise(double& exc, int mus_idx, int n_mus, double t_sec, double m_scale) const {
        if (m_scale <= 0.0) return;
        const double fmax_m = (mus_idx >= 0 && mus_idx < static_cast<int>(cached_maximum_isometric_forces.size()))
            ? cached_maximum_isometric_forces[mus_idx] : 60.0;
        const double mot_sz = std::clamp(std::sqrt(60.0 / std::max(5.0, fmax_m)), 0.80, 2.00);
        const double mot_sig = m_scale * mot_sz * std::hypot(0.0015, 0.035 * exc);
        exc = std::clamp(exc + mot_sig * noise_bank.eval(t_sec, 24 + 2 * n_mus + mus_idx), 0.0, 1.0);
    }
    void applyLigamentNoise(double& lig_val, int reg_idx, int n_mus, bool with_gto, double t_sec, double s_scale) const {
        if (s_scale <= 0.0 || lig_val <= 1e-9 || reg_idx < 0 || reg_idx >= 4) return;
        const int ch_lig_offset = 24 + (with_gto ? 4 : 3) * n_mus;
        const double env = lig_val / (lig_val + 0.05);
        const double sig = s_scale * std::hypot(0.005 * env, 0.040 * lig_val);
        lig_val = std::max(0.0, lig_val + sig * noise_bank.eval(t_sec, ch_lig_offset + reg_idx));
    }
};

} // namespace OpenSim

#endif // OPENSIM_HEAD_NECK_NEURAL_CONTROLLER_H_
