#ifndef OPENSIM_OCULOMOTOR_BRAINSTEM_NUCLEI_H_
#define OPENSIM_OCULOMOTOR_BRAINSTEM_NUCLEI_H_

#include <SimTKcommon.h>
#include <array>

namespace OpenSim {

/**
 * Coordinate-Free 9-Compartment Oculomotor Neuroanatomical Interface (Zero-RPY, Zero-Oracle, Zero-Heap).
 *
 * Mirrors HeadNeckNeuralController's BrainstemSpinalNuclei.h architecture for the binocular eye plant:
 *   - Peripheral sensory transducers (Compartments 1 & 2) convert physical optical projection on the
 *     retinal sheet and extraocular muscle spindle firing rates into delayed afferent spike/rate streams.
 *   - Central brain compartments (Compartments 3-9) operate EXCLUSIVELY on delayed sensory ports and
 *     internal corollary-discharge / neural-integrator states. No world pose, ground-truth coordinate,
 *     muscle activation state, or oracle target distance ever enters any central compartment.
 *
 * Anatomical Compartments:
 *   1. RetinaOpticNerveCnIiPort           (Retinal photoreceptors/ganglion cells -> Optic Nerve CN II)
 *   2. TrigeminalV1EomProprioceptionPort  (EOM spindles/palisade endings -> Ophthalmic CN V1)
 *   3. CerebellarFlocculusObserverPort    (Flocculus/Ventral Paraflocculus forward model & MT/MSTd pursuit)
 *   4. SupraoculomotorVergenceDepthPort   (Midbrain SOA near-response vergence & online 1/D_hat belief)
 *   5. SuperiorColliculusOpnPort          (LIP/FEF/SC spatial updating & Raphe Interpositus OPN gate)
 *   6. PprfRimlfBurstGeneratorPort        (Pontine PPRF & mesencephalic riMLF local-feedback saccade burst)
 *   7. VestibularNucleiVorCorPort         (MVN/SVN PVP/FTN 3-neuron aVOR, otolith tVOR & cervical COR)
 *   8. NphIncNeuralIntegratorPort         (Prepositus Hypoglossi NPH + Interstitial Nucleus of Cajal INC)
 *   9. OculomotorNuclei346PoolPort        (Cranial Nerve III, IV, VI motoneuron & fusimotor pools)
 */
namespace OculomotorNuclei {

// 1. Retina & Optic Nerve (CN II): strictly 2D angular optical signals on S^2 (zero depth/world-pose leakage)
struct RetinaOpticNerveCnIiPort {
    SimTK::Vec3 raw_foveal_err_E[2]  = {SimTK::Vec3(0.0), SimTK::Vec3(0.0)};
    SimTK::Vec3 raw_optic_slip_E[2]  = {SimTK::Vec3(0.0), SimTK::Vec3(0.0)};
    SimTK::Vec3 raw_horizon_up_E[2]  = {SimTK::Vec3(0.0, 1.0, 0.0), SimTK::Vec3(0.0, 1.0, 0.0)};
    SimTK::Vec3 filt_foveal_err_E[2] = {SimTK::Vec3(0.0), SimTK::Vec3(0.0)};
    SimTK::Vec3 filt_optic_slip_E[2] = {SimTK::Vec3(0.0), SimTK::Vec3(0.0)};
    SimTK::Vec3 d_filt_err_dt_E[2]   = {SimTK::Vec3(0.0), SimTK::Vec3(0.0)};
    SimTK::Vec3 d_filt_slip_dt_E[2]  = {SimTK::Vec3(0.0), SimTK::Vec3(0.0)};
    double eyes_open_gate            = 1.0;
    double d_eyes_open_gate_dt       = 0.0;
};

// 2. Trigeminal Ophthalmic Nerve (CN V1): decoded EOM spindle Ia/II afferent kinematics
struct TrigeminalV1EomProprioceptionPort {
    bool spindle_valid[2]           = {false, false};
    SimTK::Vec3 decoded_xi_H[2]     = {SimTK::Vec3(0.0), SimTK::Vec3(0.0)};
    SimTK::Vec3 decoded_omega_H[2]  = {SimTK::Vec3(0.0), SimTK::Vec3(0.0)};
};

// 3. Cerebellar Flocculus / Paraflocculus & Cortical MT/MSTd Smooth Pursuit Loop
struct CerebellarFlocculusObserverPort {
    SimTK::Vec3 est_xi_H[2]         = {SimTK::Vec3(0.0), SimTK::Vec3(0.0)};
    SimTK::Vec3 est_xi_ret_H[2]     = {SimTK::Vec3(0.0), SimTK::Vec3(0.0)};
    SimTK::Vec3 est_omega_H[2]      = {SimTK::Vec3(0.0), SimTK::Vec3(0.0)};
    SimTK::Mat33 est_R_EH[2]        = {SimTK::Mat33(1.0), SimTK::Mat33(1.0)};
    SimTK::Mat33 est_ret_R_EH[2]    = {SimTK::Mat33(1.0), SimTK::Mat33(1.0)};
    SimTK::Vec3 est_gaze_H[2]       = {SimTK::Vec3(1.0, 0.0, 0.0), SimTK::Vec3(1.0, 0.0, 0.0)};
    SimTK::Vec3 pursuit_vel_H[2]    = {SimTK::Vec3(0.0), SimTK::Vec3(0.0)};
    SimTK::Vec3 d_pursuit_vel_dt[2] = {SimTK::Vec3(0.0), SimTK::Vec3(0.0)};
    SimTK::Vec3 d_est_xi_dt[2]      = {SimTK::Vec3(0.0), SimTK::Vec3(0.0)};
    SimTK::Vec3 d_est_omega_dt[2]   = {SimTK::Vec3(0.0), SimTK::Vec3(0.0)};
};

// 4. Midbrain Supraoculomotor Area (SOA) Near-Response Vergence & Inverse-Depth Belief (1/D_hat)
struct SupraoculomotorVergenceDepthPort {
    double inv_depth_hat            = 0.667;
    double d_inv_depth_dt           = 0.0;
    double vergence_angle_rad       = 0.0;
    double mu_vergence              = 0.0;
    double parallax_drive           = 0.0;
    SimTK::Vec3 par_slip_H{0.0};
    SimTK::Vec3 par_basis_H{0.0};
    SimTK::Vec3 d_par_slip_dt{0.0};
    SimTK::Vec3 d_par_basis_dt{0.0};
    SimTK::Vec3 omega_verg_half_H{0.0};
};

// 5. Parietal (LIP) / Superior Colliculus (SC) Spatial Memory & Raphe Interpositus OPN Gate
struct SuperiorColliculusOpnPort {
    SimTK::Vec3 des_xi_L2_H[2]      = {SimTK::Vec3(0.0), SimTK::Vec3(0.0)};
    SimTK::Vec3 mot_err_L2_H[2]     = {SimTK::Vec3(0.0), SimTK::Vec3(0.0)};
    SimTK::Vec3 sacc_err_L2_H[2]    = {SimTK::Vec3(0.0), SimTK::Vec3(0.0)};
    SimTK::Vec3 e_conj_H{0.0};
    SimTK::Vec3 e_verg_H{0.0};
    SimTK::Vec3 e_sacc_conj_H{0.0};
    double opn_release              = 0.0;
    double burst_env                = 0.0;
    double d_burst_env_dt           = 0.0;
};

// 6. Pontine (PPRF) & Mesencephalic (riMLF) Excitatory/Inhibitory Burst Generator
struct PprfRimlfBurstGeneratorPort {
    SimTK::Vec3 omega_burst_conj_H{0.0};
    SimTK::Vec3 omega_foveal_conj_H{0.0};
};

// 7. Medial & Superior Vestibular Nuclei (MVN/SVN) aVOR, Otolith tVOR & Cervical COR
struct VestibularNucleiVorCorPort {
    double pvp_gate                 = 1.0;
    SimTK::Vec3 vest_avor_lead_H{0.0};
    SimTK::Vec3 hvel_tvor_lead_H{0.0};
    SimTK::Vec3 om_avor_H[2]        = {SimTK::Vec3(0.0), SimTK::Vec3(0.0)};
    SimTK::Vec3 om_tvor_H[2]        = {SimTK::Vec3(0.0), SimTK::Vec3(0.0)};
    SimTK::Vec3 om_cor_H{0.0};
    SimTK::Vec3 avor_conj_H{0.0};
    SimTK::Vec3 tvor_conj_H{0.0};
};

// 8. Nucleus Prepositus Hypoglossi (NPH) & Interstitial Nucleus of Cajal (INC) Integrator + Slide
struct NphIncNeuralIntegratorPort {
    SimTK::Vec3 ni_xi_H[2]          = {SimTK::Vec3(0.0), SimTK::Vec3(0.0)};
    SimTK::Vec3 slide_H[2]          = {SimTK::Vec3(0.0), SimTK::Vec3(0.0)};
    SimTK::Vec3 omega_cmd_H[2]      = {SimTK::Vec3(0.0), SimTK::Vec3(0.0)};
    SimTK::Vec3 d_ni_xi_dt[2]       = {SimTK::Vec3(0.0), SimTK::Vec3(0.0)};
    SimTK::Vec3 d_slide_dt[2]       = {SimTK::Vec3(0.0), SimTK::Vec3(0.0)};
    SimTK::Vec3 tau_des_H[2]        = {SimTK::Vec3(0.0), SimTK::Vec3(0.0)};
};

// 9. Oculomotor, Trochlear & Abducens Nuclei (CN III, IV, VI) Alpha-Motoneuron & Gamma-Fusimotor Pools
struct OculomotorNuclei346PoolPort {
    std::array<std::array<double, 6>, 2> u_mn_target{};
    std::array<std::array<double, 6>, 2> u_efferent_lead{};
    std::array<std::array<double, 6>, 2> gamma_dyn_pps{};
    std::array<std::array<double, 6>, 2> gamma_stat_pps{};
};

// 10. Flocculus / Ventral Paraflocculus Adaptive Microcircuit <-> MVN/SVN Two-Site Plasticity Port
struct FloccularAdaptiveCircuitPort {
    SimTK::Vec3 cf_slip_H{0.0};
    SimTK::Vec3 pc_avor_delta_H{0.0};
    SimTK::Vec3 bs_avor_delta_H{0.0};
    SimTK::Vec3 pc_tvor_delta_H{0.0};
    SimTK::Vec3 bs_tvor_delta_H{0.0};
    SimTK::Vec3 pc_total_out_H{0.0};
    SimTK::Vec3 bs_total_out_H{0.0};
    SimTK::Vec3 total_out_H{0.0};
    double w_pc_norm = 0.0;
    double w_bs_norm = 0.0;
    double d_grc[2][3][3]     = {{{0.0}}};
    double d_el1[2][3][3]     = {{{0.0}}};
    double d_el2[2][3][3]     = {{{0.0}}};
    double d_w_pc[2][3][3][3] = {{{{0.0}}}};
    double d_w_bs[2][3][3][3] = {{{{0.0}}}};
};

} // namespace OculomotorNuclei
} // namespace OpenSim

#endif // OPENSIM_OCULOMOTOR_BRAINSTEM_NUCLEI_H_
