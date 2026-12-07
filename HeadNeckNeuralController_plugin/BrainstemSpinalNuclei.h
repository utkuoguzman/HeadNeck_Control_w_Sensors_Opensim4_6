#ifndef OPENSIM_BRAINSTEM_SPINAL_NUCLEI_H_
#define OPENSIM_BRAINSTEM_SPINAL_NUCLEI_H_

#include <OpenSim/OpenSim.h>
#include <algorithm>
#include <array>
#include <cmath>

namespace OpenSim {

/**
 * Coordinate-Free 9-Nucleus Neuromuscular Control Interface (Zero-RPY, Zero-Heap-Allocation).
 *
 * Each anatomical nucleus exposes explicit read-only input/output ports on SO(3)/R^3 and
 * generalized cervical manifold T_q Q so any single nucleus can be replaced 1-by-1 by a
 * NEST spiking population while preserving exact bit-compatibility when optional v2 flags are off.
 *
 * Nuclei covered (excluding Visual EO Retinal Slip):
 *   1. SpinovestibularC5T1Port        (C5-T1 lower-cervical base shear -> MVN/rFN)
 *   2. CerebellarRfnEcnPort           (rFN sensory reweighting & ECN proprioceptive kinematics)
 *   3. InterstitialNucleusCajalPort   (INC leaky verticality neural integrator)
 *   4. VestibularNucleiMvnLvnPort     (MVN/LVN tonic, canal, phasic & spinovestibular VCR)
 *   5. SuperiorColliculusGazePort     (SC gaze priority & eye-head threshold)
 *   6. BasalGangliaPpnPort            (BG-PPN arousal/urgency & voluntary gating)
 *   7. ReticularFormationPrfMrfPort   (PRF/MRF postural tone, anti-buckling & compliant CCR)
 *   8. SpinalLaminaViiiCcrPort        (Lamina VIII Ia/covariant cervico-collic reflex)
 *   9. SpinalLaminaViiIxPoolPort      (Lamina VII/IX premotor allocator & Henneman size principle)
 */
namespace NucleiPorts {

struct CranialNerveViiiPort {
    SimTK::Vec3 reg_omega_H{0.0};
    SimTK::Vec3 irr_omega_H{0.0};
    SimTK::Vec3 fused_omega_H{0.0};
    SimTK::Vec3 f_oto_H{0.0};
    SimTK::Vec3 gvs_currents_mA{0.0};
};

struct InferiorColliculusAuditoryPort {
    SimTK::Vec3 dir_head{1.0, 0.0, 0.0};
    SimTK::Vec3 anchor_world{1.0, 0.0, 0.0};
    double certainty{0.0};
    double conflict_weight{1.0};
    SimTK::Vec3 mahony_att_err_H{0.0};
};

struct SpinovestibularC5T1Port {
    // Inputs: lower-cervical deflection & velocity on so(3) via J_omega_low_d
    SimTK::Vec3 xi_low_3{0.0};
    SimTK::Vec3 omega_low_raw_3{0.0};
    // Outputs: filtered ascending medullary velocity & descending counter-shear wrench
    SimTK::Vec3 omega_low_filt_3{0.0};
    SimTK::Vec3 tau_spinovest_3{0.0};
};

struct CerebellarRfnEcnPort {
    double s_rw_peterka = 0.0;
    double w_vcr_scale = 1.0;
    double w_ccr_scale = 1.0;
    SimTK::Vec3 cuneate_posture_3{0.0};
    SimTK::Vec3 cuneate_shift_3{0.0};
};

struct InterstitialNucleusCajalPort {
    SimTK::Vec3 x_ton_3{0.0};
    SimTK::Vec3 x_ti_3{0.0};
    SimTK::Vec3 tau_inc_3{0.0};
    SimTK::Vec3 dx_ti_dt_3{0.0};
};

struct VestibularNucleiMvnLvnPort {
    SimTK::Vec3 tau_ton_3{0.0};
    SimTK::Vec3 tau_sc_3{0.0};
    SimTK::Vec3 tau_ph_3{0.0};
    SimTK::Vec3 tau_spinovest_3{0.0};
    SimTK::Vec3 tau_mvn_lvn_total_3{0.0};
};

struct SuperiorColliculusGazePort {
    SimTK::Vec3 xi_sc_target_3{0.0};
    double urgency_sc_boost = 0.0;
};

struct BasalGangliaPpnPort {
    double e_eng = 0.0;
    double s_supra = 1.0;
    double s_spinal = 1.0;
    double vol_act_gate = 0.0;
    double vol_world_gate = 0.0;
};

struct ReticularFormationPrfMrfPort {
    double retic_tone = 1.0;
    double vol_bkl_gate_eff = 1.0;
    std::array<double, 32> vcr_d{};
    std::array<double, 32> ccr_d{};
    std::array<double, 32> w_buckle_d{};
    std::array<double, 32> w_retic_damp_d{};
    SimTK::Vec3 dbg_retic_dipole_3{0.0};
};

struct SpinalLaminaViiiCcrPort {
    SimTK::Vec3 tau_ccr_3{0.0};
    double spinal_ccr_drive_norm = 0.0;
};

struct SpinalLaminaViiIxPoolPort {
    double s_burst = 0.0;
    SimTK::Vec3 deliv_3dof{0.0};
    double max_u = 0.0;
};

} // namespace NucleiPorts
} // namespace OpenSim

#endif // OPENSIM_BRAINSTEM_SPINAL_NUCLEI_H_
