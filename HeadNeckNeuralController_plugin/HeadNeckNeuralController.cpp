#include "HeadNeckNeuralController.h"
#include <OpenSim/Simulation/Model/BushingForce.h>
#include <OpenSim/Simulation/Model/CoordinateSet.h>
#include <OpenSim/Simulation/Model/ForceSet.h>
#include <OpenSim/Simulation/Model/GeometryPath.h>
#include <OpenSim/Simulation/Model/Muscle.h>
#include <OpenSim/Simulation/Model/PhysicalFrame.h>
#include <OpenSim/Simulation/SimbodyEngine/CoordinateCouplerConstraint.h>
#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <iostream>
#include <set>
#include <sstream>

using namespace OpenSim;
using namespace SimTK;

namespace {

// C1-smooth biological sensory recruitment deadband
inline double applyBiologicalDeadband(double v, double th) {
    if (th <= 0.0) return v;
    const double av = std::abs(v);
    if (av <= 0.75 * th) return 0.0;
    if (av < 1.25 * th) {
        const double u = av - 0.75 * th;
        return (v >= 0.0 ? 1.0 : -1.0) * (u * u) / th;
    }
    return (v >= 0.0) ? (v - th) : (v + th);
}

inline SimTK::Vec3 applyDeadbandVec3(const SimTK::Vec3& v, double th) {
    if (th <= 0.0) return v;
    const double n = v.norm();
    if (n < 1e-12) return SimTK::Vec3(0.0);
    return (applyBiologicalDeadband(n, th) / n) * v;
}

inline double smoothstep01(double x) {
    const double u = std::clamp(x, 0.0, 1.0);
    return u * u * (3.0 - 2.0 * u);
}

inline double computeSmoothIntegratorExcess(double val, double lim) {
    const double knee = 0.95 * std::max(1e-6, lim);
    const double a = std::abs(val);
    if (a <= knee) return 0.0;
    const double ex = a - knee;
    const double w = std::max(1e-4, 0.05 * lim);
    const double mag = (ex * ex) / (ex + w);
    return (val >= 0.0) ? mag : -mag;
}

inline double applyLinearKneeSaturation(double val, double knee, double ceiling) {
    if (ceiling <= 1e-6) return val;
    const double k = std::clamp(knee, 0.0, ceiling * 0.999);
    const double a = std::abs(val);
    if (a <= k) return val;
    const double span = std::max(1e-6, ceiling - k);
    const double mag = k + span * std::tanh((a - k) / span);
    return (val >= 0.0) ? mag : -mag;
}

inline SimTK::Vec3 applyRadialLinearKneeSat(const SimTK::Vec3& v, double knee, double ceiling) {
    if (ceiling <= 1e-6) return v;
    const double n = v.norm();
    if (n < 1e-12) return SimTK::Vec3(0.0);
    return (applyLinearKneeSaturation(n, knee, ceiling) / n) * v;
}

inline SimTK::Vec3 applyRadialTanhSat(const SimTK::Vec3& v, double sat) {
    if (sat <= 1e-6) return v;
    const double n = v.norm();
    if (n < 1e-12) return SimTK::Vec3(0.0);
    return (sat * std::tanh(n / sat) / n) * v;
}

inline double computeHighGAttenuation(double knee_mps2, double env_mps2, double width_mps2) {
    if (knee_mps2 <= 1e-6) return 1.0;
    const double r = std::max(0.05, width_mps2);
    const double x = std::max(0.0, env_mps2) / r;
    return 1.0 / (1.0 + x * x);
}

inline double computeVoluntaryEngagement(double urgency) {
    const double u = std::clamp(urgency, 0.0, 1.0);
    if (u <= 0.0) return 0.0;
    static const double kNorm = std::tanh(1.0 / 0.15);
    return std::clamp(std::tanh(u / 0.15) / kNorm, 0.0, 1.0);
}

inline double computeSupraspinalAlertness(double urgency) {
    if (urgency >= 0.0) return 1.0;
    const double a = std::clamp(1.0 + urgency, 0.0, 1.0);
    return a * a;
}

inline double computeSpinalAlertness(double urgency) {
    if (urgency >= 0.0) return 1.0;
    return std::clamp(1.0 + urgency, 0.0, 1.0);
}

// Isotropic 3rd-order critically-damped trajectory time constant on SE(3)
inline double computeEffectiveTrajectoryTau3(double tau0, double urgency) {
    const double u = std::clamp(urgency, 0.0, 1.0);
    const double tau_eff = std::max(1e-4, tau0) / (1.0 + 1.80 * u);
    return std::max(1e-4, 0.7535 * tau_eff);
}

// C^infty Lie-group logarithmic map log: SO(3) -> so(3)
inline SimTK::Vec3 logSO3(const SimTK::Mat33& R) {
    const SimTK::Vec3 v(
        0.5 * (R(2, 1) - R(1, 2)),
        0.5 * (R(0, 2) - R(2, 0)),
        0.5 * (R(1, 0) - R(0, 1)));
    const double s = v.norm();
    const double c = std::clamp(0.5 * (R(0, 0) + R(1, 1) + R(2, 2) - 1.0), -1.0, 1.0);
    if (s < 1e-7) {
        if (c > 0.0) {
            return (1.0 + (s * s) / 6.0) * v;
        }
    }
    const double theta = std::atan2(s, c);
    return (s > 1e-12) ? ((theta / s) * v) : SimTK::Vec3(0.0);
}

// C^infty Rodrigues exponential map exp: so(3) -> SO(3)
inline SimTK::Mat33 expSO3(const SimTK::Vec3& xi) {
    const double th2 = xi.normSqr();
    const double th = std::sqrt(th2);
    double a1 = 1.0 - th2 / 6.0;
    double a2 = 0.5 - th2 / 24.0;
    if (th >= 1e-5) {
        a1 = std::sin(th) / th;
        a2 = (1.0 - std::cos(th)) / th2;
    }
    const SimTK::Mat33 K(
         0.0,   -xi[2],  xi[1],
         xi[2],  0.0,   -xi[0],
        -xi[1],  xi[0],  0.0);
    return SimTK::Mat33(1.0) + a1 * K + a2 * (K * K);
}

// Exact 3x3 Jacobi eigendecomposition to project symmetric 3x3 matrix onto PSD cone (clips negative eigenvalues to 0)
inline SimTK::Mat33 projectSymmetric3x3PSD(const SimTK::Mat33& S_in) {
    SimTK::Mat33 A = 0.5 * (S_in + ~S_in);
    SimTK::Mat33 V(1.0);
    for (int sweep = 0; sweep < 15; ++sweep) {
        int p = 0, q = 1;
        double max_off = std::abs(A(0, 1));
        if (std::abs(A(0, 2)) > max_off) { max_off = std::abs(A(0, 2)); p = 0; q = 2; }
        if (std::abs(A(1, 2)) > max_off) { max_off = std::abs(A(1, 2)); p = 1; q = 2; }
        if (max_off < 1e-13) break;
        const double diff = A(q, q) - A(p, p);
        double t = 0.0;
        if (std::abs(A(p, q)) < 1e-30 * std::abs(diff)) {
            t = A(p, q) / diff;
        } else {
            const double phi = diff / (2.0 * A(p, q));
            t = 1.0 / (std::abs(phi) + std::sqrt(phi * phi + 1.0));
            if (phi < 0.0) t = -t;
        }
        const double c = 1.0 / std::sqrt(1.0 + t * t);
        const double s = t * c;
        SimTK::Mat33 G(1.0);
        G(p, p) = c;  G(q, q) = c;
        G(p, q) = s;  G(q, p) = -s;
        A = (~G) * A * G;
        V = V * G;
    }
    SimTK::Mat33 D(0.0);
    for (int i = 0; i < 3; ++i) {
        D(i, i) = std::max(0.0, A(i, i));
    }
    return V * D * (~V);
}

inline SimTK::Vec3 mulMatVec3(const SimTK::Matrix& M, const SimTK::Vector& v) {
    SimTK::Vec3 out(0.0);
    const int nc = std::min(M.ncol(), v.size());
    for (int r = 0; r < std::min(3, M.nrow()); ++r) {
        double acc = 0.0;
        for (int c = 0; c < nc; ++c) acc += M(r, c) * v[c];
        out[r] = acc;
    }
    return out;
}

inline SimTK::Vec3 mulMatPtr3(const SimTK::Matrix& M, const double* v, int len) {
    SimTK::Vec3 out(0.0);
    const int nc = std::min(M.ncol(), len);
    for (int r = 0; r < std::min(3, M.nrow()); ++r) {
        double acc = 0.0;
        for (int c = 0; c < nc; ++c) acc += M(r, c) * v[c];
        out[r] = acc;
    }
    return out;
}

inline SimTK::Vec3 mulBlendedJsta(
    double b, const SimTK::Matrix& J_c1, const SimTK::Matrix& J_com, const double* v, int len) {
    return (1.0 - b) * mulMatPtr3(J_c1, v, len) + b * mulMatPtr3(J_com, v, len);
}

inline SimTK::Vec3 mulBlendedJstaVec(
    double b, const SimTK::Matrix& J_c1, const SimTK::Matrix& J_com, const SimTK::Vector& v) {
    return (1.0 - b) * mulMatVec3(J_c1, v) + b * mulMatVec3(J_com, v);
}

inline double stdVecNorm(const std::vector<double>& v) {
    double s = 0.0;
    for (double x : v) s += x * x;
    return std::sqrt(s);
}

// Zero-heap stack Cholesky solver for small SPD systems H * sol = rhs (d <= 32, row-major H[d*d])
inline bool solveSPDCholesky(int d, const double* H, const double* rhs, double* sol) {
    if (d <= 0 || d > 32) return false;
    double L[32 * 32];
    for (int i = 0; i < d * d; ++i) L[i] = 0.0;
    for (int i = 0; i < d; ++i) {
        for (int j = 0; j <= i; ++j) {
            double sum = H[i * d + j];
            for (int k = 0; k < j; ++k) sum -= L[i * d + k] * L[j * d + k];
            if (i == j) {
                if (sum <= 1e-18) return false;
                L[i * d + j] = std::sqrt(sum);
            } else {
                L[i * d + j] = sum / L[j * d + j];
            }
        }
    }
    double y[32];
    for (int i = 0; i < d; ++i) {
        double sum = rhs[i];
        for (int k = 0; k < i; ++k) sum -= L[i * d + k] * y[k];
        y[i] = sum / L[i * d + i];
    }
    for (int i = d - 1; i >= 0; --i) {
        double sum = y[i];
        for (int k = i + 1; k < d; ++k) sum -= L[k * d + i] * sol[k];
        sol[i] = sum / L[i * d + i];
    }
    return true;
}

inline SimTK::Vec3 computeSkullBodyAngularVelocity(const OpenSim::Body& skull, const SimTK::State& state) {
    const SimTK::Transform& X_GS = skull.getMobilizedBody().getBodyTransform(state);
    const SimTK::Vec3 omega_world = skull.getMobilizedBody().getBodyAngularVelocity(state);
    return (~X_GS.R()) * omega_world;
}

inline double computeTendonCompensatedMtuLength(
    double fiber_dl_sec, double act_now, double act_base, double tendon_slack_len, bool eff_cancel_on) {
    if (!eff_cancel_on) return fiber_dl_sec;
    return fiber_dl_sec + 0.049 * tendon_slack_len * (act_now - act_base);
}

inline double evaluateCuneateNeutralReferenceII(
    double L0_norm, double Lp_est, double static_fusimotor_activation, double static_gamma_pps) {
    constexpr double K_SR = 10.4649, K_PR = 0.15, L_0SR = 0.04, L_0PR = 0.76;
    constexpr double L_NSR = 0.0423, L_NPR = 0.89, L_sec = 0.04, X = 0.7, R = 0.46;
    constexpr double a_pow = 0.3, C_L = 1.0, C_S = 0.42;
    constexpr double beta_0_b2 = 0.0822, beta_2_b2 = -0.046, Gamma_2_b2 = 0.0636, G_sec_b2 = 7250.0;
    constexpr double beta_0_ch = 0.0822, beta_2_ch = -0.069, Gamma_2_ch = 0.0954, G_sec_ch = 7250.0;

    const double L_hat  = std::clamp(L0_norm, 0.2, 2.5);
    const double Lp_hat = std::clamp(Lp_est, -20.0, 20.0);
    const double f_s    = std::clamp(static_fusimotor_activation, 0.0, 1.0);
    const double g_s    = std::max(0.0, static_gamma_pps);
    const double f_c    = (g_s * g_s) / (g_s * g_s + 8100.0);

    const double C_asym  = (Lp_hat > 0.0) ? C_L : C_S;
    const double phi_v   = Lp_hat * std::pow(std::sqrt(Lp_hat * Lp_hat + 1e-4), a_pow - 1.0);
    const double Phi_b2  = C_asym * (beta_0_b2 + beta_2_b2 * f_s) * phi_v;
    const double Phi_ch  = C_asym * (beta_0_ch + beta_2_ch * f_c) * phi_v;

    const double spring_disp = L_hat - L_0SR - L_0PR;
    const double damp_disp   = L_hat - L_0SR - R;
    const double T2_hat = (K_SR * (K_PR * spring_disp + Phi_b2 * damp_disp + Gamma_2_b2 * f_s)) / std::max(1.0, K_SR + K_PR + Phi_b2);
    const double Tc_hat = (K_SR * (K_PR * spring_disp + Phi_ch * damp_disp + Gamma_2_ch * f_c)) / std::max(1.0, K_SR + K_PR + Phi_ch);

    const double APbag2  = X * (L_sec / L_0SR) * ((T2_hat / K_SR) - (L_NSR - L_0SR))
                         + (1.0 - X) * (L_sec / L_0PR) * (L_hat - (T2_hat / K_SR) - L_0SR - L_NPR);
    const double APchain = X * (L_sec / L_0SR) * ((Tc_hat / K_SR) - (L_NSR - L_0SR))
                         + (1.0 - X) * (L_sec / L_0PR) * (L_hat - (Tc_hat / K_SR) - L_0SR - L_NPR);
    return G_sec_b2 * APbag2 + G_sec_ch * APchain;
}

} // namespace

HeadNeckNeuralController::HeadNeckNeuralController() {
    constructProperty_desired_rotation_vec(SimTK::Vec3(0.0));
    constructProperty_desired_translation_vec(SimTK::Vec3(0.0));
    constructProperty_w_translation(0.0);
    constructProperty_urgency(0.0);
    constructProperty_trajectory_tau(0.28);
    constructProperty_fc_voluntary(2.15);

    constructProperty_omega_task(7.2);
    constructProperty_k_iso_task(0.0);
    constructProperty_zeta_task(0.95);
    constructProperty_c_grav_task(0.90);
    constructProperty_c_musc_task(0.0);
    constructProperty_c_disc_task(1.90);
    constructProperty_ki_task(2.20);

    constructProperty_omega_shift(11.5);
    constructProperty_zeta_shift(0.80);
    constructProperty_ki_shift(34.0);
    constructProperty_c_ff_shift(2.70);
    constructProperty_k_trans_obs_pos(0.0);
    constructProperty_k_trans_obs_vel(0.0);
    constructProperty_k_shift_obs_pos(0.0);
    constructProperty_k_shift_obs_vel(0.0);
    constructProperty_shift_station_blend(0.0);
    constructProperty_tau_obs_washout(4.0);

    constructProperty_alpha_grav_ton(-1.3163535113570473);
    constructProperty_omega_ton(0.0);
    constructProperty_gamma_musc_ton(-2.0864513226109067);
    constructProperty_c_disc_ton(12.229320117805422);
    constructProperty_p_ton(9.0);
    constructProperty_ki_grav_ton(2.438071927998397);
    constructProperty_c_musc_ki_ton(-2.6259524192422976);
    constructProperty_tau_ton_int(4.0);
    constructProperty_c_ton_schur(0.20);
    constructProperty_tau_ton_schur(1.30);
    constructProperty_beta_ton_schur(0.068);
    constructProperty_c_oto_schur(19.50);
    constructProperty_tau_oto_schur(1.55);

    constructProperty_omega_sc(2.0);
    constructProperty_beta_musc_sc(0.6142932123264432);
    constructProperty_c_disc_sc(-0.06409539922813338);
    constructProperty_c_grav_sc(-0.37112637358140743);
    constructProperty_z_sc(0.0015);
    constructProperty_p_sc(1.65);
    constructProperty_c_omega_p_sc(0.7765445974519647);
    constructProperty_c_musc_p_sc(-0.8208574719982289);
    constructProperty_c_inert_sc(0.43);

    constructProperty_alpha_inert_phas(-5.26547201262638);
    constructProperty_gamma_musc_phas(8.730419464271256);
    constructProperty_c_disc_phas(0.0);
    constructProperty_z_phas(0.002);
    constructProperty_p_phas(1.58);

    constructProperty_oto_reweight_a0_mps2(10.0);
    constructProperty_oto_reweight_tau_s(0.18);
    constructProperty_tau_oto_acc_filt(0.0040);
    constructProperty_rfn_reweight_tau_s(0.60);
    constructProperty_rfn_tilt_sigma_rad(0.022);
    constructProperty_rfn_lin_acc_weight(0.0012);
    constructProperty_rfn_vcr_boost_gain(2.0);
    constructProperty_rfn_ccr_soften_frac(0.35);
    constructProperty_rfn_canal_lead_add_s(0.30);
    constructProperty_rfn_psc_boost_gain(0.0);
    constructProperty_rfn_ccr_damp_boost(1.20);
    constructProperty_rfn_kton_grav_gain(0.0);
    constructProperty_rfn_kton_musc_gain(0.0);
    constructProperty_rfn_dsc_grav_gain(0.0);
    constructProperty_rfn_dsc_musc_gain(0.0);
    constructProperty_rfn_ccr_grav_gain(0.0);
    constructProperty_rfn_ccr_musc_gain(0.0);
    constructProperty_rfn_dccr_grav_gain(0.0);
    constructProperty_rfn_dccr_musc_gain(0.0);
    constructProperty_rfn_ccr_filt_hz(0.0);
    constructProperty_p_sc_fast_pole(250.0);
    constructProperty_phasic_oto_tanh_mps2(16.0);
    constructProperty_phasic_oto_sat_mps2(0.0);
    constructProperty_phasic_torque_sat_nm(0.0);
    constructProperty_phasic_lead_sat_nm(0.0);
    constructProperty_phasic_torque_tanh_nm(0.0);
    constructProperty_highg_oto_knee_mps2(0.0);
    constructProperty_highg_transition_mps2(0.65);
    constructProperty_highg_irr_knee_ratio(1.90);
    constructProperty_highg_phas_pole_boost(0.0);
    constructProperty_highg_phas_sust_floor(0.0);
    constructProperty_highg_p_sc_floor(60.0);
    constructProperty_highg_tau_lead_add_s(0.0);
    constructProperty_highg_sc_gain_boost(0.0);
    constructProperty_highg_brace_phas_suppress(0.0);
    constructProperty_vcr_compliant_share(0.0);

    constructProperty_kappa_ia_local(0.010);
    constructProperty_kappa_ia_synergy(0.005);
    constructProperty_c_disc_ccr(0.4521714799021133);
    constructProperty_gamma_musc_ccr(-0.03034698727900897);
    constructProperty_c_grav_ccr(-0.08946580633592549);
    constructProperty_kappa_obliq_ccr(2.46);
    constructProperty_beta_obliq_ccr(0.018);
    constructProperty_c_schur_obliq_ccr(1.88);
    constructProperty_z_ccr(0.004);
    constructProperty_p_ccr(85.0);
    constructProperty_K_recip_inhib(0.0);
    constructProperty_K_gamma_dyn(0.90);
    constructProperty_K_gamma_stat(0.70);

    constructProperty_kappa_buckle(0.64);
    constructProperty_beta_buckle(0.023);
    constructProperty_beta_buckle_vol(0.004);
    constructProperty_tau_lead_pole(0.021);

    constructProperty_K_gto_ib(0.00045);
    constructProperty_p_gto_ib(150.0);
    constructProperty_thresh_gto_ib(0.50);
    constructProperty_K_gto_vol_suppress(0.85);
    constructProperty_K_renshaw(0.16);
    constructProperty_tau_renshaw(0.022);
    constructProperty_k_act_feedback(0.0);
    constructProperty_K_lig_protective(0.09);
    constructProperty_p_lig_reflex(40.0);

    constructProperty_thresh_spindle_ia(0.50);
    constructProperty_thresh_spindle_ii(0.25);
    constructProperty_thresh_vest_tilt(0.002);
    constructProperty_thresh_vest_scc(0.005);
    constructProperty_thresh_vest_oto(0.005);

    constructProperty_Kp_mahony(0.25);
    constructProperty_Ki_mahony(0.008);
    constructProperty_w_oto_mahony(0.50);
    constructProperty_vs_leak_rate(0.05);
    constructProperty_tau_vel_leak(15.0);
    constructProperty_tau_pos_leak(5.0);
    constructProperty_enable_visual_fusion(true);
    constructProperty_w_visual_mahony(0.85);
    constructProperty_Kp_visual_slip(1.60);
    constructProperty_Kv_visual_parallax(2.40);
    constructProperty_visual_conflict_sigma(0.18);
    constructProperty_enable_eye_head_synergy(false);
    constructProperty_eye_head_deadzone_rad(0.18);
    constructProperty_K_eye_head_synergy(0.85);

    constructProperty_enable_ccr(true);
    constructProperty_enable_ccr_spinal(true);
    constructProperty_enable_ccr_task(true);
    constructProperty_enable_vcr(true);
    constructProperty_enable_vcr_tonic(true);
    constructProperty_enable_vcr_canal(true);
    constructProperty_enable_vcr_phasic(true);
    constructProperty_enable_task_controller(true);
    constructProperty_enable_task_integral(true);
    constructProperty_enable_decoder(true);
    constructProperty_enable_mahony(true);
    constructProperty_enable_left_vestibular(true);
    constructProperty_enable_right_vestibular(true);
    constructProperty_enable_gvs(false);
    constructProperty_enable_efference_cancellation(true);
    constructProperty_enable_fusimotor(true);
    constructProperty_enable_reciprocal_inhibition(true);
    constructProperty_enable_antibuckling(true);
    constructProperty_enable_lead_compensators(true);
    constructProperty_enable_eye_afferents(false);
    constructProperty_enable_gto_reflex(true);
    constructProperty_enable_renshaw(true);
    constructProperty_enable_ligament_reflex(true);
    constructProperty_enable_sensor_noise(false);
    constructProperty_enable_motor_noise(false);
    constructProperty_noise_seed(42);
    constructProperty_noise_scale(1.0);

    constructProperty_baseline_muscle_excitations();
    constructProperty_eps_musc_metric(0.0);
    constructProperty_decoder_tikhonov_eps(1e-8);
    constructProperty_use_tonic_nullspace_posture(false);

    constructProperty_task_station_body("");
    constructProperty_task_station_offset(SimTK::Vec3(0.0));
    constructProperty_commanded_moment_vec(SimTK::Vec3(0.0));
    constructProperty_commanded_force_vec(SimTK::Vec3(0.0));
    constructProperty_enable_gaze_ray_priority(false);
    constructProperty_gaze_ray_local_dir(SimTK::Vec3(1.0, 0.0, 0.0));
    constructProperty_desired_gaze_dir(SimTK::Vec3(1.0, 0.0, 0.0));
    constructProperty_use_dynamically_consistent_osc(false);
    constructProperty_premotor_allocator_mode(4);
    constructProperty_tau_premotor_ode(0.005);
    constructProperty_gamma_premotor_ode(3.0);
    constructProperty_tau_gf_ode(0.005);
    constructProperty_premotor_unilateral_ff_gain(1.0);
    constructProperty_premotor_ff_passes(2);
    constructProperty_enable_premotor_diagnostics(false);

    constructProperty_enable_size_principle_recruitment(false);
    constructProperty_k_size_principle(0.35);
    constructProperty_k_spinovest_pos(0.0);
    constructProperty_d_spinovest_vel(0.0);
    constructProperty_c_spinovest_rfn(0.0);
    constructProperty_tau_spinovest_filt(0.015);
    constructProperty_enable_retic_dynamics(false);
    constructProperty_tau_retic_ode(0.045);
    constructProperty_retic_ccr_compliant_share(0.0);
    constructProperty_d_retic_postural(0.0);

    constructProperty_tau_2a_vn(0.0020);
    constructProperty_tau_2b_cb(0.0030);
    constructProperty_tau_3b_cun(0.0030);
    constructProperty_tau_4a_unc(0.0015);
    constructProperty_tau_4b_thal(0.0130);
    constructProperty_tau_5_mvst(0.0025);
    constructProperty_tau_spindle_ia(0.0010);
    constructProperty_tau_spindle_ii(0.0025);
    constructProperty_tau_7a_alpha(0.0025);
    constructProperty_tau_7b_gamma(0.0025);
    constructProperty_tau_emd_s(0.0);
    constructProperty_alpha_lead_vestib(1.0);
    constructProperty_alpha_lead_mvst(1.0);
    constructProperty_alpha_lead_cb(1.0);
    constructProperty_alpha_lead_motor(1.0);

    constructProperty_gvs_reid_pitch_offset_deg(0.0);
    constructProperty_gvs_posterior_canal_gain(1.38);
    constructProperty_gvs_human_shunt_scale(0.14);
    constructProperty_gvs_cathode_asymmetry(0.12);
    constructProperty_gvs_saturation_mA(5.0);
    constructProperty_gvs_adapt_pole_rad_s(0.25);
    constructProperty_gvs_adapt_zero_rad_s(0.10);
    constructProperty_gvs_fast_pole_rad_s(1000.0);
    constructProperty_gvs_otolith_residual_gain(0.0);
    constructProperty_gvs_waveform_type("step");
    constructProperty_gvs_I_left_mA(0.0);
    constructProperty_gvs_I_right_mA(0.0);
    constructProperty_gvs_t_onset(0.20);
    constructProperty_gvs_t_ramp(0.10);
    constructProperty_gvs_duration(-1.0);
    constructProperty_gvs_sine_freq_hz(1.0);
    constructProperty_gvs_sine_phase_rad(0.0);
    constructProperty_gvs_multisine_freqs_hz();
    constructProperty_gvs_multisine_amps();
    constructProperty_gvs_multisine_phases_rad();
    constructProperty_gvs_table_file("");
    constructProperty_gvs_left_function();
    constructProperty_gvs_right_function();
    constructProperty_gvs_irr_to_reg_norm(0.35);
    constructProperty_vor_dimorphic_irr_share(0.0);
    constructProperty_gvs_vs_dump_rate(0.70);
    constructProperty_w_prop_mahony(1.0);
    constructProperty_enable_auditory_fusion(false);
    constructProperty_w_auditory_mahony(0.45);
    constructProperty_auditory_conflict_sigma(0.30);

    constructProperty_enable_cerebellar_adaptation(false);
    constructProperty_enable_cerebellar_plasticity(true);
    constructProperty_enable_cerebellar_output(true);
    constructProperty_enable_brainstem_consolidation(true);
    constructProperty_tau_adapt_eligibility(0.050);
    constructProperty_tau_adapt_cortex(15.0);
    constructProperty_tau_adapt_consolidation(90.0);
    constructProperty_adapt_weight_limit(4.0);
    constructProperty_adapt_teaching_gain(1.0);

    // Anatomical semicircular canal plane normals in skull frame (exact Della Santina et al., 2005 axial vectors)
    rebuildCanalProjectionMatrices();

    const double reg_gain = 2.83, reg_t1 = 0.0175, reg_t2 = 0.0027, reg_tc = 5.7;
    canal_filter_parameters[0].denominator_constant_a0 = 1.0 / (reg_tc * reg_t2);
    canal_filter_parameters[0].denominator_linear_a1   = 1.0 / reg_tc + 1.0 / reg_t2;
    canal_filter_parameters[0].numerator_zero_b1       = 1.0 / reg_t1;
    canal_filter_parameters[0].direct_feedthrough_d    = reg_gain;
    canal_filter_parameters[0].state_space_output_c0   = -reg_gain * canal_filter_parameters[0].denominator_constant_a0;
    canal_filter_parameters[0].state_space_output_c1   = reg_gain * (canal_filter_parameters[0].numerator_zero_b1 - canal_filter_parameters[0].denominator_linear_a1);

    const double irr_gain = 27.09, irr_t1 = 0.03, irr_t2 = 0.0006, irr_tc = 5.7;
    canal_filter_parameters[1].denominator_constant_a0 = 1.0 / (irr_tc * irr_t2);
    canal_filter_parameters[1].denominator_linear_a1   = 1.0 / irr_tc + 1.0 / irr_t2;
    canal_filter_parameters[1].numerator_zero_b1       = 1.0 / irr_t1;
    canal_filter_parameters[1].direct_feedthrough_d    = irr_gain;
    canal_filter_parameters[1].state_space_output_c0   = -irr_gain * canal_filter_parameters[1].denominator_constant_a0;
    canal_filter_parameters[1].state_space_output_c1   = irr_gain * (canal_filter_parameters[1].numerator_zero_b1 - canal_filter_parameters[1].denominator_linear_a1);
}

void HeadNeckNeuralController::rebuildCanalProjectionMatrices() const {
    // Exact Della Santina et al. (2005) excitatory canal unit normals in OpenSim ISB (+X ant, +Y sup, +Z right).
    // Rows 0=Anterior, 1=Posterior, 2=Horizontal. Right ear relates to Left ear via axial-vector sagittal
    // reflection diag(-1, -1, +1) so physical rotation preserves push-pull signs AND bilateral GVS sums cleanly.
    const SimTK::Mat33 P_L_reid(
        -0.58930,  0.17655, -0.78839,
        -0.69432, -0.27042,  0.66693,
        -0.32269,  0.94573,  0.03837);
    const SimTK::Mat33 P_R_reid(
         0.58930, -0.17655, -0.78839,
         0.69432,  0.27042,  0.66693,
         0.32269, -0.94573,  0.03837);
    const double reid_deg = get_gvs_reid_pitch_offset_deg();
    if (std::abs(reid_deg) > 1e-12) {
        const SimTK::Rotation R_skull_from_reid(reid_deg * (SimTK::Pi / 180.0), SimTK::ZAxis);
        left_canal_projection_matrix  = P_L_reid * (~R_skull_from_reid.asMat33());
        right_canal_projection_matrix = P_R_reid * (~R_skull_from_reid.asMat33());
    } else {
        left_canal_projection_matrix  = P_L_reid;
        right_canal_projection_matrix = P_R_reid;
    }
    left_canal_inverse_matrix  = left_canal_projection_matrix.invert();
    right_canal_inverse_matrix = right_canal_projection_matrix.invert();
}

void HeadNeckNeuralController::evaluateGvsRawCurrents(double t, double& out_I_left_mA, double& out_I_right_mA) const {
    if (!get_enable_gvs()) {
        out_I_left_mA = 0.0;
        out_I_right_mA = 0.0;
        return;
    }

    const bool has_fn_L = (getProperty_gvs_left_function().size() > 0);
    const bool has_fn_R = (getProperty_gvs_right_function().size() > 0);
    std::string mode = get_gvs_waveform_type();
    for (char& ch : mode) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));

    if (mode == "function" || has_fn_L || has_fn_R) {
        SimTK::Vector tv(1, t);
        out_I_left_mA  = has_fn_L ? get_gvs_left_function().calcValue(tv)  : 0.0;
        out_I_right_mA = has_fn_R ? get_gvs_right_function().calcValue(tv) : 0.0;
        return;
    }

    if (mode == "table") {
        const std::string& path = get_gvs_table_file();
        if (path != gvs_table_cache.loaded_path) {
            gvs_table_cache = GvsTableCache{};
            gvs_table_cache.loaded_path = path;
            if (!path.empty()) {
                std::ifstream ifs(path);
                if (ifs.is_open()) {
                    std::string line;
                    bool in_sto_header = false;
                    while (std::getline(ifs, line)) {
                        std::string trimmed = line;
                        const size_t first = trimmed.find_first_not_of(" \t\r\n");
                        if (first == std::string::npos) continue;
                        trimmed = trimmed.substr(first);
                        if (trimmed[0] == '#' || trimmed[0] == '%') continue;
                        std::string lower_line = trimmed;
                        for (char& ch : lower_line) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
                        if (lower_line.rfind("endheader", 0) == 0) {
                            in_sto_header = false;
                            continue;
                        }
                        if (in_sto_header || lower_line.rfind("version=", 0) == 0 || lower_line.rfind("nrows=", 0) == 0 ||
                            lower_line.rfind("ncolumns=", 0) == 0 || lower_line.rfind("indegrees=", 0) == 0) {
                            in_sto_header = true;
                            continue;
                        }
                        for (char& ch : trimmed) {
                            if (ch == ',' || ch == ';') ch = ' ';
                        }
                        std::istringstream iss(trimmed);
                        std::vector<double> cols;
                        double val = 0.0;
                        while (iss >> val) cols.push_back(val);
                        if (cols.size() >= 3) {
                            gvs_table_cache.two_channel = true;
                            gvs_table_cache.t.push_back(cols[0]);
                            gvs_table_cache.i_left.push_back(cols[1]);
                            gvs_table_cache.i_right.push_back(cols[2]);
                        } else if (cols.size() == 2 && !gvs_table_cache.two_channel) {
                            gvs_table_cache.t.push_back(cols[0]);
                            gvs_table_cache.i_left.push_back(cols[1]);
                            gvs_table_cache.i_right.push_back(cols[1]);
                        }
                    }
                    gvs_table_cache.valid = (gvs_table_cache.t.size() >= 2);
                }
            }
        }
        if (!gvs_table_cache.valid) {
            out_I_left_mA = 0.0;
            out_I_right_mA = 0.0;
            return;
        }
        const auto& tv = gvs_table_cache.t;
        if (t < tv.front() || t > tv.back()) {
            out_I_left_mA = 0.0;
            out_I_right_mA = 0.0;
            return;
        }
        auto it = std::lower_bound(tv.begin(), tv.end(), t);
        size_t idx1 = static_cast<size_t>(std::distance(tv.begin(), it));
        if (idx1 == 0) idx1 = 1;
        if (idx1 >= tv.size()) idx1 = tv.size() - 1;
        const size_t idx0 = idx1 - 1;
        const double dt_seg = std::max(1e-12, tv[idx1] - tv[idx0]);
        const double alpha_t = std::clamp((t - tv[idx0]) / dt_seg, 0.0, 1.0);
        const double val_L = (1.0 - alpha_t) * gvs_table_cache.i_left[idx0]  + alpha_t * gvs_table_cache.i_left[idx1];
        const double val_R = (1.0 - alpha_t) * gvs_table_cache.i_right[idx0] + alpha_t * gvs_table_cache.i_right[idx1];
        if (gvs_table_cache.two_channel) {
            out_I_left_mA  = val_L;
            out_I_right_mA = val_R;
        } else {
            out_I_left_mA  = val_L * get_gvs_I_left_mA();
            out_I_right_mA = val_R * get_gvs_I_right_mA();
        }
        return;
    }

    const double t_on   = get_gvs_t_onset();
    const double t_ramp = std::max(0.0, get_gvs_t_ramp());
    const double dur    = get_gvs_duration();
    if (t <= t_on) {
        out_I_left_mA = 0.0;
        out_I_right_mA = 0.0;
        return;
    }
    double env = 1.0;
    if (t_ramp > 1e-9 && t < t_on + t_ramp) {
        const double u = (t - t_on) / t_ramp;
        env = 0.5 * (1.0 - std::cos(SimTK::Pi * u));
    }
    if (dur > 0.0) {
        const double t_off = t_on + dur;
        if (t >= t_off + t_ramp) {
            out_I_left_mA = 0.0;
            out_I_right_mA = 0.0;
            return;
        }
        if (t >= t_off) {
            if (t_ramp <= 1e-9) {
                out_I_left_mA = 0.0;
                out_I_right_mA = 0.0;
                return;
            }
            const double u_off = (t - t_off) / t_ramp;
            env *= 0.5 * (1.0 + std::cos(SimTK::Pi * u_off));
        }
    }

    double wave = 1.0;
    if (mode == "sine") {
        const double freq = get_gvs_sine_freq_hz();
        const double ph   = get_gvs_sine_phase_rad();
        wave = std::sin(2.0 * SimTK::Pi * freq * (t - t_on) + ph);
    } else if (mode == "multisine") {
        const int n_freq = getProperty_gvs_multisine_freqs_hz().size();
        const int n_amps = getProperty_gvs_multisine_amps().size();
        const int n_phs  = getProperty_gvs_multisine_phases_rad().size();
        wave = 0.0;
        if (n_freq > 0) {
            const double inv_sqrt_n = 1.0 / std::sqrt(static_cast<double>(n_freq));
            const double t_rel = t - t_on;
            for (int k = 0; k < n_freq; ++k) {
                const double fk  = get_gvs_multisine_freqs_hz(k);
                const double ak  = (k < n_amps) ? get_gvs_multisine_amps(k) : inv_sqrt_n;
                const double phk = (k < n_phs) ? get_gvs_multisine_phases_rad(k)
                                               : (-SimTK::Pi * static_cast<double>(k * (k + 1)) / static_cast<double>(n_freq));
                wave += ak * std::sin(2.0 * SimTK::Pi * fk * t_rel + phk);
            }
        }
    }
    const double mod = env * wave;
    out_I_left_mA  = mod * get_gvs_I_left_mA();
    out_I_right_mA = mod * get_gvs_I_right_mA();
}

double HeadNeckNeuralController::shapeGvsEarCurrent(double I_raw_mA) const {
    if (std::abs(I_raw_mA) < 1e-15) return 0.0;
    const double alpha = std::clamp(get_gvs_cathode_asymmetry(), 0.0, 0.5);
    const double asym_I = (1.0 + alpha * std::tanh(I_raw_mA / 0.10)) * I_raw_mA;
    const double I_max = get_gvs_saturation_mA();
    return (I_max > 1e-6) ? (I_max * std::tanh(asym_I / I_max)) : asym_I;
}

void HeadNeckNeuralController::evaluateGvsEarOutputs(
    const SimTK::State& state, int ear, double I_tilde_mA, double& out_y_reg_spks, double& out_y_irr_spks,
    double* d_adp, double* d_reg_s1, double* d_reg_s2, double* d_irr_s1, double* d_irr_s2) const
{
    const double x_adp = state_variable_gvs_adp[ear]    ? state_variable_gvs_adp[ear]->getValue(state)    : 0.0;
    const double r1    = state_variable_gvs_reg[ear][0] ? state_variable_gvs_reg[ear][0]->getValue(state) : 0.0;
    const double r2    = state_variable_gvs_reg[ear][1] ? state_variable_gvs_reg[ear][1]->getValue(state) : 0.0;
    const double i1    = state_variable_gvs_irr[ear][0] ? state_variable_gvs_irr[ear][0]->getValue(state) : 0.0;
    const double i2    = state_variable_gvs_irr[ear][1] ? state_variable_gvs_irr[ear][1]->getValue(state) : 0.0;

    const double p_adp = get_gvs_adapt_pole_rad_s();
    const double z_adp = std::max(0.0, get_gvs_adapt_zero_rad_s());
    double u_adp = I_tilde_mA;
    if (p_adp > 1e-6) {
        u_adp = I_tilde_mA + (z_adp / p_adp - 1.0) * x_adp;
        if (d_adp) *d_adp = p_adp * (I_tilde_mA - x_adp);
    } else if (d_adp) {
        *d_adp = -1.0 * x_adp;
    }

    const double p_fast = std::clamp(get_gvs_fast_pole_rad_s(), 100.0, 5000.0);

    // Kwan et al. (2019) Regular SCC: H_reg(s) = 98 (s+26)(s+188) / ((s+47)(s+2578)) clamped at p_fast
    const double k_reg = 98.0 * (p_fast / 2578.0);
    const double w_reg1 = u_adp + (26.0 / 47.0 - 1.0) * r1;
    out_y_reg_spks = k_reg * (w_reg1 + (188.0 / p_fast - 1.0) * r2);
    if (d_reg_s1) *d_reg_s1 = 47.0 * (u_adp - r1);
    if (d_reg_s2) *d_reg_s2 = p_fast * (w_reg1 - r2);

    // Kwan et al. (2019) Irregular SCC: H_irr(s) = 418 (s+12)(s+136) / ((s+18)(s+2739)) clamped at p_fast
    const double k_irr = 418.0 * (p_fast / 2739.0);
    const double w_irr1 = u_adp + (12.0 / 18.0 - 1.0) * i1;
    out_y_irr_spks = k_irr * (w_irr1 + (136.0 / p_fast - 1.0) * i2);
    if (d_irr_s1) *d_irr_s1 = 18.0 * (u_adp - i1);
    if (d_irr_s2) *d_irr_s2 = p_fast * (w_irr1 - i2);
}

void HeadNeckNeuralController::evaluateBilateralCanalAfferents(
    const SimTK::State& state, double reg_out[6], double irr_out[6],
    bool compute_irregular, bool use_snoise, double noise_time, double s_scale,
    bool set_canal_derivatives) const
{
    const SimTK::Vec3 omega_skull_H = computeSkullBodyAngularVelocity(*cached_skull, state);
    const SimTK::Vec3 r_proj = right_canal_projection_matrix * omega_skull_H;
    const SimTK::Vec3 l_proj = left_canal_projection_matrix  * omega_skull_H;
    const double canal_in[6] = { r_proj[0], r_proj[1], r_proj[2], l_proj[0], l_proj[1], l_proj[2] };

    constexpr double reg_passband_gain = 2.83 * (0.0027 / 0.0175);  // 0.4366285714
    constexpr double irr_passband_gain = 27.09 * (0.0006 / 0.0300); // 0.5418000000

    for (int ci = 0; ci < 6; ++ci) {
        irr_out[ci] = 0.0;
        {
            const auto& cp0 = canal_filter_parameters[0];
            const double x0 = state_variable_semicircular_canal[ci][0][0]->getValue(state);
            const double x1 = state_variable_semicircular_canal[ci][0][1]->getValue(state);
            if (set_canal_derivatives) {
                state_variable_semicircular_canal[ci][0][0]->setDerivative(state, x1);
                state_variable_semicircular_canal[ci][0][1]->setDerivative(state, canal_in[ci] - cp0.denominator_linear_a1 * x1 - cp0.denominator_constant_a0 * x0);
            }
            double y0 = cp0.state_space_output_c0 * x0 + cp0.state_space_output_c1 * x1 + cp0.direct_feedthrough_d * canal_in[ci];
            if (use_snoise) applyVestibularCanalNoise(y0, reg_passband_gain, ci, 0.010, 0.025, noise_time, s_scale);
            reg_out[ci] = y0;
        }
        if (compute_irregular || set_canal_derivatives) {
            const auto& cp1 = canal_filter_parameters[1];
            const double x0 = state_variable_semicircular_canal[ci][1][0]->getValue(state);
            const double x1 = state_variable_semicircular_canal[ci][1][1]->getValue(state);
            if (set_canal_derivatives) {
                state_variable_semicircular_canal[ci][1][0]->setDerivative(state, x1);
                state_variable_semicircular_canal[ci][1][1]->setDerivative(state, canal_in[ci] - cp1.denominator_linear_a1 * x1 - cp1.denominator_constant_a0 * x0);
            }
            if (compute_irregular) {
                double y1 = cp1.state_space_output_c0 * x0 + cp1.state_space_output_c1 * x1 + cp1.direct_feedthrough_d * canal_in[ci];
                if (use_snoise) applyVestibularCanalNoise(y1, irr_passband_gain, 6 + ci, 0.020, 0.050, noise_time, s_scale);
                irr_out[ci] = y1;
            }
        }
    }

    if (get_enable_gvs()) {
        double I_L_raw = 0.0, I_R_raw = 0.0;
        evaluateGvsRawCurrents(state.getTime(), I_L_raw, I_R_raw);
        const double I_tilde[2] = { shapeGvsEarCurrent(I_R_raw), shapeGvsEarCurrent(I_L_raw) }; // 0=Right, 1=Left
        double y_reg_spks[2] = {0.0, 0.0}, y_irr_spks[2] = {0.0, 0.0};
        for (int ear = 0; ear < 2; ++ear) {
            double da = 0.0, dr1 = 0.0, dr2 = 0.0, di1 = 0.0, di2 = 0.0;
            evaluateGvsEarOutputs(
                state, ear, I_tilde[ear], y_reg_spks[ear], y_irr_spks[ear],
                set_canal_derivatives ? &da  : nullptr,
                set_canal_derivatives ? &dr1 : nullptr,
                set_canal_derivatives ? &dr2 : nullptr,
                set_canal_derivatives ? &di1 : nullptr,
                set_canal_derivatives ? &di2 : nullptr);
            if (set_canal_derivatives) {
                state_variable_gvs_adp[ear]->setDerivative(state, da);
                state_variable_gvs_reg[ear][0]->setDerivative(state, dr1);
                state_variable_gvs_reg[ear][1]->setDerivative(state, dr2);
                state_variable_gvs_irr[ear][0]->setDerivative(state, di1);
                state_variable_gvs_irr[ear][1]->setDerivative(state, di2);
            }
        }
        const double G_p = std::max(0.0, get_gvs_posterior_canal_gain());
        const double w_c[3] = { 1.0, G_p, 1.0 };
        const double scale = std::max(0.0, get_gvs_human_shunt_scale()) * (SimTK::Pi / 180.0);
        const double irr_scale = scale * std::max(0.0, get_gvs_irr_to_reg_norm());
        for (int c = 0; c < 3; ++c) {
            reg_out[c]     += scale * w_c[c] * y_reg_spks[0];
            reg_out[3 + c] += scale * w_c[c] * y_reg_spks[1];
            if (compute_irregular) {
                irr_out[c]     += irr_scale * w_c[c] * y_irr_spks[0];
                irr_out[3 + c] += irr_scale * w_c[c] * y_irr_spks[1];
            }
        }
    } else if (set_canal_derivatives) {
        for (int ear = 0; ear < 2; ++ear) {
            if (state_variable_gvs_adp[ear])    state_variable_gvs_adp[ear]->setDerivative(state, -10.0 * state_variable_gvs_adp[ear]->getValue(state));
            if (state_variable_gvs_reg[ear][0]) state_variable_gvs_reg[ear][0]->setDerivative(state, -10.0 * state_variable_gvs_reg[ear][0]->getValue(state));
            if (state_variable_gvs_reg[ear][1]) state_variable_gvs_reg[ear][1]->setDerivative(state, -10.0 * state_variable_gvs_reg[ear][1]->getValue(state));
            if (state_variable_gvs_irr[ear][0]) state_variable_gvs_irr[ear][0]->setDerivative(state, -10.0 * state_variable_gvs_irr[ear][0]->getValue(state));
            if (state_variable_gvs_irr[ear][1]) state_variable_gvs_irr[ear][1]->setDerivative(state, -10.0 * state_variable_gvs_irr[ear][1]->getValue(state));
        }
    }

    if (!get_enable_right_vestibular()) {
        for (int c = 0; c < 3; ++c) {
            reg_out[c] = 0.0;
            irr_out[c] = 0.0;
        }
    }
    if (!get_enable_left_vestibular()) {
        for (int c = 3; c < 6; ++c) {
            reg_out[c] = 0.0;
            irr_out[c] = 0.0;
        }
    }
}

SimTK::Vec3 HeadNeckNeuralController::getDbgGvsCurrentsMA(const SimTK::State& state) const {
    if (!get_enable_gvs()) return SimTK::Vec3(0.0);
    double iL = 0.0, iR = 0.0;
    evaluateGvsRawCurrents(state.getTime(), iL, iR);
    return SimTK::Vec3(iL, iR, 0.5 * (iL - iR));
}

SimTK::Vec3 HeadNeckNeuralController::getDbgGvsOmegaRegHead(const SimTK::State& state) const {
    if (!get_enable_gvs()) return SimTK::Vec3(0.0);
    if (!is_initialized) initializeGeometryAndBaseline(state);
    double iL = 0.0, iR = 0.0;
    evaluateGvsRawCurrents(state.getTime(), iL, iR);
    const double I_tilde[2] = { shapeGvsEarCurrent(iR), shapeGvsEarCurrent(iL) };
    double y_reg[2] = {0.0, 0.0}, y_irr[2] = {0.0, 0.0};
    evaluateGvsEarOutputs(state, 0, I_tilde[0], y_reg[0], y_irr[0]);
    evaluateGvsEarOutputs(state, 1, I_tilde[1], y_reg[1], y_irr[1]);
    const double yr = get_enable_right_vestibular() ? y_reg[0] : 0.0;
    const double yl = get_enable_left_vestibular()  ? y_reg[1] : 0.0;
    constexpr double reg_passband_gain = 2.83 * (0.0027 / 0.0175);
    const double G_p = std::max(0.0, get_gvs_posterior_canal_gain());
    const SimTK::Vec3 w_c(1.0, G_p, 1.0);
    const double scale = std::max(0.0, get_gvs_human_shunt_scale()) * (SimTK::Pi / 180.0);
    return (0.5 * scale / reg_passband_gain) * (
        right_canal_inverse_matrix * (yr * w_c) +
        left_canal_inverse_matrix  * (yl * w_c));
}

SimTK::Vec3 HeadNeckNeuralController::getDbgGvsOmegaIrrHead(const SimTK::State& state) const {
    if (!get_enable_gvs()) return SimTK::Vec3(0.0);
    if (!is_initialized) initializeGeometryAndBaseline(state);
    double iL = 0.0, iR = 0.0;
    evaluateGvsRawCurrents(state.getTime(), iL, iR);
    const double I_tilde[2] = { shapeGvsEarCurrent(iR), shapeGvsEarCurrent(iL) };
    double y_reg[2] = {0.0, 0.0}, y_irr[2] = {0.0, 0.0};
    evaluateGvsEarOutputs(state, 0, I_tilde[0], y_reg[0], y_irr[0]);
    evaluateGvsEarOutputs(state, 1, I_tilde[1], y_reg[1], y_irr[1]);
    const double yi_r = get_enable_right_vestibular() ? y_irr[0] : 0.0;
    const double yi_l = get_enable_left_vestibular()  ? y_irr[1] : 0.0;
    constexpr double irr_passband_gain = 27.09 * (0.0006 / 0.0300);
    const double G_p = std::max(0.0, get_gvs_posterior_canal_gain());
    const SimTK::Vec3 w_c(1.0, G_p, 1.0);
    const double scale = std::max(0.0, get_gvs_human_shunt_scale()) * (SimTK::Pi / 180.0) * std::max(0.0, get_gvs_irr_to_reg_norm());
    return (0.5 * scale / irr_passband_gain) * (
        right_canal_inverse_matrix * (yi_r * w_c) +
        left_canal_inverse_matrix  * (yi_l * w_c));
}

SimTK::Vec3 HeadNeckNeuralController::getVestibularAngularVelocity(const SimTK::State& state) const {
    const double wx = state_variable_luen_omega[0] ? state_variable_luen_omega[0]->getValue(state) : getStateVariableValue(state, "luen_omega_x");
    const double wy = state_variable_luen_omega[1] ? state_variable_luen_omega[1]->getValue(state) : getStateVariableValue(state, "luen_omega_y");
    const double wz = state_variable_luen_omega[2] ? state_variable_luen_omega[2]->getValue(state) : getStateVariableValue(state, "luen_omega_z");
    return SimTK::Vec3(wx, wy, wz);
}

SimTK::Vec3 HeadNeckNeuralController::getFusedVestibularOmegaHead(const SimTK::State& state) const {
    if (!is_initialized) {
        initializeGeometryAndBaseline(state);
    }
    if (!cached_skull || !state_variable_luen_omega[0] || !state_variable_vs_omega[0] || !state_variable_semicircular_canal[0][0][0]) {
        return getVestibularAngularVelocity(state);
    }
    double reg_out[6] = {0.0}, irr_out[6] = {0.0};
    constexpr double reg_canal_t1 = 0.0175, reg_canal_t2 = 0.0027;
    constexpr double reg_passband_gain = 2.83 * (reg_canal_t2 / reg_canal_t1);
    constexpr double luen_c_ft = reg_canal_t2 / reg_canal_t1;
    constexpr double luen_c_sw = 1.0 - luen_c_ft;
    const bool use_snoise = get_enable_sensor_noise() && (get_noise_scale() > 1e-9);
    const double s_scale  = use_snoise ? std::max(0.0, get_noise_scale()) : 0.0;
    if (use_snoise) {
        noise_bank.ensureCapacity(state.getTime(), get_noise_seed(), std::max(1, static_cast<int>(active_muscle_indices.size())), get_enable_gto_reflex());
    }
    const double w_dim = std::clamp(get_vor_dimorphic_irr_share(), 0.0, 0.5);
    const bool use_dim = (w_dim > 1e-9);
    evaluateBilateralCanalAfferents(state, reg_out, irr_out, use_dim, use_snoise, state.getTime(), s_scale, false);
    const SimTK::Vec3 reg_omega_raw = (0.5 / reg_passband_gain) * (
        right_canal_inverse_matrix * SimTK::Vec3(reg_out[0], reg_out[1], reg_out[2]) +
        left_canal_inverse_matrix  * SimTK::Vec3(reg_out[3], reg_out[4], reg_out[5]));
    SimTK::Vec3 irr_omega_raw(0.0);
    if (use_dim) {
        constexpr double irr_passband_gain = 27.09 * (0.0006 / 0.0300);
        irr_omega_raw = (0.5 / irr_passband_gain) * (
            right_canal_inverse_matrix * SimTK::Vec3(irr_out[0], irr_out[1], irr_out[2]) +
            left_canal_inverse_matrix  * SimTK::Vec3(irr_out[3], irr_out[4], irr_out[5]));
    }
    SimTK::Vec3 fused_H(0.0);
    for (int i = 0; i < 3; ++i) {
        const double ls = state_variable_luen_omega[i]->getValue(state);
        const double vs = state_variable_vs_omega[i]->getValue(state);
        const double luen_i = luen_c_sw * ls + luen_c_ft * reg_omega_raw[i];
        fused_H[i] = (use_dim ? ((1.0 - w_dim) * luen_i + w_dim * irr_omega_raw[i]) : luen_i) + vs;
    }
    return fused_H;
}

SimTK::Vec3 HeadNeckNeuralController::getMahonyRotationVector(const SimTK::State& state) const {
    if (!get_enable_mahony()) return SimTK::Vec3(0.0);
    double q0 = state_variable_observer_quaternion[0] ? state_variable_observer_quaternion[0]->getValue(state) : getStateVariableValue(state, "obs_q0");
    double q1 = state_variable_observer_quaternion[1] ? state_variable_observer_quaternion[1]->getValue(state) : getStateVariableValue(state, "obs_q1");
    double q2 = state_variable_observer_quaternion[2] ? state_variable_observer_quaternion[2]->getValue(state) : getStateVariableValue(state, "obs_q2");
    double q3 = state_variable_observer_quaternion[3] ? state_variable_observer_quaternion[3]->getValue(state) : getStateVariableValue(state, "obs_q3");
    const double qn = std::sqrt(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3);
    if (qn > 1e-6) { q0 /= qn; q1 /= qn; q2 /= qn; q3 /= qn; }
    SimTK::Rotation R_est_HW(SimTK::Quaternion(q0, q1, q2, q3));
    const SimTK::Mat33 R_delta = R_est_HW.asMat33() * (~baseline_R_head_to_world.asMat33());
    return logSO3(R_delta);
}

SimTK::Vec3 HeadNeckNeuralController::getMahonyAngularVelocity(const SimTK::State&) const {
    return get_enable_mahony() ? mahony_omega_cached : SimTK::Vec3(0.0);
}

SimTK::Vec3 HeadNeckNeuralController::getCuneateRotationVector(const SimTK::State& state) const {
    if (!state_variable_cuneate_rot[0]) return cuneate_posture_rotvec;
    return SimTK::Vec3(
        state_variable_cuneate_rot[0]->getValue(state),
        state_variable_cuneate_rot[1]->getValue(state),
        state_variable_cuneate_rot[2]->getValue(state));
}

SimTK::Vec3 HeadNeckNeuralController::getCuneateShiftVector(const SimTK::State& state) const {
    if (!state_variable_cuneate_shift[0]) return cuneate_posture_shift_m;
    const SimTK::Vec3 xf(
        state_variable_cuneate_shift[0]->getValue(state),
        state_variable_cuneate_shift[1]->getValue(state),
        state_variable_cuneate_shift[2]->getValue(state));
    return (xf.normSqr() > 1e-20) ? xf : cuneate_posture_shift_m;
}

SimTK::Vec3 HeadNeckNeuralController::getObserverPositionVector(const SimTK::State& state) const {
    if (!get_enable_mahony()) return SimTK::Vec3(0.0);
    return SimTK::Vec3(
        state_variable_observer_position[0] ? state_variable_observer_position[0]->getValue(state) : getStateVariableValue(state, "obs_px"),
        state_variable_observer_position[1] ? state_variable_observer_position[1]->getValue(state) : getStateVariableValue(state, "obs_py"),
        state_variable_observer_position[2] ? state_variable_observer_position[2]->getValue(state) : getStateVariableValue(state, "obs_pz"));
}

SimTK::Vec3 HeadNeckNeuralController::getObserverVelocityVector(const SimTK::State& state) const {
    if (!get_enable_mahony()) return SimTK::Vec3(0.0);
    return SimTK::Vec3(
        state_variable_observer_velocity[0] ? state_variable_observer_velocity[0]->getValue(state) : getStateVariableValue(state, "obs_vx"),
        state_variable_observer_velocity[1] ? state_variable_observer_velocity[1]->getValue(state) : getStateVariableValue(state, "obs_vy"),
        state_variable_observer_velocity[2] ? state_variable_observer_velocity[2]->getValue(state) : getStateVariableValue(state, "obs_vz"));
}

SimTK::Vec3 HeadNeckNeuralController::getDbgVolTorque(const SimTK::State& state) const {
    SimTK::Vec3 v = dbg_last_vol_torque;
    if (get_enable_gaze_ray_priority() && cached_skull) {
        SimTK::Vec3 s0 = get_gaze_ray_local_dir();
        if (s0.normSqr() > 1e-12) {
            s0 = s0.normalize();
            const SimTK::Mat33 R_sk_A = (~cached_R_A0_W) * cached_skull->getTransformInGround(state).R().asMat33();
            const SimTK::Vec3 s_now = (R_sk_A * s0).normalize();
            v -= (~s_now * v) * s_now;
        }
    }
    return v;
}

void HeadNeckNeuralController::extendAddToSystem(SimTK::MultibodySystem& system) const {
    Super::extendAddToSystem(system);
    for (int ci = 0; ci < 6; ++ci)
        for (int fi = 0; fi < 2; ++fi)
            for (int si = 0; si < 2; ++si)
                addStateVariable("canal_" + std::to_string(ci) + "_filter_" + std::to_string(fi) + "_state_" + std::to_string(si), SimTK::Stage::Velocity);
    static const char* kGvsEar[2] = {"r", "l"};
    for (int ear = 0; ear < 2; ++ear) {
        const std::string es(kGvsEar[ear]);
        addStateVariable("gvs_adp_" + es, SimTK::Stage::Velocity);
        addStateVariable("gvs_reg_s1_" + es, SimTK::Stage::Velocity);
        addStateVariable("gvs_reg_s2_" + es, SimTK::Stage::Velocity);
        addStateVariable("gvs_irr_s1_" + es, SimTK::Stage::Velocity);
        addStateVariable("gvs_irr_s2_" + es, SimTK::Stage::Velocity);
    }

    static const char* kAx[3] = {"x", "y", "z"};
    for (int i = 0; i < 3; ++i) {
        const std::string ax(kAx[i]);
        addStateVariable("traj_rot_" + ax, SimTK::Stage::Velocity);
        addStateVariable("traj_vel_" + ax, SimTK::Stage::Velocity);
        addStateVariable("traj_acc_" + ax, SimTK::Stage::Velocity);
        addStateVariable("traj_pos_" + ax, SimTK::Stage::Velocity);
        addStateVariable("traj_tvel_" + ax, SimTK::Stage::Velocity);
        addStateVariable("traj_tacc_" + ax, SimTK::Stage::Velocity);
        addStateVariable("rot_err_int_" + ax, SimTK::Stage::Velocity);
        addStateVariable("shift_err_int_" + ax, SimTK::Stage::Velocity);
        addStateVariable("vol_filt_pos_" + ax, SimTK::Stage::Velocity);
        addStateVariable("vol_filt_vel_" + ax, SimTK::Stage::Velocity);
        addStateVariable("vol_shift_filt_pos_" + ax, SimTK::Stage::Velocity);
        addStateVariable("vol_shift_filt_vel_" + ax, SimTK::Stage::Velocity);
        addStateVariable("luen_omega_" + ax, SimTK::Stage::Velocity);
        addStateVariable("vs_omega_" + ax, SimTK::Stage::Velocity);
        addStateVariable("cuneate_rot_" + ax, SimTK::Stage::Velocity);
        addStateVariable("cuneate_shift_" + ax, SimTK::Stage::Velocity);
        addStateVariable("obs_pos_wash_" + ax, SimTK::Stage::Velocity);
        addStateVariable("obs_vel_wash_" + ax, SimTK::Stage::Velocity);
        addStateVariable("otolith_reg_adapt_" + ax, SimTK::Stage::Velocity);
        addStateVariable("otolith_reg_state_" + ax, SimTK::Stage::Velocity);
        addStateVariable("otolith_irr_adapt_" + ax, SimTK::Stage::Velocity);
        addStateVariable("otolith_irr_state_" + ax, SimTK::Stage::Velocity);
        addStateVariable("luen_otolith_" + ax, SimTK::Stage::Velocity);
        addStateVariable("luen_otolith_adapt_" + ax, SimTK::Stage::Velocity);
        addStateVariable("obs_v" + ax, SimTK::Stage::Velocity);
        addStateVariable("obs_p" + ax, SimTK::Stage::Velocity);
        addStateVariable("ton_state_" + ax, SimTK::Stage::Velocity);
        addStateVariable("ton_vel_" + ax, SimTK::Stage::Velocity);
        addStateVariable("ton_int_" + ax, SimTK::Stage::Velocity);
        addStateVariable("ton_sg_" + ax, SimTK::Stage::Velocity);
        addStateVariable("oto_sg1_" + ax, SimTK::Stage::Velocity);
        addStateVariable("oto_sg2_" + ax, SimTK::Stage::Velocity);
        addStateVariable("oto_sg3_" + ax, SimTK::Stage::Velocity);
        addStateVariable("sc_state_" + ax, SimTK::Stage::Velocity);
        addStateVariable("sc_vel_" + ax, SimTK::Stage::Velocity);
        addStateVariable("phas_state_" + ax, SimTK::Stage::Velocity);
        addStateVariable("phas_vel_" + ax, SimTK::Stage::Velocity);
        addStateVariable("cb_grav_adapt_" + ax, SimTK::Stage::Velocity);
        addStateVariable("oto_vel_track_" + ax, SimTK::Stage::Velocity);
        addStateVariable("rfn_tilt_vec_" + ax, SimTK::Stage::Velocity);
        addStateVariable("synergy_xi_" + ax, SimTK::Stage::Velocity);
        addStateVariable("spinovest_vel_" + ax, SimTK::Stage::Velocity);
        addStateVariable("rfn_ccr_f0_" + ax, SimTK::Stage::Velocity);
        addStateVariable("rfn_ccr_f1_" + ax, SimTK::Stage::Velocity);
        addStateVariable("rfn_tr_xi_" + ax, SimTK::Stage::Velocity);
        addStateVariable("rfn_tr_om_" + ax, SimTK::Stage::Velocity);
    }
    addStateVariable("highg_acc_env", SimTK::Stage::Velocity);
    addStateVariable("oto_reweight_env", SimTK::Stage::Velocity);
    addStateVariable("rfn_tilt_env", SimTK::Stage::Velocity);
    addStateVariable("rfn_lin_env", SimTK::Stage::Velocity);
    addStateVariable("retic_tone_state", SimTK::Stage::Velocity);
    for (int qi = 0; qi < 4; ++qi) {
        addStateVariable("obs_q" + std::to_string(qi), SimTK::Stage::Velocity);
    }
    for (int s = 0; s < NUM_FIXED_LEAD_SLOTS; ++s) {
        addStateVariable("lead_fixed_" + std::to_string(s), SimTK::Stage::Velocity);
    }
    for (int r = 0; r < 4; ++r) {
        addStateVariable("lig_ref_" + std::to_string(r), SimTK::Stage::Velocity);
    }
    for (int k = 0; k < 32; ++k) {
        addStateVariable("bkl_null_" + std::to_string(k), SimTK::Stage::Velocity);
        addStateVariable("cuneate_q_" + std::to_string(k), SimTK::Stage::Velocity);
    }
    for (int k = 0; k < 32; ++k) {
        addStateVariable("premotor_pos_" + std::to_string(k), SimTK::Stage::Velocity);
        addStateVariable("premotor_neg_" + std::to_string(k), SimTK::Stage::Velocity);
    }
    for (int k = 0; k < NUM_GF_PROTOS; ++k) {
        addStateVariable("gf_rate_" + std::to_string(k), SimTK::Stage::Velocity);
    }
    for (int k = 0; k < 7; ++k) {
        addStateVariable("drive_cov_" + std::to_string(k), SimTK::Stage::Velocity);
    }

    cb_adapt_states_allocated = get_enable_cerebellar_adaptation();
    if (cb_adapt_states_allocated) {
        for (int s = 0; s < 3; ++s) {
            const std::string st_tag = std::to_string(s);
            for (int k = 0; k < 3; ++k) {
                const std::string sk = st_tag + "_" + std::to_string(k) + "_";
                for (int i = 0; i < 3; ++i) {
                    const std::string ax(kAx[i]);
                    addStateVariable("cb_grc_" + sk + ax, SimTK::Stage::Velocity);
                    addStateVariable("cb_el1_" + sk + ax, SimTK::Stage::Velocity);
                    addStateVariable("cb_el2_" + sk + ax, SimTK::Stage::Velocity);
                    for (int j = 0; j < 3; ++j) {
                        const std::string ij = ax + kAx[j];
                        addStateVariable("cb_w_pc_" + sk + ij, SimTK::Stage::Velocity);
                        addStateVariable("cb_w_bs_" + sk + ij, SimTK::Stage::Velocity);
                    }
                }
            }
        }
    }

    const auto& muscles = getModel().getMuscles();
    for (int mi = 0; mi < muscles.getSize(); ++mi) {
        const std::string mname = muscles.get(mi).getName();
        if ((mname.rfind("r_", 0) == 0 || mname.rfind("l_", 0) == 0) && !get_enable_eye_afferents()) continue;
        addStateVariable("ccr_state_" + mname, SimTK::Stage::Velocity);
        addStateVariable("ccr_vel_" + mname, SimTK::Stage::Velocity);
        addStateVariable("sp_dL_" + mname, SimTK::Stage::Velocity);
        addStateVariable("sp_v_" + mname, SimTK::Stage::Velocity);
        addStateVariable("sp_fdyn_" + mname, SimTK::Stage::Velocity);
        addStateVariable("sp_fstat_" + mname, SimTK::Stage::Velocity);
        addStateVariable("lead_5a_" + mname, SimTK::Stage::Velocity);
        addStateVariable("lead_5bu_" + mname, SimTK::Stage::Velocity);
        addStateVariable("lead_5bL_" + mname, SimTK::Stage::Velocity);
        addStateVariable("lead_5bLp_" + mname, SimTK::Stage::Velocity);
        addStateVariable("lead_1b_" + mname, SimTK::Stage::Velocity);
        addStateVariable("ib_state_" + mname, SimTK::Stage::Velocity);
        addStateVariable("ren_state_" + mname, SimTK::Stage::Velocity);
        addStateVariable("eff_act_" + mname, SimTK::Stage::Velocity);
    }
}

void HeadNeckNeuralController::extendConnectToModel(Model& model) {
    Super::extendConnectToModel(model);
    is_initialized = false;
    gf_initialized = false;
    gvs_table_cache = GvsTableCache{};
    last_jacobian_update_time = -1.0;
    last_exact_jacobian_time = -1.0;
}

void HeadNeckNeuralController::extendInitStateFromProperties(SimTK::State& state) const {
    Super::extendInitStateFromProperties(state);
    is_initialized = false;
    gf_initialized = false;
    lead_u0_initialized = false;
    dbg_last_premotor_a_frob_err = 0.0;
    dbg_last_premotor_p_ortho_err = 0.0;
    dbg_last_premotor_torque_err_rel = 0.0;
    dbg_last_premotor_relu_min_rate = 0.0;
    dbg_last_premotor_relu_overlap = 0.0;
    dbg_last_visual_conflict_weight = 0.0;
    dbg_last_visual_omega_innov_H = SimTK::Vec3(0.0);
    dbg_last_auditory_conflict_weight = 0.0;
    dbg_last_auditory_att_err_H = SimTK::Vec3(0.0);
    aud_anchor_locked = false;
    aud_anchor_W_locked = SimTK::Vec3(1.0, 0.0, 0.0);
    port_ic_auditory_state = NucleiPorts::InferiorColliculusAuditoryPort{};
    dbg_last_rfn_tilt_env = 0.0;
    dbg_last_peterka_s_rw = 0.0;
    dbg_last_peterka_vcr_scale = 1.0;
    port_spinovest_state = NucleiPorts::SpinovestibularC5T1Port{};
    port_cb_rfn_state    = NucleiPorts::CerebellarRfnEcnPort{};
    port_inc_state       = NucleiPorts::InterstitialNucleusCajalPort{};
    port_mvn_lvn_state   = NucleiPorts::VestibularNucleiMvnLvnPort{};
    port_sc_state        = NucleiPorts::SuperiorColliculusGazePort{};
    port_bg_ppn_state    = NucleiPorts::BasalGangliaPpnPort{};
    port_prf_mrf_state   = NucleiPorts::ReticularFormationPrfMrfPort{};
    port_lam8_ccr_state  = NucleiPorts::SpinalLaminaViiiCcrPort{};
    port_lam7_9_state    = NucleiPorts::SpinalLaminaViiIxPoolPort{};
    port_inc_last_torque       = SimTK::Vec3(0.0);
    port_mvn_lvn_last_torque   = SimTK::Vec3(0.0);
    port_spinovest_last_torque = SimTK::Vec3(0.0);
    port_prf_mrf_last_torque   = SimTK::Vec3(0.0);
    port_bg_ppn_last_gates     = SimTK::Vec3(0.0);
    port_sc_last_target_rotvec = SimTK::Vec3(0.0);
    last_jacobian_update_time = -1.0;
    last_exact_jacobian_time = -1.0;
    while (!history.empty()) {
        if (history_pool.size() < 64) history_pool.push_back(std::move(history.back().second));
        history.pop_back();
    }
    estimated_neck_rotvec = SimTK::Vec3(0.0);
    estimated_neck_omega = SimTK::Vec3(0.0);
    cuneate_posture_rotvec = SimTK::Vec3(0.0);
    cuneate_posture_shift_m = SimTK::Vec3(0.0);
    mahony_omega_cached = SimTK::Vec3(0.0);

    static const char* kAx[3] = {"x", "y", "z"};
    const double reg_adapt_ratio = 37.4 / 66.0;
    const double irr_adapt_ratio = 37.4 / 245.0;
    for (int i = 0; i < 3; ++i) {
        const std::string ax(kAx[i]);
        setStateVariableValue(state, "traj_rot_" + ax, 0.0);
        setStateVariableValue(state, "traj_vel_" + ax, 0.0);
        setStateVariableValue(state, "traj_acc_" + ax, 0.0);
        setStateVariableValue(state, "traj_pos_" + ax, 0.0);
        setStateVariableValue(state, "traj_tvel_" + ax, 0.0);
        setStateVariableValue(state, "traj_tacc_" + ax, 0.0);
        setStateVariableValue(state, "rot_err_int_" + ax, 0.0);
        setStateVariableValue(state, "shift_err_int_" + ax, 0.0);
        setStateVariableValue(state, "vol_filt_pos_" + ax, 0.0);
        setStateVariableValue(state, "vol_filt_vel_" + ax, 0.0);
        setStateVariableValue(state, "vol_shift_filt_pos_" + ax, 0.0);
        setStateVariableValue(state, "vol_shift_filt_vel_" + ax, 0.0);
        setStateVariableValue(state, "luen_omega_" + ax, 0.0);
        setStateVariableValue(state, "vs_omega_" + ax, 0.0);
        setStateVariableValue(state, "cuneate_rot_" + ax, 0.0);
        setStateVariableValue(state, "cuneate_shift_" + ax, 0.0);
        setStateVariableValue(state, "obs_pos_wash_" + ax, 0.0);
        setStateVariableValue(state, "obs_vel_wash_" + ax, 0.0);
        setStateVariableValue(state, "obs_v" + ax, 0.0);
        setStateVariableValue(state, "obs_p" + ax, 0.0);
        setStateVariableValue(state, "ton_state_" + ax, 0.0);
        setStateVariableValue(state, "ton_vel_" + ax, 0.0);
        setStateVariableValue(state, "ton_int_" + ax, 0.0);
        setStateVariableValue(state, "ton_sg_" + ax, 0.0);
        setStateVariableValue(state, "oto_sg1_" + ax, 0.0);
        setStateVariableValue(state, "oto_sg2_" + ax, 0.0);
        setStateVariableValue(state, "oto_sg3_" + ax, 0.0);
        setStateVariableValue(state, "sc_state_" + ax, 0.0);
        setStateVariableValue(state, "sc_vel_" + ax, 0.0);
        setStateVariableValue(state, "phas_state_" + ax, 0.0);
        setStateVariableValue(state, "phas_vel_" + ax, 0.0);
        setStateVariableValue(state, "synergy_xi_" + ax, 0.0);
        const double g0 = (i == 1) ? 9.81 : 0.0;
        setStateVariableValue(state, "otolith_reg_adapt_" + ax, g0);
        setStateVariableValue(state, "otolith_reg_state_" + ax, reg_adapt_ratio * g0);
        setStateVariableValue(state, "otolith_irr_adapt_" + ax, g0);
        setStateVariableValue(state, "otolith_irr_state_" + ax, irr_adapt_ratio * g0);
        setStateVariableValue(state, "luen_otolith_" + ax, reg_adapt_ratio * g0);
        setStateVariableValue(state, "luen_otolith_adapt_" + ax, reg_adapt_ratio * g0);
        setStateVariableValue(state, "cb_grav_adapt_" + ax, -g0);
        setStateVariableValue(state, "oto_vel_track_" + ax, 0.0);
        setStateVariableValue(state, "rfn_tilt_vec_" + ax, 0.0);
        setStateVariableValue(state, "spinovest_vel_" + ax, 0.0);
        setStateVariableValue(state, "rfn_ccr_f0_" + ax, 0.0);
        setStateVariableValue(state, "rfn_ccr_f1_" + ax, 0.0);
        setStateVariableValue(state, "rfn_tr_xi_" + ax, 0.0);
        setStateVariableValue(state, "rfn_tr_om_" + ax, 0.0);
    }
    setStateVariableValue(state, "highg_acc_env", 0.0);
    setStateVariableValue(state, "oto_reweight_env", 0.0);
    setStateVariableValue(state, "rfn_tilt_env", 0.0);
    setStateVariableValue(state, "rfn_lin_env", 0.0);
    setStateVariableValue(state, "retic_tone_state", 1.0);
    static const char* kGvsEar[2] = {"r", "l"};
    for (int ear = 0; ear < 2; ++ear) {
        const std::string es(kGvsEar[ear]);
        setStateVariableValue(state, "gvs_adp_" + es, 0.0);
        setStateVariableValue(state, "gvs_reg_s1_" + es, 0.0);
        setStateVariableValue(state, "gvs_reg_s2_" + es, 0.0);
        setStateVariableValue(state, "gvs_irr_s1_" + es, 0.0);
        setStateVariableValue(state, "gvs_irr_s2_" + es, 0.0);
    }

    // Initialize observer quaternion to exact resting skull orientation if skull exists
    SimTK::Quaternion q_init(1.0, 0.0, 0.0, 0.0);
    if (getModel().getBodySet().contains("skull")) {
        try {
            SimTK::State s_pos = state;
            getModel().realizePosition(s_pos);
            q_init = getModel().getBodySet().get("skull").getTransformInGround(s_pos).R().convertRotationToQuaternion();
            // Initialize cb_grav_adapt to exact resting gravity in skull frame
            const SimTK::Vec3 g_head0 = (~getModel().getBodySet().get("skull").getTransformInGround(s_pos).R()) * SimTK::Vec3(0.0, -9.81, 0.0);
            const SimTK::Vec3 f_head0 = -g_head0;
            for (int i = 0; i < 3; ++i) {
                const std::string ax(kAx[i]);
                setStateVariableValue(state, "otolith_reg_adapt_" + ax, f_head0[i]);
                setStateVariableValue(state, "otolith_reg_state_" + ax, reg_adapt_ratio * f_head0[i]);
                setStateVariableValue(state, "otolith_irr_adapt_" + ax, f_head0[i]);
                setStateVariableValue(state, "otolith_irr_state_" + ax, irr_adapt_ratio * f_head0[i]);
                setStateVariableValue(state, "luen_otolith_" + ax, reg_adapt_ratio * f_head0[i]);
                setStateVariableValue(state, "luen_otolith_adapt_" + ax, reg_adapt_ratio * f_head0[i]);
                setStateVariableValue(state, "cb_grav_adapt_" + ax, g_head0[i]);
            }
        } catch (...) {}
    }
    setStateVariableValue(state, "obs_q0", q_init[0]);
    setStateVariableValue(state, "obs_q1", q_init[1]);
    setStateVariableValue(state, "obs_q2", q_init[2]);
    setStateVariableValue(state, "obs_q3", q_init[3]);

    for (int s = 0; s < NUM_FIXED_LEAD_SLOTS; ++s) {
        setStateVariableValue(state, "lead_fixed_" + std::to_string(s), 0.0);
    }
    for (int r = 0; r < 4; ++r) {
        setStateVariableValue(state, "lig_ref_" + std::to_string(r), 0.0);
    }
    for (int k = 0; k < 32; ++k) {
        setStateVariableValue(state, "bkl_null_" + std::to_string(k), 0.0);
        setStateVariableValue(state, "cuneate_q_" + std::to_string(k), 0.0);
        setStateVariableValue(state, "premotor_pos_" + std::to_string(k), 0.0);
        setStateVariableValue(state, "premotor_neg_" + std::to_string(k), 0.0);
        premotor_err_curr[k] = 0.0;
    }
    for (int k = 0; k < NUM_GF_PROTOS; ++k) {
        setStateVariableValue(state, "gf_rate_" + std::to_string(k), 0.0);
    }
    for (int k = 0; k < 7; ++k) {
        setStateVariableValue(state, "drive_cov_" + std::to_string(k), 0.0);
    }

    const auto& muscles = getModel().getMuscles();
    for (int mi = 0; mi < muscles.getSize(); ++mi) {
        const std::string mname = muscles.get(mi).getName();
        if ((mname.rfind("r_", 0) == 0 || mname.rfind("l_", 0) == 0) && !get_enable_eye_afferents()) continue;
        setStateVariableValue(state, "ccr_state_" + mname, 0.0);
        setStateVariableValue(state, "ccr_vel_" + mname, 0.0);
        setStateVariableValue(state, "sp_dL_" + mname, 0.0);
        setStateVariableValue(state, "sp_v_" + mname, 0.0);
        setStateVariableValue(state, "sp_fdyn_" + mname, 0.0);
        setStateVariableValue(state, "sp_fstat_" + mname, 0.0);
        setStateVariableValue(state, "lead_5a_" + mname, 0.0);
        setStateVariableValue(state, "lead_5bu_" + mname, 0.0);
        setStateVariableValue(state, "lead_5bL_" + mname, 0.0);
        setStateVariableValue(state, "lead_5bLp_" + mname, 0.0);
        setStateVariableValue(state, "lead_1b_" + mname, 0.0);
        setStateVariableValue(state, "ib_state_" + mname, 0.0);
        setStateVariableValue(state, "ren_state_" + mname, 0.0);
        setStateVariableValue(state, "eff_act_" + mname, 0.0);
    }
    cb_adapt_last_s_supra = 1.0;
    cb_adapt_last_cf_err  = SimTK::Vec3(0.0);
    if (cb_adapt_states_allocated || get_enable_cerebellar_adaptation()) {
        try {
            for (int s = 0; s < 3; ++s) {
                const std::string st_tag = std::to_string(s);
                for (int k = 0; k < 3; ++k) {
                    const std::string sk = st_tag + "_" + std::to_string(k) + "_";
                    for (int i = 0; i < 3; ++i) {
                        const std::string ax(kAx[i]);
                        setStateVariableValue(state, "cb_grc_" + sk + ax, 0.0);
                        setStateVariableValue(state, "cb_el1_" + sk + ax, 0.0);
                        setStateVariableValue(state, "cb_el2_" + sk + ax, 0.0);
                        for (int j = 0; j < 3; ++j) {
                            const std::string ij = ax + kAx[j];
                            setStateVariableValue(state, "cb_w_pc_" + sk + ij, 0.0);
                            setStateVariableValue(state, "cb_w_bs_" + sk + ij, 0.0);
                        }
                    }
                }
            }
        } catch (...) {}
    }
}

void HeadNeckNeuralController::initializeGeometryAndBaseline(const SimTK::State& state) const {
    const Model& model = getModel();
    for (int ci = 0; ci < 6; ++ci)
        for (int fi = 0; fi < 2; ++fi)
            for (int si = 0; si < 2; ++si)
                state_variable_semicircular_canal[ci][fi][si] =
                    traverseToStateVariable("canal_" + std::to_string(ci) + "_filter_" + std::to_string(fi) + "_state_" + std::to_string(si));
    static const char* kGvsEar[2] = {"r", "l"};
    for (int ear = 0; ear < 2; ++ear) {
        const std::string es(kGvsEar[ear]);
        state_variable_gvs_adp[ear]    = traverseToStateVariable("gvs_adp_" + es);
        state_variable_gvs_reg[ear][0] = traverseToStateVariable("gvs_reg_s1_" + es);
        state_variable_gvs_reg[ear][1] = traverseToStateVariable("gvs_reg_s2_" + es);
        state_variable_gvs_irr[ear][0] = traverseToStateVariable("gvs_irr_s1_" + es);
        state_variable_gvs_irr[ear][1] = traverseToStateVariable("gvs_irr_s2_" + es);
    }
    rebuildCanalProjectionMatrices();

    static const char* kAx[3] = {"x", "y", "z"};
    for (int i = 0; i < 3; ++i) {
        const std::string ax(kAx[i]);
        state_variable_traj_rot[i]            = traverseToStateVariable("traj_rot_" + ax);
        state_variable_traj_vel[i]            = traverseToStateVariable("traj_vel_" + ax);
        state_variable_traj_acc[i]            = traverseToStateVariable("traj_acc_" + ax);
        state_variable_traj_pos[i]            = traverseToStateVariable("traj_pos_" + ax);
        state_variable_traj_tvel[i]           = traverseToStateVariable("traj_tvel_" + ax);
        state_variable_traj_tacc[i]           = traverseToStateVariable("traj_tacc_" + ax);
        state_variable_rot_err_int[i]         = traverseToStateVariable("rot_err_int_" + ax);
        state_variable_shift_err_int[i]       = traverseToStateVariable("shift_err_int_" + ax);
        state_variable_vol_filt_pos[i]        = traverseToStateVariable("vol_filt_pos_" + ax);
        state_variable_vol_filt_vel[i]        = traverseToStateVariable("vol_filt_vel_" + ax);
        state_variable_vol_shift_filt_pos[i]  = traverseToStateVariable("vol_shift_filt_pos_" + ax);
        state_variable_vol_shift_filt_vel[i]  = traverseToStateVariable("vol_shift_filt_vel_" + ax);
        state_variable_luen_omega[i]          = traverseToStateVariable("luen_omega_" + ax);
        state_variable_vs_omega[i]            = traverseToStateVariable("vs_omega_" + ax);
        state_variable_cuneate_rot[i]         = traverseToStateVariable("cuneate_rot_" + ax);
        state_variable_cuneate_shift[i]       = traverseToStateVariable("cuneate_shift_" + ax);
        state_variable_obs_pos_wash[i]        = traverseToStateVariable("obs_pos_wash_" + ax);
        state_variable_obs_vel_wash[i]        = traverseToStateVariable("obs_vel_wash_" + ax);
        state_variable_regular_otolith_adapt[i]    = traverseToStateVariable("otolith_reg_adapt_" + ax);
        state_variable_regular_otolith[i]          = traverseToStateVariable("otolith_reg_state_" + ax);
        state_variable_irregular_otolith_adapt[i]  = traverseToStateVariable("otolith_irr_adapt_" + ax);
        state_variable_irregular_otolith[i]        = traverseToStateVariable("otolith_irr_state_" + ax);
        state_variable_luenberger_otolith[i]       = traverseToStateVariable("luen_otolith_" + ax);
        state_variable_luenberger_otolith_adapt[i] = traverseToStateVariable("luen_otolith_adapt_" + ax);
        state_variable_observer_velocity[i]   = traverseToStateVariable("obs_v" + ax);
        state_variable_observer_position[i]   = traverseToStateVariable("obs_p" + ax);
        state_variable_tonic_state[i]         = traverseToStateVariable("ton_state_" + ax);
        state_variable_tonic_vel[i]           = traverseToStateVariable("ton_vel_" + ax);
        state_variable_tonic_int[i]           = traverseToStateVariable("ton_int_" + ax);
        state_variable_tonic_sg[i]            = traverseToStateVariable("ton_sg_" + ax);
        state_variable_oto_sg1[i]             = traverseToStateVariable("oto_sg1_" + ax);
        state_variable_oto_sg2[i]             = traverseToStateVariable("oto_sg2_" + ax);
        state_variable_oto_sg3[i]             = traverseToStateVariable("oto_sg3_" + ax);
        state_variable_canal_state[i]         = traverseToStateVariable("sc_state_" + ax);
        state_variable_canal_vel[i]           = traverseToStateVariable("sc_vel_" + ax);
        state_variable_phasic_state[i]        = traverseToStateVariable("phas_state_" + ax);
        state_variable_phasic_vel[i]          = traverseToStateVariable("phas_vel_" + ax);
        state_variable_cb_grav_adapt[i]       = traverseToStateVariable("cb_grav_adapt_" + ax);
        state_variable_oto_vel_track[i]       = traverseToStateVariable("oto_vel_track_" + ax);
        state_variable_rfn_tilt_vec[i]        = traverseToStateVariable("rfn_tilt_vec_" + ax);
        state_variable_synergy_xi[i]          = traverseToStateVariable("synergy_xi_" + ax);
        state_variable_spinovest_vel[i]       = traverseToStateVariable("spinovest_vel_" + ax);
        state_variable_rfn_ccr_f0[i]          = traverseToStateVariable("rfn_ccr_f0_" + ax);
        state_variable_rfn_ccr_f1[i]          = traverseToStateVariable("rfn_ccr_f1_" + ax);
        state_variable_rfn_tr_xi[i]           = traverseToStateVariable("rfn_tr_xi_" + ax);
        state_variable_rfn_tr_om[i]           = traverseToStateVariable("rfn_tr_om_" + ax);
    }
    state_variable_highg_acc_env    = traverseToStateVariable("highg_acc_env");
    state_variable_oto_reweight_env = traverseToStateVariable("oto_reweight_env");
    state_variable_rfn_tilt_env     = traverseToStateVariable("rfn_tilt_env");
    state_variable_rfn_lin_env      = traverseToStateVariable("rfn_lin_env");
    state_variable_retic_tone       = traverseToStateVariable("retic_tone_state");
    if (cb_adapt_states_allocated) {
        for (int s = 0; s < 3; ++s) {
            const std::string st_tag = std::to_string(s);
            for (int k = 0; k < 3; ++k) {
                const std::string sk = st_tag + "_" + std::to_string(k) + "_";
                for (int i = 0; i < 3; ++i) {
                    const std::string ax(kAx[i]);
                    sv_cb_grc[s][k][i] = traverseToStateVariable("cb_grc_" + sk + ax);
                    sv_cb_el1[s][k][i] = traverseToStateVariable("cb_el1_" + sk + ax);
                    sv_cb_el2[s][k][i] = traverseToStateVariable("cb_el2_" + sk + ax);
                    for (int j = 0; j < 3; ++j) {
                        const std::string ij = ax + kAx[j];
                        sv_cb_w_pc[s][k][i][j] = traverseToStateVariable("cb_w_pc_" + sk + ij);
                        sv_cb_w_bs[s][k][i][j] = traverseToStateVariable("cb_w_bs_" + sk + ij);
                    }
                }
            }
        }
    } else {
        for (int s = 0; s < 3; ++s)
            for (int k = 0; k < 3; ++k)
                for (int i = 0; i < 3; ++i) {
                    sv_cb_grc[s][k][i] = nullptr;
                    sv_cb_el1[s][k][i] = nullptr;
                    sv_cb_el2[s][k][i] = nullptr;
                    for (int j = 0; j < 3; ++j) {
                        sv_cb_w_pc[s][k][i][j] = nullptr;
                        sv_cb_w_bs[s][k][i][j] = nullptr;
                    }
                }
    }
    for (int qi = 0; qi < 4; ++qi) {
        state_variable_observer_quaternion[qi] = traverseToStateVariable("obs_q" + std::to_string(qi));
    }
    for (int r = 0; r < 4; ++r) {
        state_variable_lig_reflex[r] = traverseToStateVariable("lig_ref_" + std::to_string(r));
    }
    for (int k = 0; k < 32; ++k) {
        state_variable_bkl_null[k] = traverseToStateVariable("bkl_null_" + std::to_string(k));
        state_variable_cuneate_q[k] = traverseToStateVariable("cuneate_q_" + std::to_string(k));
        state_variable_premotor_pos[k] = traverseToStateVariable("premotor_pos_" + std::to_string(k));
        state_variable_premotor_neg[k] = traverseToStateVariable("premotor_neg_" + std::to_string(k));
        premotor_err_curr[k] = 0.0;
    }
    for (int k = 0; k < NUM_GF_PROTOS; ++k) {
        state_variable_gf_rate[k] = traverseToStateVariable("gf_rate_" + std::to_string(k));
    }
    for (int k = 0; k < 7; ++k) {
        state_variable_drive_cov[k] = traverseToStateVariable("drive_cov_" + std::to_string(k));
    }

    cached_skull = &model.getBodySet().get("skull");
    cached_trunk = model.getBodySet().contains("spine") ? &model.getBodySet().get("spine") : nullptr;

    // Discover optional FixationController Stage::Velocity outputs dynamically (zero DLL link coupling)
    fix_conj_rot_out   = nullptr;
    fix_conj_omega_out = nullptr;
    fix_ret_slip_out   = nullptr;
    fix_fov_err_out    = nullptr;
    fix_vis_up_out     = nullptr;
    fix_inv_depth_out  = nullptr;
    fix_sacc_gate_out  = nullptr;
    fix_eyes_gate_out  = nullptr;
    const auto& ctrl_set = model.getControllerSet();
    for (int ci = 0; ci < ctrl_set.getSize(); ++ci) {
        const Controller& c = ctrl_set.get(ci);
        if (&c == this) continue;
        try { fix_conj_rot_out   = dynamic_cast<const OpenSim::Output<SimTK::Vec3>*>(&c.getOutput("conjugate_gaze_rotvec_head")); } catch (...) {}
        try {
            fix_conj_omega_out = dynamic_cast<const OpenSim::Output<SimTK::Vec3>*>(&c.getOutput("delayed_eye_omega_head"));
        } catch (...) {
            try { fix_conj_omega_out = dynamic_cast<const OpenSim::Output<SimTK::Vec3>*>(&c.getOutput("conjugate_eye_omega_head")); } catch (...) {}
        }
        try { fix_ret_slip_out   = dynamic_cast<const OpenSim::Output<SimTK::Vec3>*>(&c.getOutput("delayed_retinal_slip_head")); } catch (...) {}
        try { fix_fov_err_out    = dynamic_cast<const OpenSim::Output<SimTK::Vec3>*>(&c.getOutput("delayed_foveal_error_head")); } catch (...) {}
        try { fix_vis_up_out     = dynamic_cast<const OpenSim::Output<SimTK::Vec3>*>(&c.getOutput("visual_up_head")); } catch (...) {}
        try { fix_inv_depth_out  = dynamic_cast<const OpenSim::Output<double>*>(&c.getOutput("estimated_inv_depth")); } catch (...) {}
        try { fix_sacc_gate_out  = dynamic_cast<const OpenSim::Output<double>*>(&c.getOutput("saccade_burst_gate")); } catch (...) {}
        try { fix_eyes_gate_out  = dynamic_cast<const OpenSim::Output<double>*>(&c.getOutput("eyes_open_gate")); } catch (...) {}
    }

    // Discover optional BinauralAuditorySensor Stage::Velocity outputs dynamically (zero DLL link coupling)
    aud_dir_head_out     = nullptr;
    aud_anchor_world_out = nullptr;
    aud_certainty_out    = nullptr;
    for (const auto& mc : model.getComponentList<ModelComponent>()) {
        try { aud_dir_head_out     = dynamic_cast<const OpenSim::Output<SimTK::Vec3>*>(&mc.getOutput("auditory_dir_head")); } catch (...) {}
        try { aud_anchor_world_out = dynamic_cast<const OpenSim::Output<SimTK::Vec3>*>(&mc.getOutput("auditory_anchor_world")); } catch (...) {}
        try { aud_certainty_out    = dynamic_cast<const OpenSim::Output<double>*>(&mc.getOutput("auditory_certainty")); } catch (...) {}
        if (aud_dir_head_out && aud_anchor_world_out && aud_certainty_out) break;
    }

    SimTK::State work_state = state;
    model.realizePosition(work_state);
    baseline_R_head_to_world  = cached_skull->getTransformInGround(work_state).R();
    baseline_R_trunk_to_world = cached_trunk ? cached_trunk->getTransformInGround(work_state).R() : SimTK::Rotation();
    baseline_R_head_to_trunk  = (~baseline_R_trunk_to_world) * baseline_R_head_to_world;
    if (model.getBodySet().contains("r_eye") && model.getBodySet().contains("l_eye")) {
        const SimTK::Transform X_S0_orb = cached_skull->getTransformInGround(work_state);
        const SimTK::Vec3 pR_H = (~X_S0_orb) * model.getBodySet().get("r_eye").getTransformInGround(work_state).p();
        const SimTK::Vec3 pL_H = (~X_S0_orb) * model.getBodySet().get("l_eye").getTransformInGround(work_state).p();
        cached_cyclopean_orbit_H = 0.5 * (pR_H + pL_H);
    }

    // --- 1. Coordinate-Free Geometric Discovery of Cervical Generalized Coordinates ---
    std::set<std::string> dependent_coord_names;
    const auto& con_set = model.getConstraintSet();
    for (int ci = 0; ci < con_set.getSize(); ++ci) {
        if (const auto* cc = dynamic_cast<const CoordinateCouplerConstraint*>(&con_set.get(ci))) {
            dependent_coord_names.insert(cc->getDependentCoordinateName());
        }
    }

    // Unlock & unprescribe all non-dependent candidate coordinates on scratch work_state to probe pure kinematics
    const auto& coord_set = model.getCoordinateSet();
    std::vector<double> saved_q(coord_set.getSize(), 0.0);
    for (int ci = 0; ci < coord_set.getSize(); ++ci) {
        const Coordinate& c = coord_set.get(ci);
        saved_q[ci] = c.getValue(work_state);
        if (dependent_coord_names.count(c.getName()) == 0) {
            Coordinate& mut_c = const_cast<Coordinate&>(c);
            mut_c.setLocked(work_state, false);
            mut_c.setIsPrescribed(work_state, false);
        }
    }
    model.realizePosition(work_state);

    const SimTK::Transform X_T0 = cached_trunk ? cached_trunk->getTransformInGround(work_state) : SimTK::Transform();
    const SimTK::Transform X_S0 = cached_skull->getTransformInGround(work_state);
    const SimTK::Mat33 R_A0_W = X_S0.R().asMat33() * (~baseline_R_head_to_trunk.asMat33());

    neck_coords.clear();
    neck_q0.clear();
    neck_qmin.clear();
    neck_qmax.clear();
    std::vector<double> joint_heights;

    const double probe_dq = 1e-4;
    for (int ci = 0; ci < coord_set.getSize(); ++ci) {
        const Coordinate& c = coord_set.get(ci);
        if (dependent_coord_names.count(c.getName()) > 0) continue;
        Coordinate& mut_c = const_cast<Coordinate&>(c);
        const double q_orig = saved_q[ci];
        try {
            mut_c.setValue(work_state, q_orig + probe_dq, true);
            model.realizePosition(work_state);
            const SimTK::Transform X_T1 = cached_trunk ? cached_trunk->getTransformInGround(work_state) : SimTK::Transform();
            const SimTK::Transform X_S1 = cached_skull->getTransformInGround(work_state);
            mut_c.setValue(work_state, q_orig, true);
            model.realizePosition(work_state);

            const double trunk_disp = (X_T1.p() - X_T0.p()).norm() + logSO3((~X_T0.R().asMat33()) * X_T1.R().asMat33()).norm();
            if (trunk_disp > 1e-7) continue; // Base/trunk-to-ground coordinate

            const SimTK::Transform X_TS0 = (~X_T0) * X_S0;
            const SimTK::Transform X_TS1 = (~X_T1) * X_S1;
            const double rel_disp = (X_TS1.p() - X_TS0.p()).norm() + logSO3((~X_TS0.R().asMat33()) * X_TS1.R().asMat33()).norm();
            if (rel_disp > 1e-7) {
                neck_coords.push_back(&c);
                neck_q0.push_back(q_orig);
                const double span = std::max(0.0, c.getRangeMax() - c.getRangeMin());
                const double margin = std::min(0.005, 0.05 * span);
                neck_qmin.push_back(c.getRangeMin() + margin);
                neck_qmax.push_back(c.getRangeMax() - margin);
                const SimTK::Vec3 jp = c.getJoint().getParentFrame().getTransformInGround(work_state).p();
                joint_heights.push_back(jp[1]);
            }
        } catch (...) {
            mut_c.setValue(work_state, q_orig, false);
        }
    }
    num_neck_dofs = static_cast<int>(neck_coords.size());
    last_exact_q.assign(num_neck_dofs, 0.0);
    estimated_neck_q.resize(num_neck_dofs);  estimated_neck_q.setToZero();
    estimated_neck_qd.resize(num_neck_dofs); estimated_neck_qd.setToZero();
    cuneate_neck_q.resize(num_neck_dofs);    cuneate_neck_q.setToZero();

    // Compute upper (+1) vs lower (-1) cervical dipole sign purely from joint elevation between trunk and skull
    neck_dipole_sign.assign(num_neck_dofs, 1.0);
    if (num_neck_dofs > 0) {
        double h_mean = 0.0;
        for (double h : joint_heights) h_mean += h;
        h_mean /= static_cast<double>(num_neck_dofs);
        for (int k = 0; k < num_neck_dofs; ++k) {
            neck_dipole_sign[k] = (joint_heights[k] >= h_mean) ? 1.0 : -1.0;
        }
    }

    // --- 2. Discover Active Cervical Muscles (Nonzero Moment Arm on Discovered Neck Manifold) ---
    const auto& muscles = model.getMuscles();
    active_muscle_indices.clear();
    inactive_muscle_indices.clear();
    inactive_muscle_svs.clear();
    muscle_names.clear();
    std::vector<bool> is_active_mus(static_cast<size_t>(muscles.getSize()), false);
    for (int mi = 0; mi < muscles.getSize(); ++mi) {
        const Muscle& mus = muscles.get(mi);
        double arm_sum = 0.0;
        for (int k = 0; k < num_neck_dofs; ++k) {
            arm_sum += std::abs(mus.computeMomentArm(work_state, *const_cast<Coordinate*>(neck_coords[k])));
        }
        if (arm_sum > 1e-6) {
            active_muscle_indices.push_back(mi);
            muscle_names.push_back(mus.getName());
            is_active_mus[static_cast<size_t>(mi)] = true;
        }
    }
    for (int mi = 0; mi < muscles.getSize(); ++mi) {
        if (is_active_mus[static_cast<size_t>(mi)]) continue;
        const std::string mname = muscles.get(mi).getName();
        if ((mname.rfind("r_", 0) == 0 || mname.rfind("l_", 0) == 0) && !get_enable_eye_afferents()) continue;
        inactive_muscle_indices.push_back(mi);
        static const char* kInactiveSvPrefixes[14] = {
            "ccr_state_", "ccr_vel_", "sp_dL_", "sp_v_", "sp_fdyn_", "sp_fstat_",
            "lead_5a_", "lead_5bu_", "lead_5bL_", "lead_5bLp_", "lead_1b_", "ib_state_", "ren_state_", "eff_act_"
        };
        for (int p = 0; p < 14; ++p) {
            inactive_muscle_svs.push_back(traverseToStateVariable(std::string(kInactiveSvPrefixes[p]) + mname));
        }
    }
    const int n_mus = static_cast<int>(active_muscle_indices.size());

    // --- 3. Initialize Muscle, Spindle, GTO, Renshaw & Ligament Caches ---
    moment_arm_q0.resize(num_neck_dofs, n_mus);
    moment_arm_q0.setToZero();
    moment_arm_d1.assign(num_neck_dofs, SimTK::Matrix(num_neck_dofs, n_mus, 0.0));
    moment_arm_d2.assign(num_neck_dofs, SimTK::Matrix(num_neck_dofs, n_mus, 0.0));

    baseline_muscle_activations.resize(n_mus, 0.03);
    baseline_primary_afferent_rates.resize(n_mus, 0.0);
    baseline_secondary_afferent_rates.resize(n_mus, 0.0);
    baseline_tendon_afferent_rates.assign(n_mus, 0.0);
    last_alpha_motor_excitations.assign(n_mus, 0.03);
    last_voluntary_alpha_excitations.assign(n_mus, 0.03);

    state_variable_cervico_collic.assign(n_mus, nullptr);
    state_variable_cervico_collic_vel.assign(n_mus, nullptr);
    state_variable_spindle_length_change.assign(n_mus, nullptr);
    state_variable_spindle_velocity.assign(n_mus, nullptr);
    state_variable_spindle_dynamic_fusimotor.assign(n_mus, nullptr);
    state_variable_spindle_static_fusimotor.assign(n_mus, nullptr);
    state_variable_gto_ib.assign(n_mus, nullptr);
    state_variable_renshaw.assign(n_mus, nullptr);
    state_variable_eff_act.assign(n_mus, nullptr);

    cached_primary_afferent_outputs.assign(n_mus, nullptr);
    cached_secondary_afferent_outputs.assign(n_mus, nullptr);
    cached_tendon_afferent_outputs.assign(n_mus, nullptr);
    cached_fiber_length_scales.resize(n_mus, 0.0);
    cached_primary_afferent_velocity_scales.resize(n_mus, 0.0);
    cached_maximum_isometric_forces.resize(n_mus, 0.0);
    cached_minimum_excitations.resize(n_mus, 0.03);
    cached_optimal_fiber_lengths.resize(n_mus, 0.05);
    cached_tendon_slack_lengths.resize(n_mus, 0.05);
    cached_cosine_pennation_angles.resize(n_mus, 1.0);
    cached_tau_act.assign(n_mus, 0.010);
    cached_tau_deact.assign(n_mus, 0.040);
    cached_slow_twitch_frac.assign(n_mus, 0.50);
    baseline_normalized_fiber_lengths.resize(n_mus, 1.0);
    baseline_reference_ia_rates.resize(n_mus, 0.0);
    baseline_reference_ii_rates.resize(n_mus, 0.0);

    const int total_lead_slots = NUM_FIXED_LEAD_SLOTS + 5 * n_mus;
    state_variable_lead_comp.assign(total_lead_slots, nullptr);
    lead_u0.assign(total_lead_slots, 0.0);
    lead_u_curr.assign(total_lead_slots, 0.0);
    lead_tau_p.assign(total_lead_slots, 0.0020);
    lead_u0_initialized = false;
    for (int s = 0; s < NUM_FIXED_LEAD_SLOTS; ++s) {
        state_variable_lead_comp[s] = traverseToStateVariable("lead_fixed_" + std::to_string(s));
    }

    for (int mi = 0; mi < n_mus; ++mi) {
        const Muscle& muscle = muscles.get(active_muscle_indices[mi]);
        const std::string& mname = muscle_names[mi];

        // 72-Muscle Legacy Baseline Table, Overridable via baseline_muscle_excitations or Muscle default_activation
        double u_min = muscle.hasProperty("default_activation")
            ? std::clamp(Property<double>::getAs(muscle.getPropertyByName("default_activation")).getValue(), 0.005, 0.50)
            : 0.030;
        if (getProperty_baseline_muscle_excitations().size() == n_mus) {
            u_min = std::clamp(get_baseline_muscle_excitations(mi), 0.005, 0.50);
        } else if (mname == "Sterno_hyoid")        u_min = 0.0139717799;
        else if (mname == "Sterno_hyoid_L")        u_min = 0.0139511131;
        else if (mname == "SternoThyroid")         u_min = 0.0140165696;
        else if (mname == "SternoThyroid_L")       u_min = 0.0139732141;
        else if (mname == "Omo_hyoid")             u_min = 0.0140871490;
        else if (mname == "Omo_hyoid_L")           u_min = 0.0140976246;
        else if (mname == "stern_mast")            u_min = 0.0138502387;
        else if (mname == "stern_mast_L")          u_min = 0.0139775579;
        else if (mname == "cleid_mast")            u_min = 0.0140710738;
        else if (mname == "cleid_mast_L")          u_min = 0.0141093965;
        else if (mname == "cleid_occ")             u_min = 0.0141636123;
        else if (mname == "cleid_occ_L")           u_min = 0.0142268903;
        else if (mname == "scalenus_ant")          u_min = 0.0145635402;
        else if (mname == "scalenus_ant_L")        u_min = 0.0144509115;
        else if (mname == "digastric_post")        u_min = 0.0257784706;
        else if (mname == "digastric_post_L")      u_min = 0.0260315629;
        else if (mname == "digastric_ant")         u_min = 0.0351035340;
        else if (mname == "digastric_ant_L")       u_min = 0.0352121622;
        else if (mname == "Geniohyoid")            u_min = 0.0358026992;
        else if (mname == "Geniohyoid_L")          u_min = 0.0357473405;
        else if (mname == "Mylohyoid_Post")        u_min = 0.0353313751;
        else if (mname == "Mylohyoid_Post_L")      u_min = 0.0354097912;
        else if (mname == "Mylohyoid_Ant")         u_min = 0.0356659213;
        else if (mname == "Mylohyoid_Ant_L")       u_min = 0.0358758631;
        else if (mname == "Stylohyoid_Lat")        u_min = 0.0326644051;
        else if (mname == "Stylohyoid_Lat_L")      u_min = 0.0327149724;
        else if (mname == "Stylohyoid_Med")        u_min = 0.0327060436;
        else if (mname == "Stylohyoid_Med_L")      u_min = 0.0327566529;
        else if (mname == "scalenus_med")          u_min = 0.0326753625;
        else if (mname == "scalenus_med_L")        u_min = 0.0325128869;
        else if (mname == "scalenus_post")         u_min = 0.0317342344;
        else if (mname == "scalenus_post_L")       u_min = 0.0316441400;
        else if (mname == "long_cap_sklc4")        u_min = 0.0353821366;
        else if (mname == "long_cap_sklc4_L")      u_min = 0.0353826554;
        else if (mname == "long_col_c1thx")        u_min = 0.0295571264;
        else if (mname == "long_col_c1thx_L")      u_min = 0.0295123366;
        else if (mname == "long_col_c1c5")         u_min = 0.0334928305;
        else if (mname == "long_col_c1c5_L")       u_min = 0.0334346502;
        else if (mname == "long_col_c5thx")        u_min = 0.0298662164;
        else if (mname == "long_col_c5thx_L")      u_min = 0.0298183092;
        else if (mname == "trap_cl")               u_min = 0.0222292352;
        else if (mname == "trap_cl_L")             u_min = 0.0221871083;
        else if (mname == "trap_acr")              u_min = 0.0391398794;
        else if (mname == "trap_acr_L")            u_min = 0.0389673090;
        else if (mname == "splen_cap_sklc6")       u_min = 0.0232569485;
        else if (mname == "splen_cap_sklc6_L")     u_min = 0.0232838387;
        else if (mname == "splen_cap_sklthx")      u_min = 0.0255911988;
        else if (mname == "splen_cap_sklthx_L")    u_min = 0.0256264685;
        else if (mname == "splen_cerv_c3thx")      u_min = 0.0486577974;
        else if (mname == "splen_cerv_c3thx_L")    u_min = 0.0485928643;
        else if (mname == "semi_cap_sklc5")        u_min = 0.0221330996;
        else if (mname == "semi_cap_sklc5_L")      u_min = 0.0222535606;
        else if (mname == "semi_cap_sklthx")       u_min = 0.0230533402;
        else if (mname == "semi_cap_sklthx_L")     u_min = 0.0231172728;
        else if (mname == "levator_scap")          u_min = 0.0493851759;
        else if (mname == "levator_scap_L")        u_min = 0.0493189848;
        else if (mname == "semi_cerv_c3thx")       u_min = 0.0694157512;
        else if (mname == "semi_cerv_c3thx_L")     u_min = 0.0693322383;
        else if (mname == "longissi_cap_sklc6")    u_min = 0.0305156418;
        else if (mname == "longissi_cap_sklc6_L")  u_min = 0.0305784910;
        else if (mname == "longissi_cerv_c4thx")   u_min = 0.0687598170;
        else if (mname == "longissi_cerv_c4thx_L") u_min = 0.0686729647;
        else if (mname == "iliocost_cerv_c5rib")   u_min = 0.0665445799;
        else if (mname == "iliocost_cerv_c5rib_L") u_min = 0.0664567190;
        else if (mname == "rectcap_post_maj")      u_min = 0.0305471736;
        else if (mname == "rectcap_post_maj_L")    u_min = 0.0305686797;
        else if (mname == "rectcap_post_min")      u_min = 0.0307442921;
        else if (mname == "rectcap_post_min_L")    u_min = 0.0308294544;
        else if (mname == "obl_cap_sup")           u_min = 0.0320102550;
        else if (mname == "obl_cap_sup_L")         u_min = 0.0321224423;
        else if (mname == "obl_cap_inf")           u_min = 0.0358471301;
        else if (mname == "obl_cap_inf_L")         u_min = 0.0358175853;

        cached_minimum_excitations[mi] = u_min;
        last_alpha_motor_excitations[mi] = u_min;
        last_voluntary_alpha_excitations[mi] = u_min;

        state_variable_cervico_collic[mi]            = traverseToStateVariable("ccr_state_" + mname);
        state_variable_cervico_collic_vel[mi]        = traverseToStateVariable("ccr_vel_" + mname);
        state_variable_spindle_length_change[mi]     = traverseToStateVariable("sp_dL_" + mname);
        state_variable_spindle_velocity[mi]          = traverseToStateVariable("sp_v_" + mname);
        state_variable_spindle_dynamic_fusimotor[mi] = traverseToStateVariable("sp_fdyn_" + mname);
        state_variable_spindle_static_fusimotor[mi]  = traverseToStateVariable("sp_fstat_" + mname);
        state_variable_gto_ib[mi]                    = traverseToStateVariable("ib_state_" + mname);
        state_variable_renshaw[mi]                   = traverseToStateVariable("ren_state_" + mname);
        state_variable_eff_act[mi]                   = traverseToStateVariable("eff_act_" + mname);

        const int bl = NUM_FIXED_LEAD_SLOTS + 5 * mi;
        state_variable_lead_comp[bl + 0] = traverseToStateVariable("lead_5a_"   + mname);
        state_variable_lead_comp[bl + 1] = traverseToStateVariable("lead_5bu_"  + mname);
        state_variable_lead_comp[bl + 2] = traverseToStateVariable("lead_5bL_"  + mname);
        state_variable_lead_comp[bl + 3] = traverseToStateVariable("lead_5bLp_" + mname);
        state_variable_lead_comp[bl + 4] = traverseToStateVariable("lead_1b_"   + mname);

        const double l_opt = std::max(1e-4, muscle.getOptimalFiberLength());
        const double cos_p = std::max(0.5, std::cos(muscle.getPennationAngleAtOptimalFiberLength()));
        cached_optimal_fiber_lengths[mi] = l_opt;
        cached_tendon_slack_lengths[mi] = muscle.getTendonSlackLength();
        cached_cosine_pennation_angles[mi] = cos_p;
        double init_l_norm = 1.0;
        try { init_l_norm = std::clamp(muscle.getFiberLength(state) / l_opt, 0.2, 2.5); } catch (...) {}
        baseline_normalized_fiber_lengths[mi] = init_l_norm;
        cached_fiber_length_scales[mi] = l_opt / (369.1427 * cos_p);
        cached_primary_afferent_velocity_scales[mi] = l_opt / (35000.0 * cos_p);
        cached_maximum_isometric_forces[mi] = muscle.getMaxIsometricForce();
        baseline_muscle_activations[mi] = muscle.getActivation(state);
        {
            double tau_a_m = 0.010;
            double tau_d_m = 0.040;
            if (muscle.hasProperty("activation_time_constant")) {
                tau_a_m = std::clamp(Property<double>::getAs(muscle.getPropertyByName("activation_time_constant")).getValue(), 0.002, 0.200);
            }
            if (muscle.hasProperty("deactivation_time_constant")) {
                tau_d_m = std::clamp(Property<double>::getAs(muscle.getPropertyByName("deactivation_time_constant")).getValue(), 0.004, 0.400);
            }
            cached_tau_act[mi] = tau_a_m;
            cached_tau_deact[mi] = tau_d_m;
            cached_slow_twitch_frac[mi] = std::clamp((tau_a_m - 0.006) / 0.024, 0.25, 0.85);
        }

        double ria0 = 0.0, rii0 = 0.0, rk0 = 1.0;
        evaluateReferenceMileusnicSpindle(mi, init_l_norm, 0.0, 0.0, 0.0, 0.0, ria0, rii0, rk0);
        baseline_reference_ia_rates[mi] = ria0;
        baseline_reference_ii_rates[mi] = rii0;

        const Component* sp_comp = nullptr;
        const Component* gto_comp = nullptr;
        for (const auto& comp : muscle.getComponentList()) {
            if (comp.getName() == "spindle") sp_comp = &comp;
            else if (comp.getName() == "GTO") gto_comp = &comp;
        }
        if (sp_comp) {
            try {
                cached_primary_afferent_outputs[mi]   = static_cast<const Output<double>*>(&sp_comp->getOutput("primary_Ia"));
                cached_secondary_afferent_outputs[mi] = static_cast<const Output<double>*>(&sp_comp->getOutput("secondary_II"));
                baseline_primary_afferent_rates[mi]   = cached_primary_afferent_outputs[mi]->getValue(state);
                baseline_secondary_afferent_rates[mi] = cached_secondary_afferent_outputs[mi]->getValue(state);
            } catch (...) {}
        }
        try {
            cached_tendon_afferent_outputs[mi] = static_cast<const Output<double>*>(&muscle.getOutput("tendon_Ib"));
        } catch (...) {
            if (gto_comp) {
                try { cached_tendon_afferent_outputs[mi] = static_cast<const Output<double>*>(&gto_comp->getOutput("aggregate_firing_rate")); } catch (...) {}
            }
        }
        if (cached_tendon_afferent_outputs[mi] && state.getSystemStage() >= SimTK::Stage::Velocity) {
            try { baseline_tendon_afferent_rates[mi] = cached_tendon_afferent_outputs[mi]->getValue(state); } catch (...) {}
        }

        for (int k = 0; k < num_neck_dofs; ++k) {
            moment_arm_q0(k, mi) = muscle.computeMomentArm(work_state, *const_cast<Coordinate*>(neck_coords[k]));
        }
    }

    // --- 4. Measure Exact Intrinsic Covariant Tensors { J_omega, J_c1, J_com, M_d, Kg_d, Kdisc_d, Ddisc_d, Gmu_d } ---
    J_omega_d.resize(3, num_neck_dofs); J_omega_d.setToZero();
    J_c1_d.resize(3, num_neck_dofs);    J_c1_d.setToZero();
    J_com_d.resize(3, num_neck_dofs);   J_com_d.setToZero();
    M_neck_d.resize(num_neck_dofs, num_neck_dofs);     M_neck_d.setToZero();
    Kg_neck_d.resize(num_neck_dofs, num_neck_dofs);    Kg_neck_d.setToZero();
    Kdisc_neck_d.resize(num_neck_dofs, num_neck_dofs); Kdisc_neck_d.setToZero();
    Ddisc_neck_d.resize(num_neck_dofs, num_neck_dofs); Ddisc_neck_d.setToZero();
    Gmu_neck_d.resize(num_neck_dofs, num_neck_dofs);   Gmu_neck_d.setToZero();

    // Collect BushingForces and DynamicLigamentForces for pure analytical osteoligamentous pullback
    struct BushInfo {
        const PhysicalFrame* f1 = nullptr;
        const PhysicalFrame* f2 = nullptr;
        SimTK::Vec3 k_rot{0.0}, k_trans{0.0}, c_rot{0.0}, c_trans{0.0};
    };
    std::vector<BushInfo> bushings;
    cached_ligaments.clear();
    const auto& fset = model.getForceSet();
    for (int fi = 0; fi < fset.getSize(); ++fi) {
        const Force& frc = fset.get(fi);
        if (const auto* bf = dynamic_cast<const BushingForce*>(&frc)) {
            try {
                BushInfo bi;
                bi.f1 = &bf->getSocket<PhysicalFrame>("frame1").getConnectee();
                bi.f2 = &bf->getSocket<PhysicalFrame>("frame2").getConnectee();
                bi.k_rot   = bf->get_rotational_stiffness();
                bi.k_trans = bf->get_translational_stiffness();
                bi.c_rot   = bf->get_rotational_damping();
                bi.c_trans = bf->get_translational_damping();
                bushings.push_back(bi);
            } catch (...) {}
        } else if (frc.getConcreteClassName() == "DynamicLigamentForce") {
            try {
                const std::string& lname = frc.getName();
                if (lname.rfind("AF_", 0) == 0) continue;
                LigamentCacheEntry entry;
                entry.strain_out = static_cast<const Output<double>*>(&frc.getOutput("strain"));
                entry.rate_out   = static_cast<const Output<double>*>(&frc.getOutput("strain_rate"));
                entry.toe_strain = frc.hasProperty("toe_strain")
                    ? Property<double>::getAs(frc.getPropertyByName("toe_strain")).getValue() : 1.15;
                entry.strain_grad_d.resize(num_neck_dofs);
                entry.strain_grad_d.setToZero();
                cached_ligaments.push_back(entry);
            } catch (...) {}
        }
    }

    const int n_bodies = model.getBodySet().getSize();
    cached_R_A0_W = R_A0_W;
    cached_body_names.resize(n_bodies);
    cached_body_com_loc.resize(n_bodies);
    cached_body_R0_W.resize(n_bodies);
    for (int bi = 0; bi < n_bodies; ++bi) {
        const Body& b = model.getBodySet().get(bi);
        cached_body_names[bi]   = b.getName();
        cached_body_com_loc[bi] = b.getMassCenter();
        cached_body_R0_W[bi]    = b.getTransformInGround(work_state).R().asMat33();
    }
    std::vector<std::vector<SimTK::Vec3>> body_v_cols(num_neck_dofs, std::vector<SimTK::Vec3>(n_bodies, SimTK::Vec3(0.0)));
    std::vector<std::vector<SimTK::Vec3>> body_w_cols(num_neck_dofs, std::vector<SimTK::Vec3>(n_bodies, SimTK::Vec3(0.0)));
    std::vector<std::vector<SimTK::Vec3>> bush_w_cols(num_neck_dofs, std::vector<SimTK::Vec3>(bushings.size(), SimTK::Vec3(0.0)));
    std::vector<std::vector<SimTK::Vec3>> bush_v_cols(num_neck_dofs, std::vector<SimTK::Vec3>(bushings.size(), SimTK::Vec3(0.0)));

    const SimTK::Vec3 g_world = model.getGravity();
    auto evalGravPotential = [&](const SimTK::State& s_eval) -> double {
        double V = 0.0;
        for (int bi = 0; bi < n_bodies; ++bi) {
            const Body& b = model.getBodySet().get(bi);
            const SimTK::Vec3 p_com = b.findStationLocationInGround(s_eval, b.getMassCenter());
            V -= b.getMass() * (~g_world * p_com);
        }
        return V;
    };

    const SimTK::Vec3 skull_com_loc = cached_skull->getMassCenter();
    const Frame* shift_base_frame = cached_skull;
    try {
        const auto& jset = model.getJointSet();
        for (int ji = 0; ji < jset.getSize(); ++ji) {
            const Joint& jnt = jset.get(ji);
            if (&jnt.getChildFrame().findBaseFrame() == cached_skull) {
                const Frame& pf = jnt.getParentFrame().findBaseFrame();
                if (&pf != cached_trunk && pf.getName() != "ground") {
                    shift_base_frame = &pf;
                    break;
                }
            }
        }
    } catch (...) {}
    const double h_kin = 2e-3;
    const double h_jac = 0.05;

    for (int d = 0; d < num_neck_dofs; ++d) {
        Coordinate* mut_c = const_cast<Coordinate*>(neck_coords[d]);

        // Small step h_kin for exact constrained J_omega, J_c1, J_com, M_d, Bushing pullback, and ligament strain gradients
        mut_c->setValue(work_state, neck_q0[d] + h_kin, true);
        model.realizeVelocity(work_state);
        const SimTK::Transform X_Sp = cached_skull->getTransformInGround(work_state);
        const SimTK::Vec3 c1_p  = shift_base_frame->getTransformInGround(work_state).p();
        const SimTK::Vec3 com_p = cached_skull->findStationLocationInGround(work_state, skull_com_loc);
        std::vector<SimTK::Vec3> b_com_p(n_bodies);
        std::vector<SimTK::Mat33> b_R_p(n_bodies);
        for (int bi = 0; bi < n_bodies; ++bi) {
            const Body& b = model.getBodySet().get(bi);
            b_com_p[bi] = b.findStationLocationInGround(work_state, b.getMassCenter());
            b_R_p[bi]   = b.getTransformInGround(work_state).R().asMat33();
        }
        std::vector<SimTK::Transform> bush_p(bushings.size());
        for (size_t bi = 0; bi < bushings.size(); ++bi) {
            bush_p[bi] = (~bushings[bi].f1->getTransformInGround(work_state)) * bushings[bi].f2->getTransformInGround(work_state);
        }
        std::vector<double> lig_eps_p(cached_ligaments.size(), 1.0);
        for (size_t li = 0; li < cached_ligaments.size(); ++li) {
            if (cached_ligaments[li].strain_out) lig_eps_p[li] = cached_ligaments[li].strain_out->getValue(work_state);
        }

        mut_c->setValue(work_state, neck_q0[d] - h_kin, true);
        model.realizeVelocity(work_state);
        const SimTK::Transform X_Sm = cached_skull->getTransformInGround(work_state);
        const SimTK::Vec3 c1_m  = shift_base_frame->getTransformInGround(work_state).p();
        const SimTK::Vec3 com_m = cached_skull->findStationLocationInGround(work_state, skull_com_loc);
        for (int bi = 0; bi < n_bodies; ++bi) {
            const Body& b = model.getBodySet().get(bi);
            const SimTK::Vec3 b_com_m = b.findStationLocationInGround(work_state, b.getMassCenter());
            const SimTK::Mat33 b_R_m  = b.getTransformInGround(work_state).R().asMat33();
            body_v_cols[d][bi] = (b_com_p[bi] - b_com_m) / (2.0 * h_kin);
            // Angular velocity resolved in body bi's local frame (where b.getInertia() lives)
            body_w_cols[d][bi] = logSO3((~b_R_m) * b_R_p[bi]) / (2.0 * h_kin);
        }
        for (size_t bi = 0; bi < bushings.size(); ++bi) {
            const SimTK::Transform bush_m = (~bushings[bi].f1->getTransformInGround(work_state)) * bushings[bi].f2->getTransformInGround(work_state);
            bush_w_cols[d][bi] = logSO3((~bush_m.R().asMat33()) * bush_p[bi].R().asMat33()) / (2.0 * h_kin);
            bush_v_cols[d][bi] = (bush_p[bi].p() - bush_m.p()) / (2.0 * h_kin);
        }
        for (size_t li = 0; li < cached_ligaments.size(); ++li) {
            const double eps_m = cached_ligaments[li].strain_out ? cached_ligaments[li].strain_out->getValue(work_state) : 1.0;
            cached_ligaments[li].strain_grad_d[d] = (lig_eps_p[li] - eps_m) / (2.0 * h_kin);
        }

        // Skull angular Jacobian in anatomical frame A0: R_A = R_S * (R_H0^T)^T
        const SimTK::Mat33 R_Ap = X_Sp.R().asMat33() * (~baseline_R_head_to_trunk.asMat33());
        const SimTK::Mat33 R_Am = X_Sm.R().asMat33() * (~baseline_R_head_to_trunk.asMat33());
        const SimTK::Vec3 w_col = logSO3((~R_Am) * R_Ap) / (2.0 * h_kin);
        const SimTK::Vec3 vc1_col  = (~X_T0.R().asMat33()) * ((c1_p - c1_m) / (2.0 * h_kin));
        const SimTK::Vec3 vcom_col = (~X_T0.R().asMat33()) * ((com_p - com_m) / (2.0 * h_kin));
        for (int r = 0; r < 3; ++r) {
            J_omega_d(r, d) = w_col[r];
            J_c1_d(r, d)    = vc1_col[r];
            J_com_d(r, d)   = vcom_col[r];
        }

        // Moment-arm quadratic Taylor slopes around q0
        mut_c->setValue(work_state, neck_q0[d] + h_jac, true);
        model.realizePosition(work_state);
        SimTK::Matrix Jp(num_neck_dofs, n_mus);
        for (int m = 0; m < n_mus; ++m) {
            const Muscle& mus = muscles.get(active_muscle_indices[m]);
            for (int r = 0; r < num_neck_dofs; ++r)
                Jp(r, m) = mus.computeMomentArm(work_state, *const_cast<Coordinate*>(neck_coords[r]));
        }
        mut_c->setValue(work_state, neck_q0[d] - h_jac, true);
        model.realizePosition(work_state);
        SimTK::Matrix Jm(num_neck_dofs, n_mus);
        for (int m = 0; m < n_mus; ++m) {
            const Muscle& mus = muscles.get(active_muscle_indices[m]);
            for (int r = 0; r < num_neck_dofs; ++r)
                Jm(r, m) = mus.computeMomentArm(work_state, *const_cast<Coordinate*>(neck_coords[r]));
        }
        mut_c->setValue(work_state, neck_q0[d], true);
        model.realizePosition(work_state);

        for (int m = 0; m < n_mus; ++m) {
            for (int r = 0; r < num_neck_dofs; ++r) {
                moment_arm_d1[d](r, m) = (Jp(r, m) - Jm(r, m)) / (2.0 * h_jac);
                moment_arm_d2[d](r, m) = (Jp(r, m) - 2.0 * moment_arm_q0(r, m) + Jm(r, m)) / (h_jac * h_jac);
            }
        }
    }

    // Populate contiguous L1-friendly Taylor moment-arm tables [m*d + r] and [(m*d + r)*d + k]
    flat_ma_q0.assign(static_cast<size_t>(n_mus * num_neck_dofs), 0.0);
    flat_ma_d1.assign(static_cast<size_t>(n_mus * num_neck_dofs * num_neck_dofs), 0.0);
    flat_ma_d2.assign(static_cast<size_t>(n_mus * num_neck_dofs * num_neck_dofs), 0.0);
    flat_J_curr.assign(static_cast<size_t>(n_mus * num_neck_dofs), 0.0);
    scratch_A_qp.assign(static_cast<size_t>(n_mus * num_neck_dofs), 0.0);
    scratch_J_curr.resize(num_neck_dofs, n_mus);
    for (int m = 0; m < n_mus; ++m) {
        for (int r = 0; r < num_neck_dofs; ++r) {
            const int mr = m * num_neck_dofs + r;
            flat_ma_q0[mr]  = moment_arm_q0(r, m);
            flat_J_curr[mr] = moment_arm_q0(r, m);
            scratch_J_curr(r, m) = moment_arm_q0(r, m);
            for (int k = 0; k < num_neck_dofs; ++k) {
                flat_ma_d1[mr * num_neck_dofs + k] = moment_arm_d1[k](r, m);
                flat_ma_d2[mr * num_neck_dofs + k] = moment_arm_d2[k](r, m);
            }
        }
    }

    // Assemble M_neck_d, Kdisc_neck_d, Ddisc_neck_d, Gmu_neck_d, and Kg_neck_d
    std::vector<double> bush_k_diag(num_neck_dofs, 0.0);
    for (int i = 0; i < num_neck_dofs; ++i) {
        double kb = 0.0;
        for (size_t bi = 0; bi < bushings.size(); ++bi) {
            for (int a = 0; a < 3; ++a) {
                kb += bushings[bi].k_rot[a]   * bush_w_cols[i][bi][a] * bush_w_cols[i][bi][a]
                    + bushings[bi].k_trans[a] * bush_v_cols[i][bi][a] * bush_v_cols[i][bi][a];
            }
        }
        bush_k_diag[i] = kb;
    }
    bool all_dofs_have_bushing_stiffness = (num_neck_dofs > 0);
    for (int i = 0; i < num_neck_dofs; ++i) {
        if (bush_k_diag[i] <= 0.05) { all_dofs_have_bushing_stiffness = false; break; }
    }
    SimTK::Matrix K_lig_disc(num_neck_dofs, num_neck_dofs, 0.0);
    if (!all_dofs_have_bushing_stiffness && num_neck_dofs > 0) {
        model.realizePosition(work_state);
        for (int fi = 0; fi < fset.getSize(); ++fi) {
            const Force& frc = fset.get(fi);
            if (frc.getConcreteClassName() != "DynamicLigamentForce") continue;
            if (frc.hasProperty("appliesForce") &&
                !Property<bool>::getAs(frc.getPropertyByName("appliesForce")).getValue()) continue;
            try {
                const double L0 = Property<double>::getAs(frc.getPropertyByName("resting_length")).getValue();
                const double A_cs = Property<double>::getAs(frc.getPropertyByName("cross_sectional_area")).getValue();
                const double E_toe = Property<double>::getAs(frc.getPropertyByName("toe_modulus")).getValue();
                if (L0 <= 1e-6 || A_cs <= 0.0 || E_toe <= 0.0) continue;
                const auto& gp = static_cast<const GeometryPath&>(
                    frc.getPropertyByName("GeometryPath").getValueAsObject());
                const double L_cur = gp.getLength(work_state);
                if (L_cur / L0 < 0.95) continue;
                const double w_uni = (L_cur / L0 > 1.01) ? 1.0 : 0.5;
                const double k_fib = 0.5 * w_uni * (E_toe * 1.0e6 * A_cs / L0);
                for (int d_idx = 0; d_idx < num_neck_dofs; ++d_idx) {
                    const double r_d = gp.computeMomentArm(work_state, *const_cast<Coordinate*>(neck_coords[d_idx]));
                    K_lig_disc(d_idx, d_idx) += k_fib * r_d * r_d;
                }
            } catch (...) {}
        }
    }

    const double Vg0 = evalGravPotential(work_state);
    std::vector<double> Vg_plus(num_neck_dofs, Vg0), Vg_minus(num_neck_dofs, Vg0);
    for (int i = 0; i < num_neck_dofs; ++i) {
        Coordinate* ci = const_cast<Coordinate*>(neck_coords[i]);
        ci->setValue(work_state, neck_q0[i] + h_kin, true); model.realizePosition(work_state); Vg_plus[i]  = evalGravPotential(work_state);
        ci->setValue(work_state, neck_q0[i] - h_kin, true); model.realizePosition(work_state); Vg_minus[i] = evalGravPotential(work_state);
        ci->setValue(work_state, neck_q0[i], true);         model.realizePosition(work_state);
    }

    for (int i = 0; i < num_neck_dofs; ++i) {
        for (int j = i; j < num_neck_dofs; ++j) {
            double m_ij = 0.0;
            for (int bi = 0; bi < n_bodies; ++bi) {
                const Body& b = model.getBodySet().get(bi);
                const SimTK::Mat33 I_com = b.getInertia().toMat33();
                m_ij += b.getMass() * (~body_v_cols[i][bi] * body_v_cols[j][bi])
                      + (~body_w_cols[i][bi] * (I_com * body_w_cols[j][bi]));
            }
            M_neck_d(i, j) = m_ij; M_neck_d(j, i) = m_ij;

            double kd_ij = 0.0;
            double dd_ij = 0.0;
            for (size_t bi = 0; bi < bushings.size(); ++bi) {
                for (int a = 0; a < 3; ++a) {
                    if (all_dofs_have_bushing_stiffness || i == j) {
                        kd_ij += bushings[bi].k_rot[a]   * bush_w_cols[i][bi][a] * bush_w_cols[j][bi][a]
                               + bushings[bi].k_trans[a] * bush_v_cols[i][bi][a] * bush_v_cols[j][bi][a];
                    }
                    dd_ij += bushings[bi].c_rot[a]   * bush_w_cols[i][bi][a] * bush_w_cols[j][bi][a]
                           + bushings[bi].c_trans[a] * bush_v_cols[i][bi][a] * bush_v_cols[j][bi][a];
                }
            }
            if (all_dofs_have_bushing_stiffness) {
                if (i == j) kd_ij = std::max(kd_ij, 0.25);
            } else if (i == j) {
                kd_ij = std::max(0.25, kd_ij + K_lig_disc(i, i));
            } else {
                kd_ij = 0.0;
            }
            Kdisc_neck_d(i, j) = kd_ij; Kdisc_neck_d(j, i) = kd_ij;
            Ddisc_neck_d(i, j) = dd_ij; Ddisc_neck_d(j, i) = dd_ij;

            double gm_ij = 0.0;
            for (int m = 0; m < n_mus; ++m) {
                gm_ij += moment_arm_q0(i, m) * cached_maximum_isometric_forces[m] * moment_arm_q0(j, m);
            }
            Gmu_neck_d(i, j) = gm_ij; Gmu_neck_d(j, i) = gm_ij;

            double kg_ij = 0.0;
            if (i == j) {
                kg_ij = -(Vg_plus[i] - 2.0 * Vg0 + Vg_minus[i]) / (h_kin * h_kin);
            } else {
                Coordinate* ci = const_cast<Coordinate*>(neck_coords[i]);
                Coordinate* cj = const_cast<Coordinate*>(neck_coords[j]);
                ci->setValue(work_state, neck_q0[i] + h_kin, false);
                cj->setValue(work_state, neck_q0[j] + h_kin, true); model.realizePosition(work_state);
                const double Vpp = evalGravPotential(work_state);
                cj->setValue(work_state, neck_q0[j] - h_kin, true); model.realizePosition(work_state);
                const double Vpm = evalGravPotential(work_state);
                ci->setValue(work_state, neck_q0[i] - h_kin, false);
                cj->setValue(work_state, neck_q0[j] + h_kin, true); model.realizePosition(work_state);
                const double Vmp = evalGravPotential(work_state);
                cj->setValue(work_state, neck_q0[j] - h_kin, true); model.realizePosition(work_state);
                const double Vmm = evalGravPotential(work_state);
                ci->setValue(work_state, neck_q0[i], false);
                cj->setValue(work_state, neck_q0[j], true); model.realizePosition(work_state);
                kg_ij = -(Vpp - Vpm - Vmp + Vmm) / (4.0 * h_kin * h_kin);
            }
            Kg_neck_d(i, j) = kg_ij; Kg_neck_d(j, i) = kg_ij;
        }
    }

    // --- 5. Compliant Chain Mode P_comp_d, Nullspace Projectors, and 3x3 Pushforward Tensors on so(3)* ---
    J_omega_low_d.resize(3, num_neck_dofs);
    J_omega_low_d.setToZero();
    for (int k = 0; k < num_neck_dofs; ++k) {
        if (neck_dipole_sign[k] < 0.0) {
            for (int r = 0; r < 3; ++r) J_omega_low_d(r, k) = J_omega_d(r, k);
        }
    }
    if (num_neck_dofs > 0) {
        SimTK::Matrix JwJwt = J_omega_d * (~J_omega_d);
        for (int r = 0; r < 3; ++r) JwJwt(r, r) += 1e-8;
        SimTK::FactorLU lu_jw(JwJwt);
        SimTK::Matrix inv_JwJwt(3, 3, 0.0);
        for (int c = 0; c < 3; ++c) {
            SimTK::Vector e(3, 0.0), col(3, 0.0); e[c] = 1.0;
            lu_jw.solve(e, col);
            for (int r = 0; r < 3; ++r) inv_JwJwt(r, c) = col[r];
        }
        J_omega_pinv = (~J_omega_d) * inv_JwJwt;

        // Solve W_chain * X = J_omega^T -> P_comp = X * (J_omega * X)^-1  where W_chain = Kdisc + eps_musc_metric * Gmu
        SimTK::Matrix W_chain_d = Kdisc_neck_d;
        const double eps_mm = std::max(0.0, get_eps_musc_metric());
        if (eps_mm > 0.0) {
            W_chain_d = Kdisc_neck_d + eps_mm * Gmu_neck_d;
        }
        SimTK::FactorLU lu_kd(W_chain_d);
        W_chain_inv_d.resize(num_neck_dofs, num_neck_dofs);
        W_chain_inv_d.setToZero();
        for (int c = 0; c < num_neck_dofs; ++c) {
            SimTK::Vector e_c(num_neck_dofs, 0.0), col_c(num_neck_dofs, 0.0);
            e_c[c] = 1.0;
            lu_kd.solve(e_c, col_c);
            for (int r = 0; r < num_neck_dofs; ++r) W_chain_inv_d(r, c) = col_c[r];
        }
        SimTK::Matrix Kinv_JwT(num_neck_dofs, 3, 0.0);
        for (int c = 0; c < 3; ++c) {
            SimTK::Vector rhs(num_neck_dofs, 0.0), sol(num_neck_dofs, 0.0);
            for (int r = 0; r < num_neck_dofs; ++r) rhs[r] = J_omega_d(c, r);
            lu_kd.solve(rhs, sol);
            for (int r = 0; r < num_neck_dofs; ++r) Kinv_JwT(r, c) = sol[r];
        }
        SimTK::Matrix Jw_Kinv_JwT = J_omega_d * Kinv_JwT;
        for (int r = 0; r < 3; ++r) Jw_Kinv_JwT(r, r) += 1e-8;
        SimTK::FactorLU lu_comp(Jw_Kinv_JwT);
        SimTK::Matrix inv_comp(3, 3, 0.0);
        for (int c = 0; c < 3; ++c) {
            SimTK::Vector e(3, 0.0), col(3, 0.0); e[c] = 1.0;
            lu_comp.solve(e, col);
            for (int r = 0; r < 3; ++r) inv_comp(r, c) = col[r];
        }
        P_comp_d = Kinv_JwT * inv_comp;

        SimTK::Matrix Id(num_neck_dofs, num_neck_dofs, 0.0);
        for (int i = 0; i < num_neck_dofs; ++i) Id(i, i) = 1.0;
        Pi_null_d        = Id - P_comp_d * J_omega_d;
        Pi_null_wrench_d = ~Pi_null_d;

        cached_body_v_cols = body_v_cols;
        cached_body_w_cols = body_w_cols;
        M_neck_inv_d.resize(num_neck_dofs, num_neck_dofs);
        M_neck_inv_d.setToZero();
        try {
            SimTK::Matrix M_reg = M_neck_d;
            for (int r = 0; r < num_neck_dofs; ++r) M_reg(r, r) += 1e-10;
            SimTK::FactorLU lu_m(M_reg);
            for (int c = 0; c < num_neck_dofs; ++c) {
                SimTK::Vector rhs(num_neck_dofs, 0.0), sol(num_neck_dofs, 0.0);
                rhs[c] = 1.0;
                lu_m.solve(rhs, sol);
                for (int r = 0; r < num_neck_dofs; ++r) M_neck_inv_d(r, c) = sol[r];
            }
        } catch (...) {}

        N_dyn_wrench_d = Pi_null_wrench_d;
        try {
            SimTK::Matrix Jw_Minv = J_omega_d * M_neck_inv_d;          // 3 x d
            SimTK::Matrix Jw_Minv_JwT = Jw_Minv * (~J_omega_d);        // 3 x 3
            for (int r = 0; r < 3; ++r) Jw_Minv_JwT(r, r) += 1e-10;
            SimTK::FactorLU lu_dyn(Jw_Minv_JwT);
            SimTK::Matrix Lam_w(3, 3, 0.0);
            for (int c = 0; c < 3; ++c) {
                SimTK::Vector e(3, 0.0), col(3, 0.0); e[c] = 1.0;
                lu_dyn.solve(e, col);
                for (int r = 0; r < 3; ++r) Lam_w(r, c) = col[r];
            }
            N_dyn_wrench_d = Id - (~J_omega_d) * (Lam_w * Jw_Minv);
        } catch (...) {}

        auto toMat33 = [](const SimTK::Matrix& M) -> SimTK::Mat33 {
            SimTK::Mat33 out(0.0);
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c)
                    out(r, c) = 0.5 * (M(r, c) + M(c, r));
            return out;
        };
        const SimTK::Mat33 I3_raw     = toMat33((~P_comp_d) * M_neck_d     * P_comp_d);
        const SimTK::Mat33 Kdisc3_raw = toMat33((~P_comp_d) * Kdisc_neck_d * P_comp_d);
        const SimTK::Mat33 Kg3_raw    = projectSymmetric3x3PSD(toMat33((~P_comp_d) * Kg_neck_d * P_comp_d));
        const SimTK::Mat33 Gmu3_raw   = toMat33((~P_comp_d) * Gmu_neck_d   * P_comp_d);

        // Canonical SO(3)-equivariant spectral co-diagonalization on {span(u_g), H_perp = u_g^perp}:
        // Gravity defines the vertical axis e3 = u_g, and the 2D restriction of G_mu,3 on H_perp defines
        // canonical rank-1 horizontal eigenprojectors {P1, P2} (sign- & seed-invariant), guaranteeing
        // exact commutativity [T_a, T_b] = 0 and zero cross-plane off-diagonal leakage under pencil subtraction.
        if (g_world.norm() > 1e-6) {
            const SimTK::Vec3 u_g = -(((~R_A0_W) * g_world) / g_world.norm());
            SimTK::Mat33 Pi_H(1.0);
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c)
                    Pi_H(r, c) -= u_g[r] * u_g[c];

            int best_col = 0;
            double best_nsq = -1.0;
            for (int c = 0; c < 3; ++c) {
                const SimTK::Vec3 col_v(Pi_H(0, c), Pi_H(1, c), Pi_H(2, c));
                const double nsq = col_v.normSqr();
                if (nsq > best_nsq) { best_nsq = nsq; best_col = c; }
            }
            const SimTK::Vec3 b1 = SimTK::Vec3(Pi_H(0, best_col), Pi_H(1, best_col), Pi_H(2, best_col)) / std::sqrt(std::max(1e-16, best_nsq));
            const SimTK::Vec3 b2 = u_g % b1;

            const double h11 = ~b1 * (Gmu3_raw * b1);
            const double h22 = ~b2 * (Gmu3_raw * b2);
            const double h12 = ~b1 * (Gmu3_raw * b2);
            const double th_h = 0.5 * std::atan2(2.0 * h12, h11 - h22);
            const SimTK::Vec3 e_basis[3] = {
                std::cos(th_h) * b1 + std::sin(th_h) * b2,
               -std::sin(th_h) * b1 + std::cos(th_h) * b2,
                u_g
            };
            SimTK::Mat33 P_rank1[3];
            for (int k = 0; k < 3; ++k) {
                P_rank1[k] = SimTK::Mat33(0.0);
                for (int r = 0; r < 3; ++r)
                    for (int c = 0; c < 3; ++c)
                        P_rank1[k](r, c) = e_basis[k][r] * e_basis[k][c];
            }
            auto projCommuting = [&](const SimTK::Mat33& T, double floor_val) -> SimTK::Mat33 {
                SimTK::Mat33 out(0.0);
                for (int k = 0; k < 3; ++k) {
                    const double lam_k = std::max(floor_val, ~e_basis[k] * (T * e_basis[k]));
                    out += lam_k * P_rank1[k];
                }
                return out;
            };
            tensor_I3     = projCommuting(I3_raw,     1e-5);
            tensor_Kdisc3 = projCommuting(Kdisc3_raw, 1e-4);
            tensor_Gmu3   = projCommuting(Gmu3_raw,   0.0);
            tensor_Kg3       = std::max(0.0, ~e_basis[0] * (Kg3_raw * e_basis[0])) * P_rank1[0]
                             + std::max(0.0, ~e_basis[1] * (Kg3_raw * e_basis[1])) * P_rank1[1];
            tensor_I3_horiz  = std::max(1e-5, ~e_basis[0] * (I3_raw * e_basis[0])) * P_rank1[0]
                             + std::max(1e-5, ~e_basis[1] * (I3_raw * e_basis[1])) * P_rank1[1];
            tensor_Gmu_horiz = std::max(0.0, ~e_basis[0] * (Gmu3_raw * e_basis[0])) * P_rank1[0]
                             + std::max(0.0, ~e_basis[1] * (Gmu3_raw * e_basis[1])) * P_rank1[1];
            const double g_par_diag = ~e_basis[2] * (Gmu3_raw * e_basis[2]);
            const SimTK::Mat33 G_par_H = P_rank1[2] * Gmu3_raw * Pi_H;
            tensor_Gmu_off   = (num_neck_dofs > 6)
                             ? G_par_H
                             : (Gmu3_raw - tensor_Gmu3);
            tensor_Gmu_schur = (g_par_diag > 1e-6) ? ((1.0 / g_par_diag) * (~G_par_H * G_par_H)) : SimTK::Mat33(0.0);
        } else {
            tensor_I3        = I3_raw;
            tensor_Kdisc3    = Kdisc3_raw;
            tensor_Kg3       = Kg3_raw;
            tensor_Gmu3      = projectSymmetric3x3PSD(Gmu3_raw);
            tensor_I3_horiz  = SimTK::Mat33(0.0);
            tensor_Gmu_horiz = SimTK::Mat33(0.0);
            tensor_Gmu_off   = SimTK::Mat33(0.0);
            tensor_Gmu_schur = SimTK::Mat33(0.0);
        }
        try {
            const SimTK::Mat33 I3_inv = tensor_I3.invert();
            const SimTK::Mat33 Om_g = I3_inv * tensor_Kg3;
            const SimTK::Mat33 Om_m = I3_inv * tensor_Gmu_horiz;
            tensor_Omega_sq      = 0.5 * (Om_g + ~Om_g);
            tensor_Omega_musc_sq = 0.5 * (Om_m + ~Om_m);
        } catch (...) {
            tensor_Omega_sq      = SimTK::Mat33(0.0);
            tensor_Omega_musc_sq = SimTK::Mat33(0.0);
        }

        // Coordinate-free ligament clustering & protective muscle recruitment matrix W_lig (M x 4):
        // Clusters 0..3 correspond to the 4 horizontal tilt hemispheres (+Z/-Z sagittal, +X/-X coronal) in so(3)
        // via g_3 = P_comp^T * grad_strain, recruiting muscles whose wrench unloads the stretched ligament.
        lig_to_muscle_weights.resize(n_mus, 4);
        lig_to_muscle_weights.setToZero();
        SimTK::Vector cluster_cnt(4, 0.0);
        SimTK::Matrix cluster_grad(num_neck_dofs, 4, 0.0);
        for (auto& lig : cached_ligaments) {
            SimTK::Vec3 g3(0.0);
            for (int r = 0; r < 3; ++r)
                for (int k = 0; k < num_neck_dofs; ++k)
                    g3[r] += P_comp_d(k, r) * lig.strain_grad_d[k];
            // Cluster 0: stretched under negative-Z rotation (flexion, g3[2] < 0); Cluster 1: g3[2] > 0; Cluster 2/3: g3[0] < 0 / > 0
            if (std::abs(g3[2]) >= std::abs(g3[0])) {
                lig.cluster = (g3[2] <= 0.0) ? 0 : 1;
            } else {
                lig.cluster = (g3[0] <= 0.0) ? 2 : 3;
            }
            cluster_cnt[lig.cluster] += 1.0;
            for (int k = 0; k < num_neck_dofs; ++k) cluster_grad(k, lig.cluster) += lig.strain_grad_d[k];
        }
        for (int cl = 0; cl < 4; ++cl) {
            if (cluster_cnt[cl] < 0.5) continue;
            SimTK::Vector g_bar(num_neck_dofs, 0.0), dir_d(num_neck_dofs, 0.0);
            for (int k = 0; k < num_neck_dofs; ++k) g_bar[k] = cluster_grad(k, cl) / cluster_cnt[cl];
            lu_kd.solve(g_bar, dir_d);
            const double d_norm = std::max(1e-8, dir_d.norm());
            for (int m = 0; m < n_mus; ++m) {
                double align = 0.0;
                double m_norm_sq = 1e-12;
                for (int k = 0; k < num_neck_dofs; ++k) {
                    const double jk = moment_arm_q0(k, m);
                    align -= jk * dir_d[k]; // Muscle torque +jk opposes strain gradient +dir_d
                    m_norm_sq += jk * jk;
                }
                lig_to_muscle_weights(m, cl) = std::max(0.0, align / (std::sqrt(m_norm_sq) * d_norm));
            }
        }

        // Coordinate-free GL(d)-invariant hemispheric capacity balance weights w_hemi[m] on T_q* Q:
        // Prevents flexor/extensor anatomical bulk asymmetry from rectifying zero-mean oscillations into DC posture drift.
        ccr_hemispheric_weights.assign(static_cast<size_t>(n_mus), 1.0);
        SimTK::Matrix A_cap(num_neck_dofs, n_mus, 0.0);
        SimTK::Matrix V_cap(num_neck_dofs, n_mus, 0.0);
        for (int m = 0; m < n_mus; ++m) {
            SimTK::Vector am(num_neck_dofs, 0.0), vm(num_neck_dofs, 0.0);
            const double fm = cached_maximum_isometric_forces[m];
            for (int k = 0; k < num_neck_dofs; ++k) {
                am[k] = fm * moment_arm_q0(k, m);
                A_cap(k, m) = am[k];
            }
            lu_kd.solve(am, vm);
            for (int k = 0; k < num_neck_dofs; ++k) V_cap(k, m) = vm[k];
        }
        for (int m = 0; m < n_mus; ++m) {
            double norm_sq = 0.0;
            for (int k = 0; k < num_neck_dofs; ++k) norm_sq += A_cap(k, m) * V_cap(k, m);
            const double norm_m = std::sqrt(std::max(1e-12, norm_sq));
            double c_pos = 0.0, c_neg = 0.0;
            for (int n = 0; n < n_mus; ++n) {
                double proj = 0.0;
                for (int k = 0; k < num_neck_dofs; ++k) proj += (V_cap(k, m) / norm_m) * A_cap(k, n);
                if (proj > 0.0) c_pos += proj;
                else            c_neg -= proj;
            }
            if (c_pos + c_neg > 1e-6) {
                ccr_hemispheric_weights[m] = std::clamp((2.0 * c_neg) / (c_pos + c_neg), 0.15, 2.50);
            }
        }
    }

    // Precompute fixed anatomical synaptic weight matrices A0 and P0 = (A0*A0^T + rho*I)^-1
    // for the QP-free Pure-ReLU E/I Lamina VII Premotor Rate-RNN.
    const int d_cap0 = std::min(num_neck_dofs, 32);
    const int M_cap0 = std::min(n_mus, 160);
    cached_A0_premotor.assign(static_cast<size_t>(M_cap0 * d_cap0), 0.0);
    cached_P0_premotor.assign(static_cast<size_t>(d_cap0 * d_cap0), 0.0);
    if (d_cap0 > 0 && M_cap0 > 0) {
        for (int r = 0; r < num_neck_dofs; ++r) {
            const_cast<Coordinate*>(neck_coords[r])->setValue(work_state, neck_q0[r], true);
        }
        model.realizeVelocity(work_state);
        for (int m = 0; m < M_cap0; ++m) {
            const Muscle& mus = muscles.get(active_muscle_indices[m]);
            try { mus.computeEquilibrium(work_state); } catch (...) {}
        }
        model.realizeVelocity(work_state);

        double G0_pre[32 * 32] = {0.0};
        for (int m = 0; m < M_cap0; ++m) {
            const Muscle& mus = muscles.get(active_muscle_indices[m]);
            double fl0 = 1.0, ca0 = 1.0;
            try {
                fl0 = std::clamp(mus.getActiveForceLengthMultiplier(work_state), 0.10, 1.25);
                ca0 = std::clamp(mus.getCosPennationAngle(work_state), 0.50, 1.0);
            } catch (...) {}
            const double f0 = cached_maximum_isometric_forces[m] * fl0 * ca0;
            for (int r = 0; r < d_cap0; ++r) {
                const double a0 = moment_arm_q0(r, m) * f0;
                cached_A0_premotor[m * d_cap0 + r] = a0;
                for (int c = 0; c < d_cap0; ++c) {
                    const double a0c = moment_arm_q0(c, m) * f0;
                    G0_pre[r * d_cap0 + c] += a0 * a0c;
                }
            }
        }
        for (int r = 0; r < d_cap0; ++r) G0_pre[r * d_cap0 + r] += 1e-3;
        for (int c = 0; c < d_cap0; ++c) {
            double rhs_c[32] = {0.0}, col_c[32] = {0.0};
            rhs_c[c] = 1.0;
            if (!solveSPDCholesky(d_cap0, G0_pre, rhs_c, col_c)) {
                for (int r = 0; r < d_cap0; ++r) col_c[r] = (r == c) ? (1.0 / std::max(1e-6, G0_pre[r * d_cap0 + r])) : 0.0;
            }
            for (int r = 0; r < d_cap0; ++r) cached_P0_premotor[r * d_cap0 + c] = col_c[r];
        }
    }
    updateDecoderAndSynergies(moment_arm_q0);
    cached_D0_kin.assign(static_cast<size_t>(d_cap0 * M_cap0), 0.0);
    if (d_cap0 > 0 && M_cap0 > 0 && proprioceptive_decoder_d.nrow() >= d_cap0 && proprioceptive_decoder_d.ncol() >= M_cap0) {
        for (int r = 0; r < d_cap0; ++r)
            for (int m = 0; m < M_cap0; ++m)
                cached_D0_kin[r * M_cap0 + m] = proprioceptive_decoder_d(r, m);
    }

    // Precompute 26-prototype S^2 Proprioceptive Gain-Field Bank for pose-updated kinematics & Mode 4
    // (6 cardinal axes + 12 edge diagonals + 8 octant corners on S^2)
    gf_initialized = false;
    if (d_cap0 > 0 && M_cap0 > 0) {
        const bool build_gf_musc = (get_premotor_allocator_mode() == 4);
        for (int r = 0; r < num_neck_dofs; ++r) {
            const_cast<Coordinate*>(neck_coords[r])->setValue(work_state, neck_q0[r], true);
        }
        model.realizeVelocity(work_state);

        std::vector<double> L_mtu0(static_cast<size_t>(M_cap0), 0.0);
        for (int m = 0; m < M_cap0; ++m) {
            L_mtu0[m] = muscles.get(active_muscle_indices[m]).getLength(work_state);
        }

        struct CalibScopeGuard {
            bool& flag;
            explicit CalibScopeGuard(bool& f) : flag(f) { flag = true; }
            ~CalibScopeGuard() { flag = false; }
        } calib_guard(is_calibrating_baseline);

        const SimTK::State saved_ws_init = work_state;
        int neck_u_slot[32];
        double neck_u_scale[32];
        for (int r = 0; r < 32; ++r) { neck_u_slot[r] = -1; neck_u_scale[r] = 1.0; }
        if (build_gf_musc && isV2PlantMode()) {
            for (int r = 0; r < d_cap0; ++r) {
                work_state.updU().setToZero();
                const_cast<Coordinate*>(neck_coords[r])->setSpeedValue(work_state, 1.0);
                for (int ui = 0; ui < work_state.getNU(); ++ui) {
                    const double uv = work_state.getU()[ui];
                    if (std::abs(uv) > 1e-9) {
                        neck_u_slot[r] = ui;
                        neck_u_scale[r] = uv;
                        break;
                    }
                }
            }
            work_state = saved_ws_init;
        }

        auto evalNeckInverseStatics = [&](SimTK::State& ws, double* out_tau_d) {
            for (int r = 0; r < d_cap0; ++r) out_tau_d[r] = 0.0;
            if (!build_gf_musc || !isV2PlantMode()) return;
            try {
                ws.updU().setToZero();
                model.realizeVelocity(ws);
                for (int m = 0; m < M_cap0; ++m) {
                    const Muscle& mus = muscles.get(active_muscle_indices[m]);
                    const double a0_m = (m < static_cast<int>(baseline_muscle_activations.size()))
                        ? baseline_muscle_activations[m] : cached_minimum_excitations[m];
                    mus.setActivation(ws, a0_m);
                    try { mus.computeEquilibrium(ws); } catch (...) {}
                }
                model.realizeVelocity(ws);
                std::vector<double> l_norm_buf(static_cast<size_t>(M_cap0), 1.0);
                for (int m = 0; m < M_cap0; ++m) {
                    l_norm_buf[m] = muscles.get(active_muscle_indices[m]).getNormalizedFiberLength(ws);
                }
                for (int m = 0; m < M_cap0; ++m) {
                    const Muscle& mus = muscles.get(active_muscle_indices[m]);
                    try {
                        mus.setStateVariableValue(ws, "srs_anchor", l_norm_buf[m]);
                    } catch (...) {}
                }
                model.realizeDynamics(ws);
                const SimTK::Vector& mob_f = model.getMultibodySystem().getMobilityForces(ws, SimTK::Stage::Dynamics);
                const SimTK::Vector_<SimTK::SpatialVec>& body_f = model.getMultibodySystem().getRigidBodyForces(ws, SimTK::Stage::Dynamics);
                SimTK::Vector udot_z(ws.getNU(), 0.0);
                SimTK::Vector tau_res;
                model.getMatterSubsystem().calcResidualForceIgnoringConstraints(ws, mob_f, body_f, udot_z, tau_res);
                for (int r = 0; r < d_cap0; ++r) {
                    const int ui = neck_u_slot[r];
                    if (ui >= 0 && ui < tau_res.size()) {
                        const double v = tau_res[ui] * neck_u_scale[r];
                        out_tau_d[r] = std::isfinite(v) ? v : 0.0;
                    }
                }
            } catch (...) {}
        };

        double tau_eq_0[32] = {0.0};
        if (build_gf_musc && isV2PlantMode()) {
            SimTK::State ws_eq0 = saved_ws_init;
            evalNeckInverseStatics(ws_eq0, tau_eq_0);
        }

        SimTK::Vec3 dirs_proto[NUM_GF_PROTOS];
        int p_idx = 0;
        for (int ix = -1; ix <= 1; ++ix) {
            for (int iy = -1; iy <= 1; ++iy) {
                for (int iz = -1; iz <= 1; ++iz) {
                    if (ix == 0 && iy == 0 && iz == 0) continue;
                    SimTK::Vec3 v(static_cast<double>(ix), static_cast<double>(iy), static_cast<double>(iz));
                    dirs_proto[p_idx++] = v / v.norm();
                }
            }
        }

        std::vector<double> dl_k(static_cast<size_t>(M_cap0), 0.0);
        std::vector<double> q_cun_k(static_cast<size_t>(num_neck_dofs), 0.0);
        for (int k = 0; k < NUM_GF_PROTOS; ++k) {
            gf_dq[k].assign(static_cast<size_t>(d_cap0), 0.0);
            gf_J_omega[k].assign(static_cast<size_t>(3 * d_cap0), 0.0);
            gf_Pi_null[k].assign(static_cast<size_t>(d_cap0 * d_cap0), 0.0);
            gf_N_dyn[k].assign(static_cast<size_t>(d_cap0 * d_cap0), 0.0);
            if (build_gf_musc) {
                gf_A[k].assign(static_cast<size_t>(M_cap0 * d_cap0), 0.0);
                gf_P[k].assign(static_cast<size_t>(d_cap0 * d_cap0), 0.0);
                gf_D_kin[k].assign(static_cast<size_t>(d_cap0 * M_cap0), 0.0);
            } else {
                gf_A[k].clear();
                gf_P[k].clear();
                gf_D_kin[k].clear();
            }
            const SimTK::Vec3 xi_tgt = 0.72 * dirs_proto[k];
            SimTK::Vector dq_k(num_neck_dofs, 0.0);
            for (int r = 0; r < num_neck_dofs; ++r) {
                double step_r = 0.0;
                for (int a = 0; a < 3; ++a) step_r += P_comp_d(r, a) * xi_tgt[a];
                const double q_tgt = std::clamp(neck_q0[r] + step_r, neck_qmin[r] + 1e-4, neck_qmax[r] - 1e-4);
                dq_k[r] = q_tgt - neck_q0[r];
            }
            std::vector<double> dq_rom_null, dq_star;
            SimTK::Vec3 lam3_rom(0.0);
            solveActiveSetAttitudeIK(xi_tgt, dq_rom_null, dq_star, lam3_rom);
            if (static_cast<int>(dq_star.size()) == num_neck_dofs) {
                for (int r = 0; r < num_neck_dofs; ++r) {
                    dq_k[r] = std::clamp(dq_star[r], (neck_qmin[r] + 1e-4) - neck_q0[r], (neck_qmax[r] - 1e-4) - neck_q0[r]);
                }
            }
            for (int r = 0; r < d_cap0; ++r) gf_dq[k][r] = dq_k[r];
            gf_w_eq_null_mid[k].assign(static_cast<size_t>(d_cap0), 0.0);
            gf_w_eq_null_hi[k].assign(static_cast<size_t>(d_cap0), 0.0);
            gf_tau_eq3_mid[k] = SimTK::Vec3(0.0);
            gf_tau_eq3_hi[k]  = SimTK::Vec3(0.0);

            double dq_mid_arr[32] = {0.0};
            double dq_hi_arr[32]  = {0.0};
            double tau_eq_mid_d[32] = {0.0};
            double tau_eq_hi_d[32]  = {0.0};
            if (build_gf_musc && isV2PlantMode()) {
                SimTK::State ws_eq = saved_ws_init;
                for (int r = 0; r < num_neck_dofs; ++r) {
                    const double pad = std::min(0.022, 0.20 * (neck_qmax[r] - neck_qmin[r]));
                    const double qm = std::clamp(neck_q0[r] + 0.34 * dq_k[r], neck_qmin[r] + pad, neck_qmax[r] - pad) - neck_q0[r];
                    if (r < 32) dq_mid_arr[r] = qm;
                    const_cast<Coordinate*>(neck_coords[r])->setValue(ws_eq, neck_q0[r] + qm, true);
                }
                evalNeckInverseStatics(ws_eq, tau_eq_mid_d);

                for (int r = 0; r < num_neck_dofs; ++r) {
                    const double pad = std::min(0.022, 0.20 * (neck_qmax[r] - neck_qmin[r]));
                    const double qh = std::clamp(neck_q0[r] + 0.70 * dq_k[r], neck_qmin[r] + pad, neck_qmax[r] - pad) - neck_q0[r];
                    if (r < 32) dq_hi_arr[r] = qh;
                    const_cast<Coordinate*>(neck_coords[r])->setValue(ws_eq, neck_q0[r] + qh, true);
                }
                evalNeckInverseStatics(ws_eq, tau_eq_hi_d);
            }

            for (int r = 0; r < num_neck_dofs; ++r) {
                const_cast<Coordinate*>(neck_coords[r])->setValue(work_state, neck_q0[r] + dq_k[r], true);
            }
            model.realizeVelocity(work_state);
            if (build_gf_musc) {
                for (int m = 0; m < M_cap0; ++m) {
                    const Muscle& mus = muscles.get(active_muscle_indices[m]);
                    try { mus.computeEquilibrium(work_state); } catch (...) {}
                }
                model.realizeVelocity(work_state);
            }

            SimTK::Vec3 xi_poe_mid(0.0), xi_poe_hi(0.0);
            evalPoENeckKinematics(dq_mid_arr, nullptr, d_cap0, xi_poe_mid, nullptr);
            evalPoENeckKinematics(dq_hi_arr,  nullptr, d_cap0, xi_poe_hi,  nullptr);
            const double th_hi_n = xi_poe_hi.norm();
            gf_xi_true_dir[k] = (th_hi_n > 1e-8) ? (xi_poe_hi / th_hi_n) : dirs_proto[k];
            gf_theta_mid[k]   = std::max(0.04, xi_poe_mid.norm());
            gf_theta_hi[k]    = std::max(gf_theta_mid[k] + 0.04, th_hi_n);

            const SimTK::Vec3 xi_k = mulMatVec3(J_omega_d, dq_k);
            for (int m = 0; m < M_cap0; ++m) {
                dl_k[m] = muscles.get(active_muscle_indices[m]).getLength(work_state) - L_mtu0[m];
            }
            for (int r = 0; r < num_neck_dofs; ++r) {
                double sq = 0.0;
                for (int m = 0; m < M_cap0; ++m) sq += proprioceptive_decoder_d(r, m) * dl_k[m];
                q_cun_k[r] = sq;
            }
            SimTK::Vec3 xi_cun_k(0.0);
            for (int a = 0; a < 3; ++a) {
                for (int r = 0; r < num_neck_dofs; ++r) xi_cun_k[a] += J_omega_d(a, r) * q_cun_k[r];
            }
            const double xc_norm = xi_cun_k.norm();
            const double xk_norm = xi_k.norm();
            const SimTK::Vec3 xi_ref_k = (xc_norm > 0.05 && xk_norm > 0.05 && (~xi_cun_k * xi_k) > 0.5 * xc_norm * xk_norm)
                ? xi_cun_k : xi_k;
            const double xr_norm = xi_ref_k.norm();
            gf_thetas[k] = std::max(0.10, xr_norm);
            gf_unit_dirs[k] = (xr_norm > 1e-8) ? (xi_ref_k / xr_norm) : dirs_proto[k];

            // Spatial angular Jacobian J_omega(q_k) in trunk frame at prototype configuration k
            for (int r = 0; r < d_cap0; ++r) {
                Coordinate* cr = const_cast<Coordinate*>(neck_coords[r]);
                const double qr_c = neck_q0[r] + dq_k[r];
                cr->setValue(work_state, qr_c + h_kin, true);
                model.realizePosition(work_state);
                const SimTK::Mat33 R_Sp = cached_skull->getTransformInGround(work_state).R().asMat33();
                cr->setValue(work_state, qr_c - h_kin, true);
                model.realizePosition(work_state);
                const SimTK::Mat33 R_Sm = cached_skull->getTransformInGround(work_state).R().asMat33();
                cr->setValue(work_state, qr_c, true);
                const SimTK::Vec3 w_r = (~R_A0_W) * (logSO3(R_Sp * (~R_Sm)) / (2.0 * h_kin));
                gf_J_omega[k][0 * d_cap0 + r] = w_r[0];
                gf_J_omega[k][1 * d_cap0 + r] = w_r[1];
                gf_J_omega[k][2 * d_cap0 + r] = w_r[2];
            }
            model.realizeVelocity(work_state);

            // Precompute pose-updated Pi_null(q_k) & N_dyn(q_k) at prototype k (zero runtime Cholesky)
            if (W_chain_inv_d.nrow() >= d_cap0) {
                double Winv_JT[32 * 3] = {0.0};
                for (int r = 0; r < d_cap0; ++r) {
                    for (int a = 0; a < 3; ++a) {
                        double acc = 0.0;
                        for (int c = 0; c < d_cap0; ++c) acc += W_chain_inv_d(r, c) * gf_J_omega[k][a * d_cap0 + c];
                        Winv_JT[r * 3 + a] = acc;
                    }
                }
                double J_W_JT[9] = {0.0};
                for (int a = 0; a < 3; ++a) {
                    for (int b = 0; b < 3; ++b) {
                        double s = (a == b ? 1e-8 : 0.0);
                        for (int c = 0; c < d_cap0; ++c) s += gf_J_omega[k][a * d_cap0 + c] * Winv_JT[c * 3 + b];
                        J_W_JT[a * 3 + b] = s;
                    }
                }
                double Inv_JWJ[9] = {0.0};
                bool ok_pi = true;
                for (int b = 0; b < 3; ++b) {
                    double rhs[3] = {0.0}, col[3] = {0.0};
                    rhs[b] = 1.0;
                    if (!solveSPDCholesky(3, J_W_JT, rhs, col)) { ok_pi = false; break; }
                    for (int a = 0; a < 3; ++a) Inv_JWJ[a * 3 + b] = col[a];
                }
                if (ok_pi) {
                    double P_comp_k[32 * 3] = {0.0};
                    for (int r = 0; r < d_cap0; ++r) {
                        for (int b = 0; b < 3; ++b) {
                            double acc = 0.0;
                            for (int a = 0; a < 3; ++a) acc += Winv_JT[r * 3 + a] * Inv_JWJ[a * 3 + b];
                            P_comp_k[r * 3 + b] = acc;
                        }
                    }
                    for (int r = 0; r < d_cap0; ++r) {
                        for (int c = 0; c < d_cap0; ++c) {
                            double pj = 0.0;
                            for (int b = 0; b < 3; ++b) pj += P_comp_k[r * 3 + b] * gf_J_omega[k][b * d_cap0 + c];
                            gf_Pi_null[k][r * d_cap0 + c] = ((r == c) ? 1.0 : 0.0) - pj;
                        }
                    }
                    if (build_gf_musc) {
                        SimTK::Vec3 t3_m(0.0), t3_h(0.0);
                        for (int b = 0; b < 3; ++b) {
                            double sm = 0.0, sh = 0.0;
                            for (int r = 0; r < d_cap0; ++r) {
                                sm += P_comp_k[r * 3 + b] * (tau_eq_mid_d[r] - tau_eq_0[r]);
                                sh += P_comp_k[r * 3 + b] * (tau_eq_hi_d[r]  - tau_eq_0[r]);
                            }
                            t3_m[b] = sm;
                            t3_h[b] = sh;
                        }
                        gf_tau_eq3_mid[k] = t3_m;
                        gf_tau_eq3_hi[k]  = t3_h;
                        for (int r = 0; r < d_cap0; ++r) {
                            const double dm = tau_eq_mid_d[r] - tau_eq_0[r];
                            const double dh = tau_eq_hi_d[r]  - tau_eq_0[r];
                            double jtm = 0.0, jth = 0.0;
                            for (int b = 0; b < 3; ++b) {
                                jtm += gf_J_omega[k][b * d_cap0 + r] * t3_m[b];
                                jth += gf_J_omega[k][b * d_cap0 + r] * t3_h[b];
                            }
                            gf_w_eq_null_mid[k][r] = dm - jtm;
                            gf_w_eq_null_hi[k][r]  = dh - jth;
                        }
                    }
                } else {
                    for (int r = 0; r < d_cap0; ++r)
                        for (int c = 0; c < d_cap0; ++c)
                            gf_Pi_null[k][r * d_cap0 + c] = Pi_null_d(r, c);
                }
            } else {
                for (int r = 0; r < d_cap0; ++r)
                    for (int c = 0; c < d_cap0; ++c)
                        gf_Pi_null[k][r * d_cap0 + c] = Pi_null_d(r, c);
            }

            if (M_neck_inv_d.nrow() >= d_cap0) {
                double J_Minv[3 * 32] = {0.0};
                for (int a = 0; a < 3; ++a) {
                    for (int c = 0; c < d_cap0; ++c) {
                        double acc = 0.0;
                        for (int j = 0; j < d_cap0; ++j) acc += gf_J_omega[k][a * d_cap0 + j] * M_neck_inv_d(j, c);
                        J_Minv[a * d_cap0 + c] = acc;
                    }
                }
                double JMJT[9] = {0.0};
                for (int a = 0; a < 3; ++a) {
                    for (int b = 0; b < 3; ++b) {
                        double s = (a == b ? 1e-10 : 0.0);
                        for (int j = 0; j < d_cap0; ++j) s += J_Minv[a * d_cap0 + j] * gf_J_omega[k][b * d_cap0 + j];
                        JMJT[a * 3 + b] = s;
                    }
                }
                double Lam_k[9] = {0.0};
                bool ok_nd = true;
                for (int b = 0; b < 3; ++b) {
                    double rhs[3] = {0.0}, col[3] = {0.0};
                    rhs[b] = 1.0;
                    if (!solveSPDCholesky(3, JMJT, rhs, col)) { ok_nd = false; break; }
                    for (int a = 0; a < 3; ++a) Lam_k[a * 3 + b] = col[a];
                }
                if (ok_nd) {
                    double Lam_JMinv[3 * 32] = {0.0};
                    for (int a = 0; a < 3; ++a) {
                        for (int c = 0; c < d_cap0; ++c) {
                            double acc = 0.0;
                            for (int b = 0; b < 3; ++b) acc += Lam_k[a * 3 + b] * J_Minv[b * d_cap0 + c];
                            Lam_JMinv[a * d_cap0 + c] = acc;
                        }
                    }
                    for (int r = 0; r < d_cap0; ++r) {
                        for (int c = 0; c < d_cap0; ++c) {
                            double sub = 0.0;
                            for (int a = 0; a < 3; ++a) sub += gf_J_omega[k][a * d_cap0 + r] * Lam_JMinv[a * d_cap0 + c];
                            gf_N_dyn[k][r * d_cap0 + c] = ((r == c) ? 1.0 : 0.0) - sub;
                        }
                    }
                } else {
                    const bool has_nd = (N_dyn_wrench_d.nrow() >= d_cap0 && N_dyn_wrench_d.ncol() >= d_cap0);
                    for (int r = 0; r < d_cap0; ++r)
                        for (int c = 0; c < d_cap0; ++c)
                            gf_N_dyn[k][r * d_cap0 + c] = has_nd ? N_dyn_wrench_d(r, c) : Pi_null_wrench_d(r, c);
                }
            } else {
                for (int r = 0; r < d_cap0; ++r)
                    for (int c = 0; c < d_cap0; ++c)
                        gf_N_dyn[k][r * d_cap0 + c] = gf_Pi_null[k][c * d_cap0 + r];
            }

            if (build_gf_musc) {
                double Gk[32 * 32] = {0.0};
                double Gkin_k[32 * 32] = {0.0};
                std::vector<double> Jk_row(static_cast<size_t>(d_cap0 * M_cap0), 0.0);
                for (int m = 0; m < M_cap0; ++m) {
                    const Muscle& mus = muscles.get(active_muscle_indices[m]);
                    double fl = 1.0, ca = 1.0;
                    try {
                        fl = std::clamp(mus.getActiveForceLengthMultiplier(work_state), 0.10, 1.25);
                        ca = std::clamp(mus.getCosPennationAngle(work_state), 0.50, 1.0);
                    } catch (...) {}
                    const double f_k = cached_maximum_isometric_forces[m] * fl * ca;
                    for (int r = 0; r < d_cap0; ++r) {
                        const double r_km = mus.computeMomentArm(work_state, *const_cast<Coordinate*>(neck_coords[r]));
                        Jk_row[r * M_cap0 + m] = r_km;
                        gf_A[k][m * d_cap0 + r] = r_km * f_k;
                    }
                    const double* am = gf_A[k].data() + m * d_cap0;
                    for (int r = 0; r < d_cap0; ++r) {
                        const double ar = am[r];
                        const double jr = Jk_row[r * M_cap0 + m];
                        for (int c = 0; c < d_cap0; ++c) {
                            Gk[r * d_cap0 + c] += ar * am[c];
                            Gkin_k[r * d_cap0 + c] += jr * Jk_row[c * M_cap0 + m];
                        }
                    }
                }
                for (int r = 0; r < d_cap0; ++r) Gk[r * d_cap0 + r] += 0.003;
                for (int c = 0; c < d_cap0; ++c) {
                    double rhs_c[32] = {0.0}, col_c[32] = {0.0};
                    rhs_c[c] = 1.0;
                    if (!solveSPDCholesky(d_cap0, Gk, rhs_c, col_c)) {
                        for (int r = 0; r < d_cap0; ++r) col_c[r] = (r == c) ? (1.0 / std::max(1e-6, Gk[r * d_cap0 + r])) : 0.0;
                    }
                    for (int r = 0; r < d_cap0; ++r) gf_P[k][r * d_cap0 + c] = col_c[r];
                }
                const double tik_eps = std::max(1e-12, get_decoder_tikhonov_eps());
                for (int r = 0; r < d_cap0; ++r) Gkin_k[r * d_cap0 + r] += tik_eps;
                double Gkin_inv[32 * 32] = {0.0};
                bool ok_kin = true;
                for (int c = 0; c < d_cap0; ++c) {
                    double rhs_k[32] = {0.0}, col_k[32] = {0.0};
                    rhs_k[c] = 1.0;
                    if (!solveSPDCholesky(d_cap0, Gkin_k, rhs_k, col_k)) { ok_kin = false; break; }
                    for (int r = 0; r < d_cap0; ++r) Gkin_inv[r * d_cap0 + c] = col_k[r];
                }
                if (ok_kin) {
                    for (int r = 0; r < d_cap0; ++r) {
                        for (int m = 0; m < M_cap0; ++m) {
                            double dval = 0.0;
                            for (int c = 0; c < d_cap0; ++c) dval -= Gkin_inv[r * d_cap0 + c] * Jk_row[c * M_cap0 + m];
                            gf_D_kin[k][r * M_cap0 + m] = dval;
                        }
                    }
                } else {
                    gf_D_kin[k] = cached_D0_kin;
                }
            }
        }
        for (int r = 0; r < num_neck_dofs; ++r) {
            const_cast<Coordinate*>(neck_coords[r])->setValue(work_state, neck_q0[r], true);
        }
        model.realizeVelocity(work_state);
        for (int m = 0; m < M_cap0; ++m) {
            const Muscle& mus = muscles.get(active_muscle_indices[m]);
            try { mus.computeEquilibrium(work_state); } catch (...) {}
        }
        model.realizeVelocity(work_state);
        if (build_gf_musc) {
            scratch_A_gf.assign(static_cast<size_t>(M_cap0 * d_cap0), 0.0);
            scratch_P_gf.assign(static_cast<size_t>(d_cap0 * d_cap0), 0.0);
            scratch_D_kin_gf.assign(static_cast<size_t>(d_cap0 * M_cap0), 0.0);
        }
        gf_initialized = true;
    }

    while (!history.empty()) {
        if (history_pool.size() < 64) history_pool.push_back(std::move(history.back().second));
        history.pop_back();
    }
    is_initialized = true;
    last_jacobian_update_time = state.getTime();
}

void HeadNeckNeuralController::updateDecoderAndSynergies(const SimTK::Matrix& J_curr) const {
    const int d = J_curr.nrow();
    const int M = J_curr.ncol();
    if (d == 0 || M == 0) return;

    // 1. Kinematic Decoder D_d = -(J * J^T + eps * I)^-1 * J  (d x M)
    SimTK::Matrix G_kin = J_curr * (~J_curr);
    const double tik_eps = std::max(1e-12, get_decoder_tikhonov_eps());
    for (int r = 0; r < d; ++r) G_kin(r, r) += tik_eps;
    SimTK::FactorLU lu_kin(G_kin);
    proprioceptive_decoder_d.resize(d, M);
    for (int m = 0; m < M; ++m) {
        SimTK::Vector col_in(d, 0.0), col_out(d, 0.0);
        for (int r = 0; r < d; ++r) col_in[r] = -J_curr(r, m);
        lu_kin.solve(col_in, col_out);
        for (int r = 0; r < d; ++r) proprioceptive_decoder_d(r, m) = col_out[r];
    }

    // 2. GL(d)-Invariant Orthonormal Muscle-Synergy Basis V_syn in R^(M x r) via Modified Gram-Schmidt on A_0^T = F_max^(1/2) * J^T
    synergy_proj_V.resize(M, d);
    synergy_proj_V.setToZero();
    int r_valid = 0;
    for (int k = 0; k < d; ++k) {
        SimTK::Vector v(M, 0.0);
        for (int m = 0; m < M; ++m) {
            const double sf = std::sqrt(std::max(1.0, cached_maximum_isometric_forces[m]));
            v[m] = sf * J_curr(k, m);
        }
        for (int j = 0; j < r_valid; ++j) {
            double dot = 0.0;
            for (int m = 0; m < M; ++m) dot += synergy_proj_V(m, j) * v[m];
            for (int m = 0; m < M; ++m) v[m] -= dot * synergy_proj_V(m, j);
        }
        const double vn = v.norm();
        if (vn > 1e-6) {
            for (int m = 0; m < M; ++m) synergy_proj_V(m, r_valid) = v[m] / vn;
            ++r_valid;
        }
    }
}

void HeadNeckNeuralController::evaluateMomentArmMatrix(
    const SimTK::State& state, double& out_w_exact) const {
    const int d = num_neck_dofs;
    const int M = static_cast<int>(active_muscle_indices.size());
    if (d == 0 || M == 0) { out_w_exact = 0.0; return; }
    if (static_cast<int>(flat_J_curr.size()) != M * d) {
        flat_J_curr.assign(static_cast<size_t>(M * d), 0.0);
    }

    double dq_stk[32] = {0.0};
    double dq_hsq[32] = {0.0};
    const int d_cap = std::min(d, 32);
    double max_abs_dq = 0.0;
    double norm_dq_sq = 0.0;
    const bool sensor_only_ma = (get_premotor_allocator_mode() == 4);
    double q_sens_ma[32] = {0.0};
    if (sensor_only_ma) {
        for (int k = 0; k < d_cap; ++k) {
            q_sens_ma[k] = (get_enable_decoder() && state_variable_cuneate_q[k])
                ? state_variable_cuneate_q[k]->getValue(state)
                : 0.0;
        }
    }
    for (int k = 0; k < d_cap; ++k) {
        const double dqk = sensor_only_ma ? q_sens_ma[k] : (neck_coords[k]->getValue(state) - neck_q0[k]);
        dq_stk[k] = dqk;
        dq_hsq[k] = 0.5 * dqk * dqk;
        max_abs_dq = std::max(max_abs_dq, std::abs(dqk));
        norm_dq_sq += dqk * dqk;
    }
    const double* q0_p = flat_ma_q0.data();
    const double* d1_p = flat_ma_d1.data();
    const double* d2_p = flat_ma_d2.data();
    double* j_p = flat_J_curr.data();
    for (int m = 0; m < M; ++m) {
        for (int r = 0; r < d; ++r) {
            const int mr = m * d + r;
            double val = q0_p[mr];
            const int base = mr * d;
            for (int k = 0; k < d_cap; ++k) {
                val += d1_p[base + k] * dq_stk[k] + d2_p[base + k] * dq_hsq[k];
            }
            j_p[mr] = val;
        }
    }
    out_w_exact = sensor_only_ma ? 0.0 : ((d <= 6)
        ? smoothstep01((max_abs_dq - 0.14) / 0.14)
        : smoothstep01((max_abs_dq - 0.10) / 0.08));
    if (out_w_exact > 0.0) {
        double max_step = 0.0;
        for (int k = 0; k < d; ++k) {
            max_step = std::max(max_step, std::abs(neck_coords[k]->getValue(state) - last_exact_q[k]));
        }
        if (last_exact_jacobian_time < 0.0 || exact_moment_arm_cache.nrow() != d ||
            std::abs(state.getTime() - last_exact_jacobian_time) >= 0.015 || max_step >= 0.025) {
            if (exact_moment_arm_cache.nrow() != d || exact_moment_arm_cache.ncol() != M) {
                exact_moment_arm_cache.resize(d, M);
            }
            const auto& muscles = getModel().getMuscles();
            for (int m = 0; m < M; ++m) {
                const Muscle& mus = muscles.get(active_muscle_indices[m]);
                for (int r = 0; r < d; ++r) {
                    exact_moment_arm_cache(r, m) = mus.computeMomentArm(state, *const_cast<Coordinate*>(neck_coords[r]));
                }
            }
            for (int k = 0; k < d; ++k) last_exact_q[k] = neck_coords[k]->getValue(state);
            last_exact_jacobian_time = state.getTime();
        }
        for (int m = 0; m < M; ++m) {
            for (int r = 0; r < d; ++r) {
                const int mr = m * d + r;
                j_p[mr] = (1.0 - out_w_exact) * j_p[mr] + out_w_exact * exact_moment_arm_cache(r, m);
            }
        }
    }
}

void HeadNeckNeuralController::solveNullspaceShiftIK(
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
    double& out_gamma_ik) const {
    const int d = num_neck_dofs;
    out_q_null.clear();
    out_qd_null.clear();
    out_qdd_null.clear();
    out_gamma_ik = 0.0;
    if (d == 0) return;

    const double w_eff = std::max(0.0, w_trans) * std::clamp(shift_gate, 0.0, 1.0);
    if (w_eff <= 1e-10) return;

    const double b = std::clamp(station_blend, 0.0, 1.0);
    const SimTK::Matrix J_sta = (1.0 - b) * J_c1_d + b * J_com_d; // 3 x d
    // Project onto horizontal plane orthogonal to anatomical vertical e_2 = (0, 1, 0) -> rows 0 (X) and 2 (Z)
    SimTK::Matrix J_h(2, d, 0.0);
    for (int c = 0; c < d; ++c) {
        J_h(0, c) = J_sta(0, c);
        J_h(1, c) = J_sta(2, c);
    }
    const SimTK::Matrix J_h_null = J_h * Pi_null_d; // 2 x d
    SimTK::Matrix W_shift_d = Kdisc_neck_d;
    const double eps_mm = std::max(0.0, get_eps_musc_metric());
    if (eps_mm > 0.0 && Gmu_neck_d.nrow() == d) {
        W_shift_d = Kdisc_neck_d + eps_mm * Gmu_neck_d;
    }
    if (d > 6) {
        for (int r = 0; r < d; ++r) {
            const double spin_v = J_omega_d(1, r);
            W_shift_d(r, r) = std::max(W_shift_d(r, r), 5.5) + 90.0 * spin_v * spin_v;
        }
    }
    SimTK::FactorLU lu_kd(W_shift_d);
    SimTK::Matrix Kinv_JhnT(d, 2, 0.0);
    for (int col = 0; col < 2; ++col) {
        SimTK::Vector rhs(d, 0.0), sol(d, 0.0);
        for (int r = 0; r < d; ++r) rhs[r] = J_h_null(col, r);
        lu_kd.solve(rhs, sol);
        for (int r = 0; r < d; ++r) Kinv_JhnT(r, col) = sol[r];
    }
    const SimTK::Matrix G2 = J_h_null * Kinv_JhnT; // 2 x 2 compliance in horizontal plane
    const double trG = 0.5 * (G2(0, 0) + G2(1, 1));
    out_gamma_ik = (w_eff * trG) / (w_eff * trG + 2e-5);
    if (out_gamma_ik <= 1e-10) { out_gamma_ik = 0.0; return; }

    out_q_null.assign(static_cast<size_t>(d), 0.0);
    out_qd_null.assign(static_cast<size_t>(d), 0.0);
    out_qdd_null.assign(static_cast<size_t>(d), 0.0);

    SimTK::Mat22 H2(G2(0, 0) + 2e-5 / w_eff, G2(0, 1), G2(1, 0), G2(1, 1) + 2e-5 / w_eff);
    const SimTK::Mat22 H2_inv = H2.invert();
    const SimTK::Matrix R_null = Pi_null_d * Kinv_JhnT; // d x 2

    auto map2 = [&](const SimTK::Vec3& p_in, const SimTK::Vec3& xi_in) -> SimTK::Vec2 {
        double q_att[32] = {0.0};
        for (int k = 0; k < std::min(d, 32); ++k)
            for (int a = 0; a < 3; ++a) q_att[k] += P_comp_d(k, a) * xi_in[a];
        double px_att = 0.0, pz_att = 0.0;
        for (int k = 0; k < std::min(d, 32); ++k) {
            px_att += J_h(0, k) * q_att[k];
            pz_att += J_h(1, k) * q_att[k];
        }
        return H2_inv * SimTK::Vec2(p_in[0] - px_att, p_in[2] - pz_att);
    };

    const SimTK::Vec2 lam_p = map2(p_ref_m, xi_ref);
    const SimTK::Vec2 lam_v = map2(v_ref_m, omega_ref);
    const SimTK::Vec2 lam_a = map2(a_ref_m, alpha_ref);
    for (int k = 0; k < d; ++k) {
        out_q_null[k]   = R_null(k, 0) * lam_p[0] + R_null(k, 1) * lam_p[1];
        out_qd_null[k]  = R_null(k, 0) * lam_v[0] + R_null(k, 1) * lam_v[1];
        out_qdd_null[k] = R_null(k, 0) * lam_a[0] + R_null(k, 1) * lam_a[1];
    }

    // Smoothly scale q_null* if total joint target P_comp * xi_ref + q_null* approaches joint ROM limits
    double scale_rom = 1.0;
    for (int k = 0; k < d; ++k) {
        double q_att_k = 0.0;
        for (int a = 0; a < 3; ++a) q_att_k += P_comp_d(k, a) * xi_ref[a];
        const double q_tot = q_att_k + out_q_null[k];
        if (q_tot > neck_qmax[k] && std::abs(out_q_null[k]) > 1e-6) {
            scale_rom = std::min(scale_rom, std::max(0.0, (neck_qmax[k] - q_att_k) / out_q_null[k]));
        } else if (q_tot < neck_qmin[k] && std::abs(out_q_null[k]) > 1e-6) {
            scale_rom = std::min(scale_rom, std::max(0.0, (neck_qmin[k] - q_att_k) / out_q_null[k]));
        }
    }
    for (int k = 0; k < d; ++k) out_q_null[k] *= scale_rom;
}

void HeadNeckNeuralController::solveActiveSetAttitudeIK(
    const SimTK::Vec3& xi_in,
    std::vector<double>& out_dq_rom_null,
    std::vector<double>& out_dq_star,
    SimTK::Vec3& out_lam3_rom) const {
    out_dq_rom_null.clear();
    out_dq_star.clear();
    out_lam3_rom = SimTK::Vec3(0.0);
    const int d = std::min(num_neck_dofs, 32);
    if (d <= 0 || xi_in.normSqr() < 1e-16) return;

    double q_unc[32] = {0.0};
    double lo[32] = {0.0}, hi[32] = {0.0};
    bool any_viol = false;
    for (int k = 0; k < d; ++k) {
        lo[k] = neck_qmin[k] - neck_q0[k];
        hi[k] = neck_qmax[k] - neck_q0[k];
        q_unc[k] = P_comp_d(k, 0) * xi_in[0] + P_comp_d(k, 1) * xi_in[1] + P_comp_d(k, 2) * xi_in[2];
        if (q_unc[k] < lo[k] - 1e-6 || q_unc[k] > hi[k] + 1e-6) any_viol = true;
    }
    if (!any_viol) return;

    const double eps_mm = std::max(0.0, get_eps_musc_metric());
    double dq[32] = {0.0};
    bool clamped[32] = {false};
    for (int k = 0; k < d; ++k) dq[k] = q_unc[k];

    SimTK::Vec3 lam3_last(0.0);
    for (int it = 0; it < 6; ++it) {
        bool changed = false;
        SimTK::Vec3 xi_clamp(0.0);
        int free_idx[32];
        int n_free = 0;
        for (int k = 0; k < d; ++k) {
            if (!clamped[k]) {
                if (dq[k] > hi[k] + 1e-7) { dq[k] = hi[k]; clamped[k] = true; changed = true; }
                else if (dq[k] < lo[k] - 1e-7) { dq[k] = lo[k]; clamped[k] = true; changed = true; }
            }
            if (clamped[k]) {
                for (int a = 0; a < 3; ++a) xi_clamp[a] += J_omega_d(a, k) * dq[k];
            } else {
                free_idx[n_free++] = k;
            }
        }
        if (!changed && it > 0) break;
        if (n_free < 3) break;

        double W_f[32 * 32] = {0.0};
        for (int i = 0; i < n_free; ++i) {
            const int ki = free_idx[i];
            for (int j = 0; j < n_free; ++j) {
                const int kj = free_idx[j];
                W_f[i * n_free + j] = Kdisc_neck_d(ki, kj) + eps_mm * Gmu_neck_d(ki, kj) + (i == j ? 1e-8 : 0.0);
            }
        }
        double Winv_JT[32 * 3] = {0.0};
        for (int a = 0; a < 3; ++a) {
            double rhs[32] = {0.0}, sol[32] = {0.0};
            for (int i = 0; i < n_free; ++i) rhs[i] = J_omega_d(a, free_idx[i]);
            if (solveSPDCholesky(n_free, W_f, rhs, sol)) {
                for (int i = 0; i < n_free; ++i) Winv_JT[i * 3 + a] = sol[i];
            }
        }
        double G3[9] = {0.0};
        for (int a = 0; a < 3; ++a) {
            for (int b = 0; b < 3; ++b) {
                double s = (a == b ? 1e-8 : 0.0);
                for (int i = 0; i < n_free; ++i) s += J_omega_d(a, free_idx[i]) * Winv_JT[i * 3 + b];
                G3[a * 3 + b] = s;
            }
        }
        const SimTK::Vec3 xi_rem = xi_in - xi_clamp;
        double lam3[3] = {0.0};
        const double rhs3[3] = {xi_rem[0], xi_rem[1], xi_rem[2]};
        if (!solveSPDCholesky(3, G3, rhs3, lam3)) break;
        lam3_last = SimTK::Vec3(lam3[0], lam3[1], lam3[2]);
        for (int i = 0; i < n_free; ++i) {
            dq[free_idx[i]] = Winv_JT[i * 3 + 0] * lam3[0] + Winv_JT[i * 3 + 1] * lam3[1] + Winv_JT[i * 3 + 2] * lam3[2];
        }
    }
    out_lam3_rom = lam3_last;
    out_dq_star.assign(dq, dq + d);
    out_dq_rom_null.resize(d);
    for (int k = 0; k < d; ++k) {
        out_dq_star[k] = std::clamp(dq[k], lo[k], hi[k]);
        out_dq_rom_null[k] = out_dq_star[k] - q_unc[k];
    }
}

void HeadNeckNeuralController::evalPoseNullspaceFromGF(
    const SimTK::State& state,
    int d_cap,
    double* out_J_om,
    double* out_Pi_null,
    double* out_N_dyn,
    double& out_w0_gf) const {
    out_w0_gf = 1.0;
    if (d_cap <= 0) return;

    auto copyNeutral = [&]() {
        for (int a = 0; a < 3; ++a)
            for (int c = 0; c < d_cap; ++c)
                out_J_om[a * d_cap + c] = J_omega_d(a, c);
        if (out_Pi_null) {
            for (int r = 0; r < d_cap; ++r)
                for (int c = 0; c < d_cap; ++c)
                    out_Pi_null[r * d_cap + c] = Pi_null_d(r, c);
        }
        if (out_N_dyn) {
            const bool has_nd = (N_dyn_wrench_d.nrow() >= d_cap && N_dyn_wrench_d.ncol() >= d_cap);
            for (int r = 0; r < d_cap; ++r)
                for (int c = 0; c < d_cap; ++c)
                    out_N_dyn[r * d_cap + c] = has_nd ? N_dyn_wrench_d(r, c) : Pi_null_wrench_d(r, c);
        }
    };

    const double t_sim = state.getTime();
    if (!isV2PlantMode() || !gf_initialized || t_sim <= 1e-9 || W_chain_inv_d.nrow() < d_cap) {
        copyNeutral();
        return;
    }

    double s_gf[NUM_GF_PROTOS] = {0.0};
    double s_sum = 0.0;
    for (int k = 0; k < NUM_GF_PROTOS; ++k) {
        const double rg_k = state_variable_gf_rate[k] ? std::max(0.0, state_variable_gf_rate[k]->getValue(state)) : 0.0;
        s_gf[k] = rg_k;
        s_sum += rg_k;
    }
    double w_gf[NUM_GF_PROTOS] = {0.0};
    if (s_sum <= 1.0) {
        out_w0_gf = 1.0 - s_sum;
        for (int k = 0; k < NUM_GF_PROTOS; ++k) w_gf[k] = s_gf[k];
    } else {
        out_w0_gf = 0.0;
        for (int k = 0; k < NUM_GF_PROTOS; ++k) w_gf[k] = s_gf[k] / s_sum;
    }
    if (out_w0_gf >= 1.0 - 1e-9) {
        out_w0_gf = 1.0;
        copyNeutral();
        return;
    }

    for (int a = 0; a < 3; ++a)
        for (int c = 0; c < d_cap; ++c)
            out_J_om[a * d_cap + c] = out_w0_gf * J_omega_d(a, c);
    for (int k = 0; k < NUM_GF_PROTOS; ++k) {
        const double wk = w_gf[k];
        if (wk <= 1e-7 || static_cast<int>(gf_J_omega[k].size()) < 3 * d_cap) continue;
        const double* Jk = gf_J_omega[k].data();
        for (int idx = 0; idx < 3 * d_cap; ++idx) out_J_om[idx] += wk * Jk[idx];
    }

    if (out_Pi_null) {
        for (int r = 0; r < d_cap; ++r)
            for (int c = 0; c < d_cap; ++c)
                out_Pi_null[r * d_cap + c] = out_w0_gf * Pi_null_d(r, c);
        for (int k = 0; k < NUM_GF_PROTOS; ++k) {
            const double wk = w_gf[k];
            if (wk <= 1e-7 || static_cast<int>(gf_Pi_null[k].size()) < d_cap * d_cap) continue;
            const double* Pk = gf_Pi_null[k].data();
            for (int idx = 0; idx < d_cap * d_cap; ++idx) out_Pi_null[idx] += wk * Pk[idx];
        }
    }

    if (out_N_dyn) {
        const bool has_nd = (N_dyn_wrench_d.nrow() >= d_cap && N_dyn_wrench_d.ncol() >= d_cap);
        for (int r = 0; r < d_cap; ++r)
            for (int c = 0; c < d_cap; ++c)
                out_N_dyn[r * d_cap + c] = out_w0_gf * (has_nd ? N_dyn_wrench_d(r, c) : Pi_null_wrench_d(r, c));
        for (int k = 0; k < NUM_GF_PROTOS; ++k) {
            const double wk = w_gf[k];
            if (wk <= 1e-7 || static_cast<int>(gf_N_dyn[k].size()) < d_cap * d_cap) continue;
            const double* Nk = gf_N_dyn[k].data();
            for (int idx = 0; idx < d_cap * d_cap; ++idx) out_N_dyn[idx] += wk * Nk[idx];
        }
    }
}

void HeadNeckNeuralController::evalKinematicDecoderFromGF(
    const SimTK::State& state, int d_cap, int M_cap, double* out_D_kin) const {
    if (!out_D_kin || d_cap <= 0 || M_cap <= 0) return;
    const int nD = d_cap * M_cap;
    const bool has_d0 = (static_cast<int>(cached_D0_kin.size()) >= nD);
    if (!has_d0) {
        for (int idx = 0; idx < nD; ++idx) out_D_kin[idx] = 0.0;
        return;
    }
    const double t_sim = state.getTime();
    if (!gf_initialized || t_sim <= 1e-9 || static_cast<int>(gf_D_kin[0].size()) < nD) {
        std::copy(cached_D0_kin.data(), cached_D0_kin.data() + nD, out_D_kin);
        return;
    }
    double s_gf[NUM_GF_PROTOS] = {0.0};
    double s_sum = 0.0;
    for (int k = 0; k < NUM_GF_PROTOS; ++k) {
        const double rg_k = state_variable_gf_rate[k] ? std::max(0.0, state_variable_gf_rate[k]->getValue(state)) : 0.0;
        s_gf[k] = rg_k;
        s_sum += rg_k;
    }
    double w0_gf = 0.0;
    double w_gf[NUM_GF_PROTOS] = {0.0};
    if (s_sum <= 1.0) {
        w0_gf = 1.0 - s_sum;
        for (int k = 0; k < NUM_GF_PROTOS; ++k) w_gf[k] = s_gf[k];
    } else {
        for (int k = 0; k < NUM_GF_PROTOS; ++k) w_gf[k] = s_gf[k] / s_sum;
    }
    if (w0_gf >= 1.0 - 1e-9) {
        std::copy(cached_D0_kin.data(), cached_D0_kin.data() + nD, out_D_kin);
        return;
    }
    for (int idx = 0; idx < nD; ++idx) out_D_kin[idx] = w0_gf * cached_D0_kin[idx];
    for (int k = 0; k < NUM_GF_PROTOS; ++k) {
        const double wk = w_gf[k];
        if (wk <= 1e-7 || static_cast<int>(gf_D_kin[k].size()) < nD) continue;
        const double* Dk = gf_D_kin[k].data();
        for (int idx = 0; idx < nD; ++idx) out_D_kin[idx] += wk * Dk[idx];
    }
}

void HeadNeckNeuralController::evalEquilibriumFeedforwardFromGF(
    const SimTK::Vec3& xi_des_T,
    int d_cap,
    SimTK::Vec3& out_tau_eq3,
    double* out_w_eq_null) const {
    out_tau_eq3 = SimTK::Vec3(0.0);
    if (out_w_eq_null && d_cap > 0) {
        for (int r = 0; r < d_cap; ++r) out_w_eq_null[r] = 0.0;
    }
    if (!gf_initialized || d_cap <= 0) return;
    const double th = xi_des_T.norm();
    if (th < 1e-7) return;
    const SimTK::Vec3 u_dir = xi_des_T / th;

    double w_cone[NUM_GF_PROTOS] = {0.0};
    double w_sum = 0.0;
    for (int k = 0; k < NUM_GF_PROTOS; ++k) {
        const double c_dot = ~u_dir * gf_xi_true_dir[k];
        const double ex = std::max(0.0, c_dot - 0.71);
        const double wk = ex * ex;
        w_cone[k] = wk;
        w_sum += wk;
    }
    if (w_sum <= 1e-12) return;

    for (int k = 0; k < NUM_GF_PROTOS; ++k) {
        const double wk = w_cone[k] / w_sum;
        if (wk <= 1e-7) continue;
        const double th_m = std::max(0.04, gf_theta_mid[k]);
        const double th_h = std::max(th_m + 0.04, gf_theta_hi[k]);
        double a_mid = 0.0, a_hi = 0.0;
        if (th <= th_m) {
            a_mid = th / th_m;
        } else {
            const double u_seg = std::min(1.55, (th - th_m) / (th_h - th_m));
            a_mid = 1.0 - u_seg;
            a_hi  = u_seg;
        }
        out_tau_eq3 += wk * (a_mid * gf_tau_eq3_mid[k] + a_hi * gf_tau_eq3_hi[k]);
        if (out_w_eq_null
            && static_cast<int>(gf_w_eq_null_mid[k].size()) >= d_cap
            && static_cast<int>(gf_w_eq_null_hi[k].size())  >= d_cap) {
            const double* nm = gf_w_eq_null_mid[k].data();
            const double* nh = gf_w_eq_null_hi[k].data();
            for (int r = 0; r < d_cap; ++r) {
                out_w_eq_null[r] += wk * (a_mid * nm[r] + a_hi * nh[r]);
            }
        }
    }
}

double HeadNeckNeuralController::evalProperLead(
    int slot, double u_val, double tau_d, const SimTK::State& state, double pole_override, double alpha_lead) const {
    const double raw_pole   = (pole_override > 0.0) ? pole_override : get_tau_lead_pole();
    const double pole_floor = std::clamp(raw_pole, 0.0020, 0.2000);
    const double a_ld       = std::clamp(alpha_lead, 0.0, 1.2);
    const double tau_d_comp = a_ld * tau_d;
    const double tau_p      = std::max(pole_floor, 0.50 * tau_d_comp);
    const double d_lead     = (tau_d_comp + tau_p) / tau_p;
    if (slot >= 0 && slot < static_cast<int>(lead_u_curr.size())) {
        if (!lead_u0_initialized || state.getTime() <= 1e-9) {
            lead_u0[slot] = u_val;
            lead_u_curr[slot] = u_val;
            lead_tau_p[slot] = tau_p;
            return u_val;
        }
        lead_u_curr[slot] = u_val;
        lead_tau_p[slot]  = tau_p;
        if (!get_enable_lead_compensators()) return u_val;
        const double x_tilde = state_variable_lead_comp[slot] ? state_variable_lead_comp[slot]->getValue(state) : 0.0;
        const double du = u_val - lead_u0[slot];
        return lead_u0[slot] + d_lead * du + (1.0 - d_lead) * x_tilde;
    }
    return u_val;
}

void HeadNeckNeuralController::evaluateReferenceMileusnicSpindle(
    int /*muscle_index*/,
    double expected_norm_length,
    double expected_norm_velocity,
    double dynamic_fusimotor_activation,
    double static_fusimotor_activation,
    double static_gamma_pps,
    double& out_ref_ia,
    double& out_ref_ii,
    double& out_kappa_gain) const {
    constexpr double K_SR = 10.4649, K_PR = 0.15, L_0SR = 0.04, L_0PR = 0.76;
    constexpr double L_NSR = 0.0423, L_NPR = 0.89, L_sec = 0.04, X = 0.7, R = 0.46;
    constexpr double a_pow = 0.3, C_L = 1.0, C_S = 0.42, S_occ = 0.156;
    constexpr double beta_0_b1 = 0.0605, beta_1_b1 = 0.2592, Gamma_1_b1 = 0.0289, G_pri_b1 = 20000.0;
    constexpr double beta_0_b2 = 0.0822, beta_2_b2 = -0.046,  Gamma_2_b2 = 0.0636, G_pri_b2 = 10000.0, G_sec_b2 = 7250.0;
    constexpr double beta_0_ch = 0.0822, beta_2_ch = -0.069,  Gamma_2_ch = 0.0954, G_pri_ch = 10000.0, G_sec_ch = 7250.0;

    const double L_hat  = std::clamp(expected_norm_length, 0.2, 2.5);
    const double Lp_hat = std::clamp(expected_norm_velocity, -20.0, 20.0);
    const double f_d    = std::clamp(dynamic_fusimotor_activation, 0.0, 1.0);
    const double f_s    = std::clamp(static_fusimotor_activation, 0.0, 1.0);
    const double g_s    = std::max(0.0, static_gamma_pps);
    const double f_c    = (g_s * g_s) / (g_s * g_s + 8100.0);

    const double C_asym = (Lp_hat > 0.0) ? C_L : C_S;
    const double phi_v  = Lp_hat * std::pow(std::sqrt(Lp_hat * Lp_hat + 1e-4), a_pow - 1.0);
    const double Phi_b1 = C_asym * (beta_0_b1 + beta_1_b1 * f_d) * phi_v;
    const double Phi_b2 = C_asym * (beta_0_b2 + beta_2_b2 * f_s) * phi_v;
    const double Phi_ch = C_asym * (beta_0_ch + beta_2_ch * f_c) * phi_v;

    const double spring_disp = L_hat - L_0SR - L_0PR;
    const double damp_disp   = L_hat - L_0SR - R;
    const double T1_hat = (K_SR * (K_PR * spring_disp + Phi_b1 * damp_disp + Gamma_1_b1 * f_d)) / std::max(1.0, K_SR + K_PR + Phi_b1);
    const double T2_hat = (K_SR * (K_PR * spring_disp + Phi_b2 * damp_disp + Gamma_2_b2 * f_s)) / std::max(1.0, K_SR + K_PR + Phi_b2);
    const double Tc_hat = (K_SR * (K_PR * spring_disp + Phi_ch * damp_disp + Gamma_2_ch * f_c)) / std::max(1.0, K_SR + K_PR + Phi_ch);

    const double APbag1  = G_pri_b1 * ((T1_hat / K_SR) - (L_NSR - L_0SR));
    const double APbag2  = X * (L_sec / L_0SR) * ((T2_hat / K_SR) - (L_NSR - L_0SR))
                         + (1.0 - X) * (L_sec / L_0PR) * (L_hat - (T2_hat / K_SR) - L_0SR - L_NPR);
    const double APchain = X * (L_sec / L_0SR) * ((Tc_hat / K_SR) - (L_NSR - L_0SR))
                         + (1.0 - X) * (L_sec / L_0PR) * (L_hat - (Tc_hat / K_SR) - L_0SR - L_NPR);
    const double pri_stat = G_pri_b2 * APbag2 + G_pri_ch * APchain;
    const double diff     = APbag1 - pri_stat;
    const double s_max    = 0.5 * (APbag1 + pri_stat + std::sqrt(diff * diff + 1e-4));
    const double s_min    = 0.5 * (APbag1 + pri_stat - std::sqrt(diff * diff + 1e-4));

    out_ref_ia = s_max + S_occ * s_min;
    out_ref_ii = G_sec_b2 * APbag2 + G_sec_ch * APchain;
    out_kappa_gain = 1.0 + (beta_1_b1 * f_d) / std::max(0.015, beta_0_b1 + beta_2_b2 * f_s);
}

bool HeadNeckNeuralController::sampleDelayedVector(
    double current_time,
    double delay_duration,
    const std::vector<double> HistoryRecord::* field,
    double* out_buf,
    int expected_size) const {
    if (history.empty() || expected_size <= 0) return false;
    const size_t n = static_cast<size_t>(expected_size);
    const double target_time = current_time - delay_duration;
    auto cmp = [](const std::pair<double, HistoryRecord>& entry, double ts) { return entry.first < ts; };
    auto it_up = std::lower_bound(history.begin(), history.end(), target_time, cmp);

    if (it_up == history.end()) {
        const HistoryRecord& src = history.back().second;
        const std::vector<double>& v = src.*field;
        if (!src.valid || v.size() != n) return false;
        for (size_t i = 0; i < n; ++i) out_buf[i] = v[i];
        return true;
    }
    if (it_up == history.begin()) {
        const HistoryRecord& src = it_up->second;
        const std::vector<double>& v = src.*field;
        if (!src.valid || v.size() != n) return false;
        for (size_t i = 0; i < n; ++i) out_buf[i] = v[i];
        return true;
    }
    auto it_lo = it_up; --it_lo;
    const HistoryRecord& A = it_lo->second;
    const HistoryRecord& B = it_up->second;
    const std::vector<double>& va = A.*field;
    const std::vector<double>& vb = B.*field;
    if (!(A.valid || B.valid) || va.size() != n || vb.size() != n) return false;
    const double t0 = it_lo->first, t1 = it_up->first;
    const double w = (t1 > t0) ? (target_time - t0) / (t1 - t0) : 0.0;
    const double omw = 1.0 - w;
    for (size_t i = 0; i < n; ++i) out_buf[i] = omw * va[i] + w * vb[i];
    return true;
}

HeadNeckNeuralController::DelayedData HeadNeckNeuralController::getDelayedData(
    double current_time, double delay_duration, bool interpolate_vectors, bool need_lin_acc) const {
    DelayedData out;
    if (history.empty()) return out;
    const double target_time = current_time - delay_duration;
    auto cmp = [](const std::pair<double, HistoryRecord>& entry, double ts) { return entry.first < ts; };
    auto it_up = std::lower_bound(history.begin(), history.end(), target_time, cmp);

    auto copyFixed = [](const HistoryRecord& src, HistoryRecord& dst, bool copy_vecs) {
        dst.valid                            = src.valid;
        dst.est_head_rotvec_4b               = src.est_head_rotvec_4b;
        dst.est_head_rotvec_4a               = src.est_head_rotvec_4a;
        dst.canal_irr_omega_2a               = src.canal_irr_omega_2a;
        dst.canal_alpha_2a                   = src.canal_alpha_2a;
        dst.canal_luen_omega_2b              = src.canal_luen_omega_2b;
        dst.oto_irr_force_2a                 = src.oto_irr_force_2a;
        dst.oto_luen_force_2b                = src.oto_luen_force_2b;
        dst.estimated_rotation_head_to_world = src.estimated_rotation_head_to_world;
        dst.trunk_rotation_world             = src.trunk_rotation_world;
        dst.trunk_omega_world                = src.trunk_omega_world;
        dst.head_linear_velocity             = src.head_linear_velocity;
        dst.est_neck_rotvec_1a3              = src.est_neck_rotvec_1a3;
        dst.est_neck_omega_1a3               = src.est_neck_omega_1a3;
        dst.mahony_omega_4b                  = src.mahony_omega_4b;
        dst.est_lin_vel                      = src.est_lin_vel;
        dst.est_lin_pos                      = src.est_lin_pos;
        dst.cuneate_shift_3b                 = src.cuneate_shift_3b;
        dst.cuneate_shift_vel_3b             = src.cuneate_shift_vel_3b;
        dst.cortical_vol_torque              = src.cortical_vol_torque;
        dst.traj_rot_1a                      = src.traj_rot_1a;
        dst.traj_vel_1b                      = src.traj_vel_1b;
        dst.traj_acc_1b                      = src.traj_acc_1b;
        dst.traj_trans_acc_1b                = src.traj_trans_acc_1b;
        dst.eff_tonic_tilt_3a                = src.eff_tonic_tilt_3a;
        dst.eff_canal_vel_3a                 = src.eff_canal_vel_3a;
        dst.eff_phasic_eta_3a                = src.eff_phasic_eta_3a;
        dst.traj_rot_1c                      = src.traj_rot_1c;
        dst.traj_vel_1c                      = src.traj_vel_1c;
        dst.brainstem_vcr_torque             = src.brainstem_vcr_torque;
        dst.spinovest_xi_low                 = src.spinovest_xi_low;
        dst.spinovest_om_low                 = src.spinovest_om_low;
        dst.raw_lig_pac                      = src.raw_lig_pac;
        dst.raw_lig_golgi                    = src.raw_lig_golgi;
        dst.voluntary_activity_gate          = src.voluntary_activity_gate;
        if (!src.cortical_vol_null_wrench.empty()) dst.cortical_vol_null_wrench = src.cortical_vol_null_wrench;
        if (!src.traj_q_null_1c.empty())           dst.traj_q_null_1c           = src.traj_q_null_1c;
        if (!src.traj_qd_null_1c.empty())          dst.traj_qd_null_1c          = src.traj_qd_null_1c;
        if (copy_vecs) {
            dst.raw_spindle_ia_rate                  = src.raw_spindle_ia_rate;
            dst.raw_spindle_ii_rate                  = src.raw_spindle_ii_rate;
            dst.spinal_ccr_drive                     = src.spinal_ccr_drive;
            dst.spinal_motor_excitations             = src.spinal_motor_excitations;
            dst.spinal_gamma_dyn_commands            = src.spinal_gamma_dyn_commands;
            dst.spinal_gamma_stat_commands           = src.spinal_gamma_stat_commands;
            dst.expected_normalized_fiber_lengths    = src.expected_normalized_fiber_lengths;
            dst.expected_normalized_fiber_velocities = src.expected_normalized_fiber_velocities;
            dst.raw_gto_ib_rate                      = src.raw_gto_ib_rate;
            dst.planned_voluntary_alpha              = src.planned_voluntary_alpha;
        }
    };

    if (it_up == history.end()) {
        copyFixed(history.back().second, out.record, interpolate_vectors);
    } else if (it_up == history.begin()) {
        copyFixed(it_up->second, out.record, interpolate_vectors);
    } else {
        auto it_lo = it_up; --it_lo;
        const double t0 = it_lo->first, t1 = it_up->first;
        const double w = (t1 > t0) ? (target_time - t0) / (t1 - t0) : 0.0;
        const double omw = 1.0 - w;
        const HistoryRecord& A = it_lo->second;
        const HistoryRecord& B = it_up->second;
        HistoryRecord& R = out.record;
        R.valid                            = A.valid || B.valid;
        R.est_head_rotvec_4b               = omw * A.est_head_rotvec_4b               + w * B.est_head_rotvec_4b;
        R.est_head_rotvec_4a               = omw * A.est_head_rotvec_4a               + w * B.est_head_rotvec_4a;
        R.canal_irr_omega_2a               = omw * A.canal_irr_omega_2a               + w * B.canal_irr_omega_2a;
        R.canal_alpha_2a                   = omw * A.canal_alpha_2a                   + w * B.canal_alpha_2a;
        R.canal_luen_omega_2b              = omw * A.canal_luen_omega_2b              + w * B.canal_luen_omega_2b;
        R.oto_irr_force_2a                 = omw * A.oto_irr_force_2a                 + w * B.oto_irr_force_2a;
        R.oto_luen_force_2b                = omw * A.oto_luen_force_2b                + w * B.oto_luen_force_2b;
        R.estimated_rotation_head_to_world = omw * A.estimated_rotation_head_to_world + w * B.estimated_rotation_head_to_world;
        R.trunk_rotation_world             = omw * A.trunk_rotation_world             + w * B.trunk_rotation_world;
        R.trunk_omega_world                = omw * A.trunk_omega_world                + w * B.trunk_omega_world;
        R.head_linear_velocity             = omw * A.head_linear_velocity             + w * B.head_linear_velocity;
        R.est_neck_rotvec_1a3              = omw * A.est_neck_rotvec_1a3              + w * B.est_neck_rotvec_1a3;
        R.est_neck_omega_1a3               = omw * A.est_neck_omega_1a3               + w * B.est_neck_omega_1a3;
        R.mahony_omega_4b                  = omw * A.mahony_omega_4b                  + w * B.mahony_omega_4b;
        R.est_lin_vel                      = omw * A.est_lin_vel                      + w * B.est_lin_vel;
        R.est_lin_pos                      = omw * A.est_lin_pos                      + w * B.est_lin_pos;
        R.cuneate_shift_3b                 = omw * A.cuneate_shift_3b                 + w * B.cuneate_shift_3b;
        R.cuneate_shift_vel_3b             = omw * A.cuneate_shift_vel_3b             + w * B.cuneate_shift_vel_3b;
        R.cortical_vol_torque              = omw * A.cortical_vol_torque              + w * B.cortical_vol_torque;
        R.traj_rot_1a                      = omw * A.traj_rot_1a                      + w * B.traj_rot_1a;
        R.traj_vel_1b                      = omw * A.traj_vel_1b                      + w * B.traj_vel_1b;
        R.traj_acc_1b                      = omw * A.traj_acc_1b                      + w * B.traj_acc_1b;
        R.traj_trans_acc_1b                = omw * A.traj_trans_acc_1b                + w * B.traj_trans_acc_1b;
        R.eff_tonic_tilt_3a                = omw * A.eff_tonic_tilt_3a                + w * B.eff_tonic_tilt_3a;
        R.eff_canal_vel_3a                 = omw * A.eff_canal_vel_3a                 + w * B.eff_canal_vel_3a;
        R.eff_phasic_eta_3a                = omw * A.eff_phasic_eta_3a                + w * B.eff_phasic_eta_3a;
        R.traj_rot_1c                      = omw * A.traj_rot_1c                      + w * B.traj_rot_1c;
        R.traj_vel_1c                      = omw * A.traj_vel_1c                      + w * B.traj_vel_1c;
        R.brainstem_vcr_torque             = omw * A.brainstem_vcr_torque             + w * B.brainstem_vcr_torque;
        R.spinovest_xi_low                 = omw * A.spinovest_xi_low                 + w * B.spinovest_xi_low;
        R.spinovest_om_low                 = omw * A.spinovest_om_low                 + w * B.spinovest_om_low;
        R.raw_lig_pac                      = omw * A.raw_lig_pac                      + w * B.raw_lig_pac;
        R.raw_lig_golgi                    = omw * A.raw_lig_golgi                    + w * B.raw_lig_golgi;
        R.voluntary_activity_gate          = omw * A.voluntary_activity_gate          + w * B.voluntary_activity_gate;

        auto lerpV = [&](const std::vector<double>& va, const std::vector<double>& vb, std::vector<double>& vo) {
            if (!va.empty() && va.size() == vb.size()) {
                vo.resize(va.size());
                for (size_t i = 0; i < vo.size(); ++i) vo[i] = omw * va[i] + w * vb[i];
            }
        };
        lerpV(A.cortical_vol_null_wrench, B.cortical_vol_null_wrench, R.cortical_vol_null_wrench);
        lerpV(A.traj_q_null_1c,           B.traj_q_null_1c,           R.traj_q_null_1c);
        lerpV(A.traj_qd_null_1c,          B.traj_qd_null_1c,          R.traj_qd_null_1c);
        if (interpolate_vectors) {
            lerpV(A.raw_spindle_ia_rate,                  B.raw_spindle_ia_rate,                  R.raw_spindle_ia_rate);
            lerpV(A.raw_spindle_ii_rate,                  B.raw_spindle_ii_rate,                  R.raw_spindle_ii_rate);
            lerpV(A.spinal_ccr_drive,                     B.spinal_ccr_drive,                     R.spinal_ccr_drive);
            lerpV(A.spinal_motor_excitations,             B.spinal_motor_excitations,             R.spinal_motor_excitations);
            lerpV(A.spinal_gamma_dyn_commands,            B.spinal_gamma_dyn_commands,            R.spinal_gamma_dyn_commands);
            lerpV(A.spinal_gamma_stat_commands,           B.spinal_gamma_stat_commands,           R.spinal_gamma_stat_commands);
            lerpV(A.expected_normalized_fiber_lengths,    B.expected_normalized_fiber_lengths,    R.expected_normalized_fiber_lengths);
            lerpV(A.expected_normalized_fiber_velocities, B.expected_normalized_fiber_velocities, R.expected_normalized_fiber_velocities);
            lerpV(A.raw_gto_ib_rate,                      B.raw_gto_ib_rate,                      R.raw_gto_ib_rate);
            lerpV(A.planned_voluntary_alpha,              B.planned_voluntary_alpha,              R.planned_voluntary_alpha);
        }
    }

    if (need_lin_acc) {
        const double fd_win = 0.001;
        const double prev_t = target_time - fd_win;
        auto it_prev = std::lower_bound(history.begin(), history.end(), prev_t, cmp);
        if (it_prev != history.end() && it_prev != history.begin()) {
            auto it_p0 = it_prev; --it_p0;
            const double wp = (it_prev->first > it_p0->first) ? (prev_t - it_p0->first) / (it_prev->first - it_p0->first) : 0.0;
            const SimTK::Vec3 v_prev = (1.0 - wp) * it_p0->second.head_linear_velocity + wp * it_prev->second.head_linear_velocity;
            out.linear_acceleration = (out.record.head_linear_velocity - v_prev) / fd_win;
        }
    }
    return out;
}

void HeadNeckNeuralController::computeStateVariableDerivatives(const SimTK::State& state) const {
    if (is_calibrating_baseline) return;
    if (!is_initialized) {
        initializeGeometryAndBaseline(state);
    }
    double urgency_now = get_urgency();

    // Optional Superior Colliculus Coordinated Eye-Head Gaze Synergy (strictly inactive when enable_eye_head_synergy == false)
    SimTK::Vec3 syn_xi_curr(
        state_variable_synergy_xi[0]->getValue(state),
        state_variable_synergy_xi[1]->getValue(state),
        state_variable_synergy_xi[2]->getValue(state));
    SimTK::Vec3 syn_xi_dot = -4.0 * syn_xi_curr;
    if (get_enable_eye_head_synergy() && fix_eyes_gate_out && fix_conj_rot_out) {
        const double eyes_g = fix_eyes_gate_out->getValue(state);
        if (eyes_g > 0.05) {
            const SimTK::Vec3 eye_xi_H = fix_conj_rot_out->getValue(state);
            const SimTK::Vec3 fov_err_H = fix_fov_err_out ? fix_fov_err_out->getValue(state) : SimTK::Vec3(0.0);
            const SimTK::Vec3 tot_ecc_H = eye_xi_H + fov_err_H;
            const double ecc_mag = tot_ecc_H.norm();
            const double dz_eh = std::max(0.01, get_eye_head_deadzone_rad());
            if (ecc_mag > dz_eh) {
                const double excess = (ecc_mag - dz_eh) * smoothstep01((ecc_mag - dz_eh) / std::max(0.03, 0.5 * dz_eh));
                // Map excess ocular gaze eccentricity from skull H -> World frame using internal Mahony observer attitude!
                double q0s = state_variable_observer_quaternion[0]->getValue(state);
                double q1s = state_variable_observer_quaternion[1]->getValue(state);
                double q2s = state_variable_observer_quaternion[2]->getValue(state);
                double q3s = state_variable_observer_quaternion[3]->getValue(state);
                const double qns = std::sqrt(q0s * q0s + q1s * q1s + q2s * q2s + q3s * q3s);
                if (qns > 1e-6) { q0s /= qns; q1s /= qns; q2s /= qns; q3s /= qns; }
                const SimTK::Mat33 R_est_HW_syn = get_enable_mahony()
                    ? SimTK::Rotation(SimTK::Quaternion(q0s, q1s, q2s, q3s)).asMat33()
                    : baseline_R_head_to_world.asMat33();
                const SimTK::Vec3 cur_xi_head_W = logSO3(R_est_HW_syn * (~baseline_R_head_to_world.asMat33()));
                const SimTK::Vec3 delta_xi_W = eyes_g * std::clamp(get_K_eye_head_synergy(), 0.0, 1.5)
                    * (R_est_HW_syn * ((excess / ecc_mag) * tot_ecc_H));
                const SimTK::Vec3 target_syn_W = logSO3(expSO3(delta_xi_W) * expSO3(cur_xi_head_W));
                syn_xi_dot = (target_syn_W - syn_xi_curr) / 0.065;
            } else {
                // Hold achieved head gaze posture while eye remains comfortably inside central deadzone
                syn_xi_dot = -0.15 * syn_xi_curr;
            }
            const double syn_act = smoothstep01((syn_xi_curr.norm() + 2.0 * std::max(0.0, ecc_mag - dz_eh)) / 0.06);
            urgency_now = std::max(urgency_now, 0.35 * eyes_g * syn_act);
        }
    }
    for (int i = 0; i < 3; ++i) {
        state_variable_synergy_xi[i]->setDerivative(state, syn_xi_dot[i]);
    }

    const double tau3_base = computeEffectiveTrajectoryTau3(get_trajectory_tau(), urgency_now);

    // 1. Isotropic 3rd-order jerk-limited trajectory planner on SE(3) = so(3) x R^3
    SimTK::Vec3 xi_des = get_desired_rotation_vec();
    if (get_enable_gaze_ray_priority()) {
        SimTK::Vec3 s0 = get_gaze_ray_local_dir();
        SimTK::Vec3 sd = get_desired_gaze_dir();
        if (s0.normSqr() > 1e-12 && sd.normSqr() > 1e-12) {
            s0 = s0.normalize();
            sd = sd.normalize();
            const SimTK::Vec3 crs = s0 % sd;
            const double cn = crs.norm();
            const double th = std::atan2(cn, std::clamp(~s0 * sd, -1.0, 1.0));
            xi_des = (cn > 1e-10) ? ((th / cn) * crs) : SimTK::Vec3(0.0);
        }
    }
    if (get_enable_eye_head_synergy() && syn_xi_curr.normSqr() > 1e-12) {
        xi_des = logSO3(expSO3(syn_xi_curr) * expSO3(xi_des));
    }
    const SimTK::Vec3 p_des  = get_desired_translation_vec();
    SimTK::Vec3 traj_xi(0.0), traj_om(0.0), traj_al(0.0);
    SimTK::Vec3 traj_p(0.0),  traj_v(0.0),  traj_a(0.0);
    for (int i = 0; i < 3; ++i) {
        traj_xi[i] = state_variable_traj_rot[i]->getValue(state);
        traj_om[i] = state_variable_traj_vel[i]->getValue(state);
        traj_al[i] = state_variable_traj_acc[i]->getValue(state);
    }
    // Physiological human head-turn main sequence (Zangemeister et al. 1981; Goossens & Van Opstal 1997):
    // duration scales smoothly with remaining SO(3) geodesic excursion ||xi_des - traj_xi||.
    const double tau3 = isV2PlantMode() ? (tau3_base * (1.0 + 0.55 * (xi_des - traj_xi).norm())) : tau3_base;
    const double w3   = 1.0 / tau3;
    const double w3_2 = w3 * w3;
    const double w3_3 = w3_2 * w3;
    for (int i = 0; i < 3; ++i) {
        state_variable_traj_rot[i]->setDerivative(state, traj_om[i]);
        state_variable_traj_vel[i]->setDerivative(state, traj_al[i]);
        state_variable_traj_acc[i]->setDerivative(state, w3_3 * (xi_des[i] - traj_xi[i]) - 3.0 * w3_2 * traj_om[i] - 3.0 * w3 * traj_al[i]);

        traj_p[i] = state_variable_traj_pos[i]->getValue(state);
        traj_v[i] = state_variable_traj_tvel[i]->getValue(state);
        traj_a[i] = state_variable_traj_tacc[i]->getValue(state);
        state_variable_traj_pos[i]->setDerivative(state, traj_v[i]);
        state_variable_traj_tvel[i]->setDerivative(state, traj_a[i]);
        state_variable_traj_tacc[i]->setDerivative(state, w3_3 * (p_des[i] - traj_p[i]) - 3.0 * w3_2 * traj_v[i] - 3.0 * w3 * traj_a[i]);
    }

    const double noise_time = state.getTime();
    const double global_noise_scale = std::max(0.0, get_noise_scale());
    const bool use_snoise = get_enable_sensor_noise() && (global_noise_scale > 1e-9);
    const double s_scale  = use_snoise ? global_noise_scale : 0.0;
    const int n_mus = static_cast<int>(active_muscle_indices.size());
    if (use_snoise) {
        noise_bank.ensureCapacity(noise_time, get_noise_seed(), std::max(1, n_mus), get_enable_gto_reflex());
    }

    // 2. Semicircular Canals (6 anatomical planes) & Luenberger Inverse Observer + Velocity Storage in Skull Frame
    double reg_out[6] = {0.0}, irr_out[6] = {0.0};

    constexpr double reg_canal_t1 = 0.0175, reg_canal_t2 = 0.0027;
    constexpr double reg_passband_gain = 2.83 * (reg_canal_t2 / reg_canal_t1);  // 0.4366285714
    constexpr double irr_passband_gain = 27.09 * (0.0006 / 0.0300);             // 0.5418000000
    constexpr double luen_c_ft = reg_canal_t2 / reg_canal_t1;
    constexpr double luen_c_sw = 1.0 - luen_c_ft;

    evaluateBilateralCanalAfferents(state, reg_out, irr_out, true, use_snoise, noise_time, s_scale, true);
    const SimTK::Vec3 reg_omega_raw = (0.5 / reg_passband_gain) * (
        right_canal_inverse_matrix * SimTK::Vec3(reg_out[0], reg_out[1], reg_out[2]) +
        left_canal_inverse_matrix  * SimTK::Vec3(reg_out[3], reg_out[4], reg_out[5]));
    const SimTK::Vec3 irr_omega_raw = (0.5 / irr_passband_gain) * (
        right_canal_inverse_matrix * SimTK::Vec3(irr_out[0], irr_out[1], irr_out[2]) +
        left_canal_inverse_matrix  * SimTK::Vec3(irr_out[3], irr_out[4], irr_out[5]));

    const double w_dim = std::clamp(get_vor_dimorphic_irr_share(), 0.0, 0.5);
    SimTK::Vec3 luen_omega_H(0.0), vs_omega_H(0.0), fused_canal_H(0.0);
    for (int i = 0; i < 3; ++i) {
        const double ls = state_variable_luen_omega[i]->getValue(state);
        vs_omega_H[i]   = state_variable_vs_omega[i]->getValue(state);
        state_variable_luen_omega[i]->setDerivative(state, (reg_omega_raw[i] - ls) / reg_canal_t1);
        const double luen_i = luen_c_sw * ls + luen_c_ft * reg_omega_raw[i];
        luen_omega_H[i]  = (w_dim > 1e-9) ? ((1.0 - w_dim) * luen_i + w_dim * irr_omega_raw[i]) : luen_i;
        fused_canal_H[i] = luen_omega_H[i] + vs_omega_H[i];
    }

    // 3. 3D Otolith Maculae & Luenberger Specific-Force Observer in Skull Frame
    const SimTK::Rotation R_HW_now = cached_skull->getTransformInGround(state).R();
    const SimTK::Vec3 g_world(0.0, -9.81, 0.0);
    const SimTK::Vec3 v_sk_W = cached_skull->getVelocityInGround(state)[1];
    const double tau_acc_f = std::clamp(get_tau_oto_acc_filt(), 0.0010, 0.0250);
    SimTK::Vec3 lin_acc_W(0.0);
    for (int i = 0; i < 3; ++i) {
        const double vt = state_variable_oto_vel_track[i] ? state_variable_oto_vel_track[i]->getValue(state) : v_sk_W[i];
        lin_acc_W[i] = (v_sk_W[i] - vt) / tau_acc_f;
        if (state_variable_oto_vel_track[i]) {
            state_variable_oto_vel_track[i]->setDerivative(state, lin_acc_W[i]);
        }
    }
    SimTK::Vec3 f_gif_H = (~R_HW_now) * (lin_acc_W - g_world);
    const double oto_vest_scale = 0.5 * ((get_enable_right_vestibular() ? 1.0 : 0.0) + (get_enable_left_vestibular() ? 1.0 : 0.0));
    const double oto_gvs_res = get_enable_gvs() ? get_gvs_otolith_residual_gain() : 0.0;
    if (oto_vest_scale < 0.999999 || std::abs(oto_gvs_res) > 1e-12) {
        const SimTK::Vec3 f_head0 = -(~baseline_R_head_to_world.asMat33()) * g_world;
        f_gif_H = f_head0 + oto_vest_scale * (f_gif_H - f_head0);
        if (std::abs(oto_gvs_res) > 1e-12 && oto_vest_scale > 0.0) {
            double iL = 0.0, iR = 0.0;
            evaluateGvsRawCurrents(state.getTime(), iL, iR);
            const double i_l_tilde = get_enable_left_vestibular()  ? shapeGvsEarCurrent(iL) : 0.0;
            const double i_r_tilde = get_enable_right_vestibular() ? shapeGvsEarCurrent(iR) : 0.0;
            f_gif_H[2] += oto_vest_scale * oto_gvs_res * 0.5 * (i_l_tilde - i_r_tilde);
        }
    }

    constexpr double reg_adp_r = 37.4 / 66.0, irr_adp_r = 37.4 / 245.0;
    constexpr double reg_adp_tau = 1.0, irr_adp_tau = 0.25;
    constexpr double reg_t1 = 0.0276, reg_pb = 0.0175;
    constexpr double irr_t1 = 0.0272, irr_pb = 0.0070;
    constexpr double reg_pg = 66.0 / 9.81, irr_pg = 245.0 / 9.81;
    constexpr double reg_ft = reg_t1 / reg_pb, reg_sw = 1.0 - reg_ft;
    constexpr double irr_ft = irr_t1 / irr_pb, irr_sw = 1.0 - irr_ft;
    constexpr double luen_ft = reg_pb / reg_t1, luen_sw = 1.0 - luen_ft;
    constexpr double luen_adp_tau = reg_adp_tau / reg_adp_r;
    constexpr double luen_adp_w   = (1.0 / reg_adp_r) - 1.0;

    // Coordinate-free hair-bundle radial tanh saturation in the macular shear plane orthogonal to resting gravity
    SimTK::Vec3 irr_stage1_vec(0.0);
    for (int i = 0; i < 3; ++i) {
        const double ia = state_variable_irregular_otolith_adapt[i]->getValue(state);
        state_variable_irregular_otolith_adapt[i]->setDerivative(state, (f_gif_H[i] - ia) / irr_adp_tau);
        irr_stage1_vec[i] = (irr_adp_r - 1.0) * ia + f_gif_H[i];
    }
    const double hair_tanh = std::max(0.0, get_phasic_oto_tanh_mps2());
    if (hair_tanh > 1e-6) {
        const SimTK::Vec3 u_up0_H = (~baseline_R_head_to_world.asMat33()) * SimTK::Vec3(0.0, 1.0, 0.0);
        const SimTK::Vec3 axial_part = (~u_up0_H * irr_stage1_vec) * u_up0_H;
        const SimTK::Vec3 shear_part = irr_stage1_vec - axial_part;
        irr_stage1_vec = axial_part + applyRadialTanhSat(shear_part, hair_tanh);
    }

    SimTK::Vec3 curr_irr_oto_H(0.0), curr_luen_oto_H(0.0);
    for (int i = 0; i < 3; ++i) {
        const double ra = state_variable_regular_otolith_adapt[i]->getValue(state);
        const double rm = state_variable_regular_otolith[i]->getValue(state);
        const double im = state_variable_irregular_otolith[i]->getValue(state);
        const double lm = state_variable_luenberger_otolith[i]->getValue(state);
        const double la = state_variable_luenberger_otolith_adapt[i]->getValue(state);

        state_variable_regular_otolith_adapt[i]->setDerivative(state, (f_gif_H[i] - ra) / reg_adp_tau);
        const double reg_s1 = (reg_adp_r - 1.0) * ra + f_gif_H[i];
        state_variable_regular_otolith[i]->setDerivative(state, (reg_s1 - rm) / reg_pb);
        double reg_rate = reg_pg * (reg_sw * rm + reg_ft * reg_s1);
        if (use_snoise) applyRegularOtolithNoise(reg_rate, reg_pg, i, noise_time, s_scale);
        const double reg_force = reg_rate / reg_pg;

        state_variable_luenberger_otolith[i]->setDerivative(state, (reg_force - lm) / reg_t1);
        const double luen_s1 = luen_sw * lm + luen_ft * reg_force;
        state_variable_luenberger_otolith_adapt[i]->setDerivative(state, (luen_s1 - la) / luen_adp_tau);
        curr_luen_oto_H[i] = luen_adp_w * la + luen_s1;

        state_variable_irregular_otolith[i]->setDerivative(state, (irr_stage1_vec[i] - im) / irr_pb);
        curr_irr_oto_H[i] = irr_sw * im + irr_ft * irr_stage1_vec[i];
        if (use_snoise) applyIrregularOtolithForceNoise(curr_irr_oto_H[i], i, noise_time, s_scale);
    }

    // 4. Spindle Fusimotor, Parallel Reference Cancellation, and Coordinate-Free d-DOF Decoder
    const double tau_spindle_ia_delay = std::clamp(get_tau_spindle_ia(), 0.0005, 0.0250);
    const double tau_spindle_ii_delay = std::clamp(get_tau_spindle_ii(), 0.0005, 0.0350);
    const double tau_agamma_delay     = std::clamp(get_tau_7b_gamma(),   0.0005, 0.0250);

    double q_obs = state_variable_observer_quaternion[0]->getValue(state);
    double q_obx = state_variable_observer_quaternion[1]->getValue(state);
    double q_oby = state_variable_observer_quaternion[2]->getValue(state);
    double q_obz = state_variable_observer_quaternion[3]->getValue(state);
    const double q_obn = std::sqrt(q_obs * q_obs + q_obx * q_obx + q_oby * q_oby + q_obz * q_obz);
    if (q_obn > 1e-6) { q_obs /= q_obn; q_obx /= q_obn; q_oby /= q_obn; q_obz /= q_obn; }
    const SimTK::Rotation R_est_HW(SimTK::Quaternion(q_obs, q_obx, q_oby, q_obz));
    const SimTK::Mat33 R_est_AW = R_est_HW.asMat33() * (~baseline_R_head_to_trunk.asMat33());

    const SimTK::Vec3 xi_cun_now(
        (get_enable_decoder() && state_variable_cuneate_rot[0]) ? state_variable_cuneate_rot[0]->getValue(state) : 0.0,
        (get_enable_decoder() && state_variable_cuneate_rot[1]) ? state_variable_cuneate_rot[1]->getValue(state) : 0.0,
        (get_enable_decoder() && state_variable_cuneate_rot[2]) ? state_variable_cuneate_rot[2]->getValue(state) : 0.0);
    double q_sens_der[32] = {0.0};
    for (int k = 0; k < std::min(num_neck_dofs, 32); ++k) {
        q_sens_der[k] = (get_enable_decoder() && state_variable_cuneate_q[k])
            ? state_variable_cuneate_q[k]->getValue(state)
            : 0.0;
    }
    const SimTK::Vec3 rfn_tr_xi_W(
        state_variable_rfn_tr_xi[0] ? state_variable_rfn_tr_xi[0]->getValue(state) : 0.0,
        state_variable_rfn_tr_xi[1] ? state_variable_rfn_tr_xi[1]->getValue(state) : 0.0,
        state_variable_rfn_tr_xi[2] ? state_variable_rfn_tr_xi[2]->getValue(state) : 0.0);
    const SimTK::Mat33 R_TW_now = expSO3(rfn_tr_xi_W) * baseline_R_trunk_to_world.asMat33();
    const SimTK::Mat33 R_WT = ~R_TW_now;
    const SimTK::Mat33 R_AT = R_WT * R_est_AW;
    const SimTK::Vec3 trunk_omega_W(
        state_variable_rfn_tr_om[0] ? state_variable_rfn_tr_om[0]->getValue(state) : 0.0,
        state_variable_rfn_tr_om[1] ? state_variable_rfn_tr_om[1]->getValue(state) : 0.0,
        state_variable_rfn_tr_om[2] ? state_variable_rfn_tr_om[2]->getValue(state) : 0.0);
    const double e_eng_pre = computeVoluntaryEngagement(urgency_now);
    const SimTK::Vec3 omega_est_A = R_AT * (baseline_R_head_to_trunk.asMat33() * fused_canal_H) - R_WT * trunk_omega_W;

    SimTK::Vec3 xi_neck_sens(0.0), om_neck_sens(0.0);
    evalSensorNeckKinematics(state, xi_neck_sens, om_neck_sens, nullptr, nullptr);
    const bool sp_canc_der = get_enable_fusimotor() && get_enable_efference_cancellation();
    SimTK::Vec3 plan_om_der(0.0);
    if (sp_canc_der) {
        const DelayedData del_1c_pre = getDelayedData(state.getTime(), 0.0145);
        if (!history.empty() && del_1c_pre.record.valid) {
            plan_om_der = del_1c_pre.record.traj_vel_1c;
        } else if (e_eng_pre > 1e-12) {
            plan_om_der = e_eng_pre * (R_WT * (traj_om - trunk_omega_W));
        }
    }
    // Angelaki et al. (2004, Nature) & Brooks & Cullen (2009): rFN bimodal neurons estimate
    // trunk rotation in space by integrating canal-minus-neck angular velocity (immune to
    // eyes-closed linear-sled somatogravic otolith tilt during LatEC).
    const double g_passive_tr = (state.getTime() > 0.050) ? (1.0 - 0.98 * e_eng_pre) : 0.0;
    const SimTK::Vec3 om_head_W = R_est_HW.asMat33() * fused_canal_H;
    const SimTK::Vec3 om_neck_W = R_TW_now * (om_neck_sens + plan_om_der);
    const SimTK::Vec3 om_tr_raw_W = g_passive_tr * applyDeadbandVec3(
        om_head_W - om_neck_W, std::max(0.008, get_thresh_vest_scc()));
    for (int i = 0; i < 3; ++i) {
        if (state_variable_rfn_tr_xi[i]) {
            state_variable_rfn_tr_xi[i]->setDerivative(state, om_tr_raw_W[i] - rfn_tr_xi_W[i] / 12.0);
        }
        if (state_variable_rfn_tr_om[i]) {
            state_variable_rfn_tr_om[i]->setDerivative(state, (om_tr_raw_W[i] - trunk_omega_W[i]) / 0.025);
        }
    }
    double qd_est_pinv[32] = {0.0};
    for (int k = 0; k < std::min(num_neck_dofs, 32); ++k) {
        qd_est_pinv[k] = J_omega_pinv(k, 0) * omega_est_A[0]
                       + J_omega_pinv(k, 1) * omega_est_A[1]
                       + J_omega_pinv(k, 2) * omega_est_A[2];
    }

    double clean_ccr_ia_rates[160] = {0.0};
    double est_dl[160] = {0.0}, est_vl[160] = {0.0}, cun_dl[160] = {0.0};
    const int n_mus_cap = std::min(n_mus, 160);
    if (n_mus_cap > 0) {
        const auto& muscles_ref = getModel().getMuscles();
        double ia_buf[160] = {0.0}, ii_buf[160] = {0.0};
        double gd_buf[160] = {0.0}, gs_buf[160] = {0.0}, el_buf[160] = {0.0}, elp_buf[160] = {0.0};
        const bool has_ia = sampleDelayedVector(state.getTime(), tau_spindle_ia_delay, &HistoryRecord::raw_spindle_ia_rate, ia_buf, n_mus_cap);
        const bool has_ii = sampleDelayedVector(state.getTime(), tau_spindle_ii_delay, &HistoryRecord::raw_spindle_ii_rate, ii_buf, n_mus_cap);
        const bool has_gm =
            sampleDelayedVector(state.getTime(), tau_agamma_delay, &HistoryRecord::spinal_gamma_dyn_commands, gd_buf, n_mus_cap) &&
            sampleDelayedVector(state.getTime(), tau_agamma_delay, &HistoryRecord::spinal_gamma_stat_commands, gs_buf, n_mus_cap) &&
            sampleDelayedVector(state.getTime(), tau_agamma_delay, &HistoryRecord::expected_normalized_fiber_lengths, el_buf, n_mus_cap) &&
            sampleDelayedVector(state.getTime(), tau_agamma_delay, &HistoryRecord::expected_normalized_fiber_velocities, elp_buf, n_mus_cap);

        const double k_gd = get_enable_fusimotor() ? std::clamp(get_K_gamma_dyn(),  0.0, 1.0) : 0.0;
        const double k_gs = get_enable_fusimotor() ? std::clamp(get_K_gamma_stat(), 0.0, 1.0) : 0.0;
        const double th_ia = std::max(0.0, get_thresh_spindle_ia());
        const double th_ii = std::max(0.0, get_thresh_spindle_ii());
        double max_dq_der = 0.0;
        const bool sensor_ma_der = (get_premotor_allocator_mode() == 4);
        for (int k = 0; k < std::min(num_neck_dofs, 32); ++k) {
            const double dqk_der = sensor_ma_der ? q_sens_der[k] : (neck_coords[k]->getValue(state) - neck_q0[k]);
            max_dq_der = std::max(max_dq_der, std::abs(dqk_der));
        }
        if (max_dq_der > 0.08) {
            double w_ex_der = 0.0;
            evaluateMomentArmMatrix(state, w_ex_der);
        }
        const double* q0_ma = flat_J_curr.data();

        for (int mi = 0; mi < n_mus_cap; ++mi) {
            const double u0_a = cached_minimum_excitations[mi];
            const double L0_n = baseline_normalized_fiber_lengths[mi];
            double arr_gd = has_gm ? gd_buf[mi]  : (100.0 * k_gd * (0.25 + 0.75 * u0_a));
            double arr_gs = has_gm ? gs_buf[mi]  : (100.0 * k_gs * u0_a);
            double exp_L  = has_gm ? el_buf[mi]  : L0_n;
            double exp_Lp = has_gm ? elp_buf[mi] : 0.0;

            const double fd_st = state_variable_spindle_dynamic_fusimotor[mi]->getValue(state);
            const double fs_st = state_variable_spindle_static_fusimotor[mi]->getValue(state);
            const double fd_tgt = (arr_gd * arr_gd) / (arr_gd * arr_gd + 3600.0);
            const double fs_tgt = (arr_gs * arr_gs) / (arr_gs * arr_gs + 3600.0);
            state_variable_spindle_dynamic_fusimotor[mi]->setDerivative(state, (fd_tgt - fd_st) / 0.070);
            state_variable_spindle_static_fusimotor[mi]->setDerivative(state,  (fs_tgt - fs_st) / 0.205);

            double ia_val = has_ia
                ? ia_buf[mi]
                : (cached_primary_afferent_outputs[mi] ? cached_primary_afferent_outputs[mi]->getValue(state) : baseline_primary_afferent_rates[mi]);
            double ii_val = has_ii
                ? ii_buf[mi]
                : (cached_secondary_afferent_outputs[mi] ? cached_secondary_afferent_outputs[mi]->getValue(state) : baseline_secondary_afferent_rates[mi]);
            if (use_snoise && !has_ia) applySpindleNoise(ia_val, 24,         0.35, 0.025, mi, noise_time, s_scale);
            if (use_snoise && !has_ii) applySpindleNoise(ii_val, 24 + n_mus, 0.20, 0.015, mi, noise_time, s_scale);

            double ref_ia = 0.0, ref_ii = 0.0, kap = 1.0;
            evaluateReferenceMileusnicSpindle(mi, exp_L, exp_Lp, fd_st, fs_st, arr_gs, ref_ia, ref_ii, kap);
            double exp_ia = baseline_primary_afferent_rates[mi]   + (ref_ia - baseline_reference_ia_rates[mi]);
            double exp_ii = baseline_secondary_afferent_rates[mi] + (ref_ii - baseline_reference_ii_rates[mi]);
            const double gd0 = 100.0 * k_gd * (0.25 + 0.75 * u0_a);
            const double gs0 = 100.0 * k_gs * u0_a;
            const double fd0 = (gd0 * gd0) / (gd0 * gd0 + 3600.0);
            const double fs0 = (gs0 * gs0) / (gs0 * gs0 + 3600.0);
            const double kap0 = 1.0 + (0.2592 * fd0) / std::max(0.015, 0.0605 - 0.046 * fs0);
            if (!get_enable_efference_cancellation()) {
                exp_ia = baseline_primary_afferent_rates[mi];
                exp_ii = baseline_secondary_afferent_rates[mi];
                kap = kap0;
            }
            const double raw_d_ia = (ia_val - exp_ia) * (std::max(1.0, kap0) / std::max(1.0, kap));
            const double raw_d_ii = (ii_val - exp_ii);
            clean_ccr_ia_rates[mi] = std::clamp(std::max(0.0, applyBiologicalDeadband(raw_d_ia, th_ia)), 0.0, 500.0);

            const double net_ia = applyBiologicalDeadband(raw_d_ia, th_ia);
            const double net_ii = applyBiologicalDeadband(raw_d_ii, th_ii);
            const double a0_mi  = (mi < static_cast<int>(baseline_muscle_activations.size())) ? baseline_muscle_activations[mi] : u0_a;
            const double act_now = std::clamp(a0_mi + (state_variable_eff_act[mi] ? state_variable_eff_act[mi]->getValue(state) : 0.0), 0.001, 1.0);
            const double u_plan_ref = std::max(baseline_muscle_activations[mi], last_voluntary_alpha_excitations[mi]);
            const double recon_len = computeTendonCompensatedMtuLength(
                cached_fiber_length_scales[mi] * net_ii,
                act_now,
                u_plan_ref,
                cached_tendon_slack_lengths[mi],
                get_enable_efference_cancellation());

            const double u_est = last_alpha_motor_excitations[mi];
            const double w_tau = 0.5 * (1.0 + std::tanh((u_est - act_now) / 0.005));
            const bool use_sz_tau = get_enable_size_principle_recruitment();
            const double tau_a_hi = use_sz_tau ? cached_tau_act[mi] : 0.010;
            const double tau_d_lo = use_sz_tau ? cached_tau_deact[mi] : 0.025;
            const double tau_a = tau_d_lo + (tau_a_hi - tau_d_lo) * w_tau;
            const double da_dt = (u_est - act_now) / tau_a;

            double r_dot_qd = 0.0;
            const int m_base = mi * num_neck_dofs;
            for (int k = 0; k < std::min(num_neck_dofs, 32); ++k) r_dot_qd += q0_ma[m_base + k] * qd_est_pinv[k];
            const double eff_sc = std::max(1e-4, cached_optimal_fiber_lengths[mi] * cached_cosine_pennation_angles[mi]);
            const double Lp_cun = get_enable_efference_cancellation()
                ? (-(r_dot_qd + 0.049 * cached_tendon_slack_lengths[mi] * da_dt) / eff_sc)
                : 0.0;
            const double ref_ii_c = evaluateCuneateNeutralReferenceII(L0_n, Lp_cun, fs_st, arr_gs);
            const double exp_ii_c = get_enable_efference_cancellation()
                ? (baseline_secondary_afferent_rates[mi] + (ref_ii_c - baseline_reference_ii_rates[mi]))
                : baseline_secondary_afferent_rates[mi];
            const double dl_cun = cached_fiber_length_scales[mi] * applyBiologicalDeadband(ii_val - exp_ii_c, th_ii);
            cun_dl[mi] = computeTendonCompensatedMtuLength(dl_cun, act_now, baseline_muscle_activations[mi], cached_tendon_slack_lengths[mi], get_enable_efference_cancellation());

            const double sp_dl = state_variable_spindle_length_change[mi]->getValue(state);
            const double sp_vl = state_variable_spindle_velocity[mi]->getValue(state);
            const double dyn_ia = net_ia - 1.37931034 * net_ii;
            const double vel_err = (recon_len - sp_dl) / 0.020;
            const double vel_ia  = cached_primary_afferent_velocity_scales[mi] * dyn_ia;
            state_variable_spindle_length_change[mi]->setDerivative(state, sp_vl + (recon_len - sp_dl) / 0.008);
            state_variable_spindle_velocity[mi]->setDerivative(state, (vel_err + vel_ia - sp_vl) / 0.004);
            est_dl[mi] = sp_dl;
            est_vl[mi] = sp_vl;
        }

        if (get_enable_decoder() && num_neck_dofs > 0) {
            const int d_dec = std::min(num_neck_dofs, 32);
            const bool use_gf_dec = (get_premotor_allocator_mode() == 4 && gf_initialized
                && static_cast<int>(scratch_D_kin_gf.size()) >= d_dec * n_mus_cap
                && static_cast<int>(gf_D_kin[0].size()) >= d_dec * n_mus_cap);
            const bool use_poe_dec = use_gf_dec && isV2PlantMode();
            if (use_gf_dec) {
                evalKinematicDecoderFromGF(state, d_dec, n_mus_cap, scratch_D_kin_gf.data());
            }
            double q_arr_der[32] = {0.0}, qd_arr_der[32] = {0.0}, qc_arr_der[32] = {0.0};
            for (int r = 0; r < num_neck_dofs; ++r) {
                double sq = 0.0, sv = 0.0, sc = 0.0;
                for (int m = 0; m < n_mus_cap; ++m) {
                    const double dw_0   = proprioceptive_decoder_d(r, m);
                    const double dw_tan = (use_gf_dec && r < d_dec) ? scratch_D_kin_gf[r * n_mus_cap + m] : dw_0;
                    const double dw_sec = (use_poe_dec && r < d_dec) ? (0.5 * (dw_0 + dw_tan)) : dw_tan;
                    sq += dw_sec * est_dl[m];
                    sv += dw_tan * est_vl[m];
                    sc += dw_sec * cun_dl[m];
                }
                estimated_neck_q[r]  = sq;
                estimated_neck_qd[r] = sv;
                cuneate_neck_q[r]    = sc;
                if (r < 32) { q_arr_der[r] = sq; qd_arr_der[r] = sv; qc_arr_der[r] = sc; }
            }
            if (use_poe_dec) {
                evalPoENeckKinematics(q_arr_der, qd_arr_der, d_dec, estimated_neck_rotvec, &estimated_neck_omega);
                evalPoENeckKinematics(qc_arr_der, nullptr,   d_dec, cuneate_posture_rotvec, nullptr);
            } else {
                estimated_neck_rotvec  = mulMatVec3(J_omega_d, estimated_neck_q);
                estimated_neck_omega   = mulMatVec3(J_omega_d, estimated_neck_qd);
                cuneate_posture_rotvec = mulMatVec3(J_omega_d, cuneate_neck_q);
            }
            const double b_sh = std::clamp(get_shift_station_blend(), 0.0, 1.0);
            cuneate_posture_shift_m = 0.945 * mulBlendedJstaVec(b_sh, J_c1_d, J_com_d, cuneate_neck_q);
        } else {
            estimated_neck_q.setToZero();
            estimated_neck_qd.setToZero();
            cuneate_neck_q.setToZero();
            estimated_neck_rotvec = SimTK::Vec3(0.0);
            estimated_neck_omega  = SimTK::Vec3(0.0);
            cuneate_posture_rotvec = SimTK::Vec3(0.0);
            cuneate_posture_shift_m = SimTK::Vec3(0.0);
        }
    }
    for (int i = 0; i < 3; ++i) {
        const double xc = state_variable_cuneate_rot[i]->getValue(state);
        const double tc = get_enable_decoder() ? cuneate_posture_rotvec[i] : 0.0;
        state_variable_cuneate_rot[i]->setDerivative(state, (tc - xc) / 0.05);
    }
    for (int k = 0; k < 32; ++k) {
        if (!state_variable_cuneate_q[k]) continue;
        const double qk = state_variable_cuneate_q[k]->getValue(state);
        const double tk = (get_enable_decoder() && k < num_neck_dofs && k < cuneate_neck_q.size()) ? cuneate_neck_q[k] : 0.0;
        state_variable_cuneate_q[k]->setDerivative(state, (tk - qk) / 0.012);
    }

    // 5. Cerebellar SE2(3) Mahony Observer on SO(3) x R^6
    const double tau_2a_vn    = std::clamp(get_tau_2a_vn(),    0.0005, 0.0200);
    const double tau_2b_cb    = std::clamp(get_tau_2b_cb(),    0.0005, 0.0200);
    const double tau_3b_cun   = std::clamp(get_tau_3b_cun(),   0.0005, 0.0250);
    const double tau_4a_unc   = std::clamp(get_tau_4a_unc(),   0.0005, 0.0150);
    const double tau_4b_thal  = std::clamp(get_tau_4b_thal(),  0.0020, 0.0400);
    const double tau_7a_alpha = std::clamp(get_tau_7a_alpha(), 0.0005, 0.0150);
    const double tau_emd_s    = std::clamp(get_tau_emd_s(),    0.0000, 0.0400);
    const double tau_1a_tilt  = std::max(0.0020, 0.0090 + (tau_2b_cb - 0.0030) + (tau_7a_alpha - 0.0025) + tau_emd_s);
    const double tau_1b_can   = std::max(0.0020, 0.0100 + (tau_2a_vn - 0.0020) - (tau_4a_unc - 0.0015) + (tau_7a_alpha - 0.0025) + tau_emd_s);

    DelayedData del_2b = getDelayedData(state.getTime(), tau_2b_cb);
    DelayedData del_3b = getDelayedData(state.getTime(), tau_3b_cun);
    DelayedData del_4b = getDelayedData(state.getTime(), tau_4b_thal);

    const SimTK::Vec3 omega_H_cb = (!history.empty() && del_2b.record.valid) ? del_2b.record.canal_luen_omega_2b : fused_canal_H;
    const SimTK::Vec3 f_oto_H_cb = (!history.empty() && del_2b.record.valid) ? del_2b.record.oto_luen_force_2b   : curr_luen_oto_H;
    mahony_omega_cached = baseline_R_head_to_trunk.asMat33() * omega_H_cb;

    const SimTK::Vec3 est_lin_v(
        state_variable_observer_velocity[0]->getValue(state),
        state_variable_observer_velocity[1]->getValue(state),
        state_variable_observer_velocity[2]->getValue(state));
    const SimTK::Vec3 est_lin_p(
        state_variable_observer_position[0]->getValue(state),
        state_variable_observer_position[1]->getValue(state),
        state_variable_observer_position[2]->getValue(state));

    const SimTK::Vec3 xi_head_now = logSO3(R_est_HW.asMat33() * (~baseline_R_head_to_world.asMat33()));
    const SimTK::Vec3 del_xi_head = (!get_enable_mahony()) ? SimTK::Vec3(0.0)
        : ((!history.empty() && del_4b.record.valid) ? del_4b.record.est_head_rotvec_4b : xi_head_now);
    const SimTK::Vec3 del_om_head = (!get_enable_mahony()) ? SimTK::Vec3(0.0)
        : ((!history.empty() && del_4b.record.valid) ? del_4b.record.mahony_omega_4b    : mahony_omega_cached);
    const SimTK::Vec3 del_obs_p   = (!get_enable_mahony()) ? SimTK::Vec3(0.0)
        : ((!history.empty() && del_4b.record.valid) ? del_4b.record.est_lin_pos        : est_lin_p);
    const SimTK::Vec3 del_obs_v   = (!get_enable_mahony()) ? SimTK::Vec3(0.0)
        : ((!history.empty() && del_4b.record.valid) ? del_4b.record.est_lin_vel        : est_lin_v);

    // Washout & Nullspace Horizontal Translation IK
    const double e_eng = computeVoluntaryEngagement(urgency_now);
    const double w_tr  = std::clamp(get_w_translation(), 0.0, 1.0);
    const double k_op  = get_k_shift_obs_pos();
    const double k_ov  = get_k_shift_obs_vel();
    const double g_obs_w = get_enable_mahony() ? (e_eng * w_tr * smoothstep01((std::abs(k_op) + std::abs(k_ov)) / 1e-3)) : 0.0;
    const double tau_wash = get_tau_obs_washout();
    const double tau_vwash = std::max(0.2, 0.50 * tau_wash);

    SimTK::Vec3 obs_p_hp(0.0), obs_v_hp(0.0);
    for (int i = 0; i < 3; ++i) {
        const double xw  = state_variable_obs_pos_wash[i]->getValue(state);
        const double xvw = state_variable_obs_vel_wash[i]->getValue(state);
        if (tau_wash > 1e-3) {
            state_variable_obs_pos_wash[i]->setDerivative(state, (g_obs_w * del_obs_p[i] - xw) / tau_wash);
            state_variable_obs_vel_wash[i]->setDerivative(state, (g_obs_w * del_obs_v[i] - xvw) / tau_vwash);
            obs_p_hp[i] = del_obs_p[i] - g_obs_w * xw;
            obs_v_hp[i] = del_obs_v[i] - g_obs_w * xvw;
        } else {
            state_variable_obs_pos_wash[i]->setDerivative(state, -xw / 0.2);
            state_variable_obs_vel_wash[i]->setDerivative(state, -xvw / 0.2);
            obs_p_hp[i] = del_obs_p[i];
            obs_v_hp[i] = del_obs_v[i];
        }
    }
    obs_p_hp[1] = 0.0; obs_v_hp[1] = 0.0; // Horizontal tangent plane

    const double shift_cmd_mag = std::max(p_des.norm(), std::max(traj_p.norm(), traj_v.norm()));
    const double shift_gate = w_tr * std::max(g_obs_w, smoothstep01(shift_cmd_mag / 1e-5));
    const double vol_shift_gate = w_tr * e_eng;
    const SimTK::Vec3 p_ref_sh = traj_p + k_op * obs_p_hp + k_ov * obs_v_hp;

    const SimTK::Mat33 R_traj_W = expSO3(traj_xi);
    const SimTK::Vec3 xi_neck_des = logSO3(R_WT * R_traj_W * baseline_R_trunk_to_world.asMat33());
    const SimTK::Vec3 om_neck_des = R_WT * (traj_om - trunk_omega_W);
    const SimTK::Vec3 al_neck_des = R_WT * traj_al;

    std::vector<double> q_null_ref, qd_null_ref, qdd_null_ref;
    double gamma_ik = 0.0;
    solveNullspaceShiftIK(w_tr, shift_gate, get_shift_station_blend(), xi_neck_des, om_neck_des, al_neck_des, p_ref_sh, traj_v, traj_a, q_null_ref, qd_null_ref, qdd_null_ref, gamma_ik);
    std::vector<double> dq_rom_s, dq_star_s;
    SimTK::Vec3 lam3_rom_s(0.0);
    if (e_eng > 1e-12 && num_neck_dofs > 0) {
        solveActiveSetAttitudeIK(xi_neck_des, dq_rom_s, dq_star_s, lam3_rom_s);
        if (static_cast<int>(dq_rom_s.size()) == num_neck_dofs) {
            if (static_cast<int>(q_null_ref.size()) != num_neck_dofs) q_null_ref.assign(static_cast<size_t>(num_neck_dofs), 0.0);
            for (int k = 0; k < num_neck_dofs; ++k) q_null_ref[k] += dq_rom_s[k];
        }
    }
    {
        const int d_bkl = std::min(num_neck_dofs, 32);
        const bool use_bkl_lp = get_enable_antibuckling() && get_use_tonic_nullspace_posture() && get_enable_decoder();
        double J_om_bkl[3 * 32] = {0.0};
        double Pi_null_bkl[32 * 32] = {0.0};
        double w0_bkl = 1.0;
        if (use_bkl_lp && d_bkl > 0) {
            evalPoseNullspaceFromGF(state, d_bkl, J_om_bkl, Pi_null_bkl, nullptr, w0_bkl);
        }
        for (int r = 0; r < 32; ++r) {
            const double xb = state_variable_bkl_null[r]->getValue(state);
            if (use_bkl_lp && r < d_bkl) {
                const bool sp_cancels_bkl = get_enable_fusimotor() && get_enable_efference_cancellation();
                double qn = (!sp_cancels_bkl && r < static_cast<int>(q_null_ref.size())) ? -q_null_ref[r] : 0.0;
                for (int c = 0; c < d_bkl; ++c) qn += Pi_null_bkl[r * d_bkl + c] * estimated_neck_q[c];
                state_variable_bkl_null[r]->setDerivative(state, (qn - xb) / 0.05);
            } else {
                state_variable_bkl_null[r]->setDerivative(state, -20.0 * xb);
            }
        }
    }

    for (int i = 0; i < 3; ++i) {
        const double xs = state_variable_cuneate_shift[i]->getValue(state);
        const double gs = get_enable_decoder() ? shift_gate : 0.0;
        const double tau_cs = 0.05 + 0.09 * vol_shift_gate;
        state_variable_cuneate_shift[i]->setDerivative(state, gs * ((cuneate_posture_shift_m[i] - xs) / tau_cs) + (1.0 - gs) * (-xs / 0.05));
    }

    // 6. Cortical SE(3) Impedance Law (Strictly 0 when urgency == 0!)
    const bool act_task = get_enable_task_controller();
    const bool act_tint = act_task && get_enable_task_integral();
    const double u_pos = std::clamp(urgency_now, 0.0, 1.0);
    const double urg_scale_p = 1.0 + 0.75 * u_pos;
    const double urg_scale_d = std::sqrt(urg_scale_p);

    // Geodesic SO(3) (or S^2 gaze ray) tracking error e_R computed in World frame, then mapped to Trunk frame T
    const SimTK::Mat33 R_est_del = expSO3(del_xi_head);
    const SimTK::Mat33 R_traj    = R_traj_W;
    SimTK::Vec3 e_R_W = R_est_del * logSO3((~R_est_del) * R_traj);
    const SimTK::Vec3 del_om_W = (R_est_del * baseline_R_trunk_to_world.asMat33()) * del_om_head;
    SimTK::Vec3 e_w_W  = traj_om - del_om_W;
    SimTK::Vec3 al_W   = traj_al;
    const bool use_gaze_s2 = get_enable_gaze_ray_priority();
    SimTK::Vec3 s_est_A(1.0, 0.0, 0.0);
    if (use_gaze_s2) {
        SimTK::Vec3 s0_g = get_gaze_ray_local_dir();
        if (s0_g.normSqr() > 1e-12) s0_g = s0_g.normalize();
        const SimTK::Vec3 s_est_W = (R_est_del * s0_g).normalize();
        const SimTK::Vec3 s_trj_W = (R_traj * s0_g).normalize();
        const SimTK::Vec3 cr_e = s_est_W % s_trj_W;
        const double cn_e = cr_e.norm();
        const double th_e = std::atan2(cn_e, std::clamp(~s_est_W * s_trj_W, -1.0, 1.0));
        e_R_W = (cn_e > 1e-10) ? ((th_e / cn_e) * cr_e) : SimTK::Vec3(0.0);
        e_w_W -= (~s_est_W * e_w_W) * s_est_W;
        al_W  -= (~s_est_W * al_W) * s_est_W;
        s_est_A = (R_WT * s_est_W).normalize();
    }
    const SimTK::Vec3 e_R    = R_WT * e_R_W;
    const SimTK::Vec3 e_w    = R_WT * e_w_W;
    const SimTK::Vec3 al_eff = R_WT * al_W;

    const double w_tk  = std::max(0.0, get_omega_task());
    const double z_tk  = std::max(0.0, get_zeta_task());
    const SimTK::Mat33 K_task_base = std::max(0.0, get_k_iso_task()) * SimTK::Mat33(1.0)
                                   + (w_tk * w_tk) * tensor_I3
                                   + std::max(0.0, get_c_grav_task()) * tensor_Kg3
                                   + std::max(0.0, get_c_musc_task()) * tensor_Gmu3
                                   + std::max(0.0, get_c_disc_task()) * tensor_Kdisc3;
    const SimTK::Mat33 K_task_eff = urg_scale_p * K_task_base;
    // Exact coordinate-free Riemannian critical damping tensor: D_eff = 2 * zeta * I_3 * (I_3^-1 * K_eff)^(1/2)
    // computed via quadratically convergent Denman-Beavers iteration on gl(3, R) when task is engaged.
    SimTK::Mat33 D_task_eff = (2.0 * z_tk * w_tk * urg_scale_d) * tensor_I3;
    if (act_task && e_eng > 1e-12) {
        try {
            SimTK::Mat33 Y_db = tensor_I3.invert() * (K_task_eff + SimTK::Mat33(1e-6));
            SimTK::Mat33 Z_db(1.0);
            for (int db_it = 0; db_it < 6; ++db_it) {
                const SimTK::Mat33 Y_inv = Y_db.invert();
                const SimTK::Mat33 Z_inv = Z_db.invert();
                Y_db = 0.5 * (Y_db + Z_inv);
                Z_db = 0.5 * (Z_db + Y_inv);
            }
            const SimTK::Mat33 D_raw = (2.0 * z_tk) * (tensor_I3 * Y_db);
            D_task_eff = 0.5 * (D_raw + ~D_raw);
        } catch (...) {}
    }
    const double ki_rate = act_tint ? std::max(0.0, get_ki_task()) : 0.0;

    const bool is_v2_vol_mode = isV2PlantMode();
    // Compensate only the gravity-free vertical (yaw) axis where tensor_Kg3 has zero eigenvalue
    // (keeps Roll & Pitch integral dynamics untouched while eliminating Yaw's 8x integral deficit).
    SimTK::Mat33 K_task_int = K_task_base;
    if (is_v2_vol_mode && g_world.norm() > 1e-6) {
        const SimTK::Vec3 u_g_int = R_WT * (-g_world / g_world.norm());
        const double k_vert_add = 1.25 * ((tensor_Kdisc3(0, 0) + tensor_Kdisc3(1, 1) + tensor_Kdisc3(2, 2)) / 3.0);
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c)
                K_task_int(r, c) += k_vert_add * u_g_int[r] * u_g_int[c];
    }
    const double int_slew_gate = is_v2_vol_mode ? (1.0 - 0.92 * smoothstep01((traj_om.norm() - 0.10) / 0.30)) : 1.0;
    SimTK::Vec3 e_int_vec(0.0);
    for (int i = 0; i < 3; ++i) {
        const double ei = state_variable_rot_err_int[i]->getValue(state);
        e_int_vec[i] = ei;
        const double k_diag = std::max(is_v2_vol_mode ? 0.25 : 0.5, K_task_int(i, i) * std::max(0.1, ki_rate));
        const double lim = is_v2_vol_mode ? (4.20 / (k_diag * std::max(0.35, e_eng))) : std::max(0.6, 45.0 / k_diag);
        const double same_dir = smoothstep01((ei * e_R[i]) / 1e-4);
        const double lim_gate = int_slew_gate * (1.0 - smoothstep01((std::abs(ei) - 0.90 * lim) / std::max(1e-4, 0.10 * lim)) * same_dir);
        const double bleed = -10.0 * computeSmoothIntegratorExcess(ei, lim)
                           + (is_v2_vol_mode ? (-14.0 * (1.0 - same_dir) * ei) : 0.0);
        const double def = last_qp_torque_deficit[i];
        const double def_thr = (num_neck_dofs > 6) ? 16.0 : 4.0;
        const double u_sat_gate = (num_neck_dofs > 6) ? smoothstep01((last_qp_max_u - 0.95) / 0.04) : 1.0;
        const double s_def = u_sat_gate * smoothstep01((std::abs(def) - def_thr) / 2.0) * smoothstep01((def * e_R[i]) / 1e-3);
        const double a_sat = e_eng * s_def;
        const double idot = e_eng * ((1.0 - a_sat) * (lim_gate * e_R[i]) - a_sat * (0.10 * ei) + bleed) + (1.0 - e_eng) * (-20.0 * ei);
        state_variable_rot_err_int[i]->setDerivative(state, act_tint ? idot : 0.0);
    }

    const SimTK::Vec3 u_up_A(0.0, 1.0, 0.0);
    const SimTK::Vec3 trans_coup = R_WT * (get_k_trans_obs_pos() * (u_up_A % del_obs_p) + get_k_trans_obs_vel() * (u_up_A % del_obs_v));
    const SimTK::Mat33 K_pend_ff = projectSymmetric3x3PSD(tensor_Kg3 - tensor_Kdisc3);
    SimTK::Vec3 tau_grav_ff = -SimTK::Vec3(applyRadialTanhSat(K_pend_ff * (R_WT * traj_xi), (num_neck_dofs > 6) ? 1.00 : 0.85));
    if (is_v2_vol_mode) {
        SimTK::Vec3 tau_eq3_ff(0.0);
        evalEquilibriumFeedforwardFromGF(xi_neck_des, std::min(num_neck_dofs, 32), tau_eq3_ff, nullptr);
        tau_grav_ff = applyRadialTanhSat(tau_eq3_ff, 6.00);
    }
    const double g_eq_ff = is_v2_vol_mode ? smoothstep01(e_eng / 0.15) : e_eng;
    SimTK::Vec3 tau_vol_unfilt = (act_task && e_eng > 1e-12)
        ? (e_eng * (K_task_eff  * e_R
                  + D_task_eff  * e_w
                  + ki_rate     * (K_task_int * e_int_vec)
                  + tensor_I3   * al_eff
                  + K_task_base * trans_coup)
           + g_eq_ff * tau_grav_ff)
        : SimTK::Vec3(0.0);
    if (!is_v2_vol_mode && act_task && e_eng > 1e-12 && num_neck_dofs > 6 && !dq_star_s.empty()) {
        tau_vol_unfilt += applyRadialTanhSat((e_eng * 3.0) * (lam3_rom_s - tensor_Kdisc3 * xi_neck_des), 3.0);
    }
    if (use_gaze_s2) {
        tau_vol_unfilt -= (~s_est_A * tau_vol_unfilt) * s_est_A;
    }

    // Horizontal shift PID in R^3 (filtered by 2nd-order cortical LPF)
    const SimTK::Vec3 del_cun_sh = (!get_enable_decoder()) ? SimTK::Vec3(0.0)
        : ((!history.empty() && del_4b.record.valid) ? del_4b.record.cuneate_shift_3b
            : SimTK::Vec3(state_variable_cuneate_shift[0]->getValue(state), state_variable_cuneate_shift[1]->getValue(state), state_variable_cuneate_shift[2]->getValue(state)));
    const SimTK::Vec3 del_cun_sh_v = (!get_enable_decoder()) ? SimTK::Vec3(0.0)
        : ((!history.empty() && del_4b.record.valid) ? del_4b.record.cuneate_shift_vel_3b : SimTK::Vec3(0.0));

    SimTK::Vec3 p_ref_clamped(0.0);
    if (gamma_ik > 1e-12 && num_neck_dofs > 0) {
        const double b_sh = std::clamp(get_shift_station_blend(), 0.0, 1.0);
        double q_tot[32] = {0.0};
        const int d_cap = std::min(num_neck_dofs, 32);
        for (int k = 0; k < d_cap; ++k) {
            q_tot[k] = P_comp_d(k, 0) * xi_neck_des[0] + P_comp_d(k, 1) * xi_neck_des[1] + P_comp_d(k, 2) * xi_neck_des[2]
                     + (k < static_cast<int>(q_null_ref.size()) ? q_null_ref[k] : 0.0);
        }
        p_ref_clamped = mulBlendedJsta(b_sh, J_c1_d, J_com_d, q_tot, d_cap);
        p_ref_clamped[1] = 0.0;
    }
    const SimTK::Vec3 e_sh_p = gamma_ik * (p_ref_clamped - SimTK::Vec3(del_cun_sh[0], 0.0, del_cun_sh[2]));
    const SimTK::Vec3 e_sh_v = gamma_ik * (SimTK::Vec3(traj_v[0], 0.0, traj_v[2]) - SimTK::Vec3(del_cun_sh_v[0], 0.0, del_cun_sh_v[2]));
    SimTK::Vec3 sh_int_vec(0.0);
    for (int i = 0; i < 3; ++i) {
        const double si = state_variable_shift_err_int[i]->getValue(state);
        sh_int_vec[i] = si;
        const double g_si = (act_tint && i != 1) ? shift_gate : 0.0;
        const double lim = 0.06;
        const double bleed = -10.0 * computeSmoothIntegratorExcess(si, lim);
        const double sdot = g_si * (e_sh_p[i] + bleed) + (1.0 - g_si) * (-2.0 * si);
        state_variable_shift_err_int[i]->setDerivative(state, sdot);
    }
    // Convert station position error [m] into characteristic force-like command filtered at fc_voluntary
    const SimTK::Vec3 sh_cmd_unfilt = act_task
        ? (shift_gate * (urg_scale_p * std::max(0.0, get_omega_shift()) * 120.0 * e_sh_p
                       + urg_scale_d * std::max(0.0, get_zeta_shift())  * 120.0 * e_sh_v
                       + (act_tint ? std::max(0.0, get_ki_shift()) * 120.0 : 0.0) * sh_int_vec))
        : SimTK::Vec3(0.0);

    const double fc_vol = std::max(0.1, get_fc_voluntary() * (1.0 + 1.5 * u_pos));
    const double wc = 2.0 * SimTK::Pi * fc_vol;
    const double wc2 = wc * wc;
    for (int i = 0; i < 3; ++i) {
        const double vp = state_variable_vol_filt_pos[i]->getValue(state);
        const double vv = state_variable_vol_filt_vel[i]->getValue(state);
        state_variable_vol_filt_pos[i]->setDerivative(state, vv);
        state_variable_vol_filt_vel[i]->setDerivative(state, wc2 * (tau_vol_unfilt[i] - vp) - 2.0 * wc * vv);

        const double sp = state_variable_vol_shift_filt_pos[i]->getValue(state);
        const double sv = state_variable_vol_shift_filt_vel[i]->getValue(state);
        state_variable_vol_shift_filt_pos[i]->setDerivative(state, sv);
        state_variable_vol_shift_filt_vel[i]->setDerivative(state, wc2 * (sh_cmd_unfilt[i] - sp) - 2.0 * wc * sv);
    }

    // 7. Mahony Attitude & Translation Observer Derivatives (Pure Lie Group FK: R_T^W * exp([xi_neck x]) * R_H0^T)
    const SimTK::Vec3 pred_up_H = (f_oto_H_cb.norm() > 1e-4) ? SimTK::Vec3(f_oto_H_cb.normalize()) : ((~R_est_HW) * SimTK::Vec3(0.0, 1.0, 0.0));
    const SimTK::Vec3 exp_up_H  = (~R_est_HW) * SimTK::Vec3(0.0, 1.0, 0.0);
    const SimTK::Vec3 oto_att_err_H = pred_up_H % exp_up_H;

    const double trans_acc_sq = (f_oto_H_cb - 9.81 * exp_up_H).normSqr();
    const double sig_a = use_snoise ? (0.030 * 0.70710678 * s_scale) : 0.0;
    const double trans_sq_eff = std::max(0.0, trans_acc_sq - 3.0 * sig_a * sig_a);
    const double oto_acc_gate = 1.0 / (1.0 + 16.0 * trans_sq_eff);

    const SimTK::Vec3 arr_xi_neck = (!history.empty() && del_3b.record.valid)
        ? del_3b.record.est_neck_rotvec_1a3
        : SimTK::Vec3(state_variable_cuneate_rot[0]->getValue(state), state_variable_cuneate_rot[1]->getValue(state), state_variable_cuneate_rot[2]->getValue(state));
    const SimTK::Vec3 arr_om_neck = (!history.empty() && del_3b.record.valid)
        ? del_3b.record.est_neck_omega_1a3
        : om_neck_sens;
    const SimTK::Mat33 R_prop_HW = R_TW_now * expSO3(arr_xi_neck) * baseline_R_head_to_trunk.asMat33();
    const SimTK::Mat33 E_prop = (~R_est_HW.asMat33()) * R_prop_HW;
    const SimTK::Vec3 prop_att_err_H(
        0.5 * (E_prop(2, 1) - E_prop(1, 2)),
        0.5 * (E_prop(0, 2) - E_prop(2, 0)),
        0.5 * (E_prop(1, 0) - E_prop(0, 1)));

    // Sensor-only bimodal rotational conflict gate (Brooks & Cullen 2009; Angelaki et al. 2004):
    // R_prop_HW already incorporates canal-integrated R_TW_now; mildly soften proprioceptive
    // weight only during rapid trunk rotation so spindle residuals never pull canals, with zero
    // s_rw feedback into Mahony (preventing eyes-closed somatogravic runaway in LatEC).
    const SimTK::Vec3 om_neck_act_cb = arr_om_neck + plan_om_der;
    const SimTK::Vec3 om_tr_cb = (1.0 - 0.95 * e_eng) * (R_est_HW.asMat33() * omega_H_cb - R_TW_now * om_neck_act_cb);
    const double tr_motion_gate = 1.0 / (1.0 + om_tr_cb.normSqr() / (0.45 * 0.45));

    const double vol_att_mag = (traj_xi.norm() + 0.25 * traj_om.norm()) / 0.08;
    const double vol_posture_gate = e_eng * smoothstep01(vol_att_mag);
    const double vol_prop_sup = is_v2_vol_mode ? smoothstep01(e_eng / 0.15) : e_eng;
    const double prop_sup_gain = is_v2_vol_mode ? 0.96 : 0.92;
    const double prop_gate = tr_motion_gate * (1.0 - prop_sup_gain * std::max(vol_prop_sup, vol_shift_gate) * oto_acc_gate);
    const double oto_vest_scale_m = 0.5 * ((get_enable_right_vestibular() ? 1.0 : 0.0) + (get_enable_left_vestibular() ? 1.0 : 0.0));
    const double w_oto_m = oto_vest_scale_m * std::max(0.0, get_w_oto_mahony()) * (1.0 + 3.0 * vol_posture_gate * oto_acc_gate);

    // Closed-Loop Visual-Vestibular Fusion (EO vs. EC — Analysis 4: Retinal Slip, Horizon & Motion Parallax)
    SimTK::Vec3 vis_att_err_H(0.0);
    SimTK::Vec3 vis_omega_innov_H(0.0);
    SimTK::Vec3 vis_parallax_vdot_W(0.0);
    double w_vis_conflict = 0.0;
    if (get_enable_visual_fusion() && fix_eyes_gate_out && fix_ret_slip_out) {
        const double eyes_g = fix_eyes_gate_out->getValue(state);
        if (eyes_g > 1e-4) {
            const double sacc_g = fix_sacc_gate_out ? fix_sacc_gate_out->getValue(state) : 0.0;
            const double mu_d   = fix_inv_depth_out ? std::clamp(fix_inv_depth_out->getValue(state), 0.0, 6.5) : 0.0;
            const SimTK::Vec3 slip_H   = fix_ret_slip_out->getValue(state);
            const SimTK::Vec3 eye_xi_H = fix_conj_rot_out ? fix_conj_rot_out->getValue(state) : SimTK::Vec3(0.0);
            const SimTK::Vec3 eye_om_H = fix_conj_omega_out ? fix_conj_omega_out->getValue(state) : SimTK::Vec3(0.0);

            // Cyclopean sightline unit vector in skull frame H (zero ground truth: from corollary-discharge eye_xi_H)
            const SimTK::Vec3 p0_H = (~baseline_R_head_to_world.asMat33()) * SimTK::Vec3(1.0, 0.0, 0.0);
            SimTK::Vec3 g_H = expSO3(eye_xi_H) * p0_H;
            if (g_H.normSqr() > 1e-12) g_H = g_H.normalize();

            // Sample delayed internal head angular & linear velocity matching FixationController's ~38 ms visual latency
            const DelayedData del_vis_cb = getDelayedData(state.getTime(), 0.038);
            const SimTK::Vec3 om_H_del = (!history.empty() && del_vis_cb.record.valid) ? del_vis_cb.record.canal_luen_omega_2b : omega_H_cb;
            const SimTK::Mat33 R_HW_del = (!history.empty() && del_vis_cb.record.valid) ? del_vis_cb.record.estimated_rotation_head_to_world : R_est_HW.asMat33();
            const SimTK::Vec3 v_W_del  = (!history.empty() && del_vis_cb.record.valid) ? del_vis_cb.record.est_lin_vel : est_lin_v;
            const SimTK::Vec3 v_eye_H  = ((~R_HW_del) * v_W_del) + (om_H_del % cached_cyclopean_orbit_H);

            // Visually implied head angular velocity orthogonal to g_H:
            // slip_H = -(om_H_true + eye_om_H)_perp + mu_d * (v_eye_H x g_H)
            const SimTK::Vec3 eye_om_perp = eye_om_H - (~g_H * eye_om_H) * g_H;
            const SimTK::Vec3 om_H_perp   = om_H_del - (~g_H * om_H_del) * g_H;
            const SimTK::Vec3 om_vis_impl_H = -slip_H - eye_om_perp + mu_d * (v_eye_H % g_H);
            vis_omega_innov_H = om_vis_impl_H - om_H_perp;

            // Peripheral visual horizon attitude innovation
            if (fix_vis_up_out) {
                const SimTK::Vec3 v_up_H = fix_vis_up_out->getValue(state);
                if (v_up_H.normSqr() > 1e-4) {
                    vis_att_err_H = SimTK::Vec3(v_up_H.normalize()) % exp_up_H;
                }
            }

            // Peterka (2002) Bayesian visual-vestibular conflict down-weighting (rejects runaway moving-room slip)
            const double sig_conf = std::max(0.02, get_visual_conflict_sigma());
            const double conf_sq = (vis_omega_innov_H.normSqr() + 0.5 * vis_att_err_H.normSqr()) / (sig_conf * sig_conf);
            w_vis_conflict = eyes_g * std::max(0.0, 1.0 - 0.90 * sacc_g) / (1.0 + conf_sq);

            // Translational motion-parallax innovation into SE2(3) linear velocity est_lin_v:
            // Residual slip r_slip = slip_H + (om_H_del + eye_om_H)_perp - mu_d * (v_eye_H x g_H) = mu_d * (v_err x g_H)
            // => g_H x r_slip = +mu_d * v_err_perp_H
            if (mu_d > 0.02) {
                const SimTK::Vec3 r_slip_H = -vis_omega_innov_H;
                const SimTK::Vec3 v_innov_H = g_H % r_slip_H;
                const double depth_gain = mu_d / (mu_d * mu_d + 0.25);
                vis_parallax_vdot_W = std::max(0.0, get_Kv_visual_parallax()) * w_vis_conflict * depth_gain * (R_est_HW.asMat33() * v_innov_H);
            }
        }
    }
    dbg_last_visual_conflict_weight = w_vis_conflict;
    dbg_last_visual_omega_innov_H   = w_vis_conflict * vis_omega_innov_H;

    const double prop_eff_gate = (get_w_prop_mahony() == 1.0)
        ? prop_gate
        : (std::max(0.0, get_w_prop_mahony()) * prop_gate);

    const double w_vis_m = std::max(0.0, get_w_visual_mahony()) * w_vis_conflict;
    const double kp_vis_s = std::max(0.0, get_Kp_visual_slip()) * w_vis_conflict;
    SimTK::Vec3 tot_att_err_H = (w_oto_m * oto_acc_gate) * oto_att_err_H + prop_eff_gate * prop_att_err_H + w_vis_m * vis_att_err_H;

    if (get_enable_auditory_fusion() && aud_dir_head_out && aud_certainty_out) {
        const SimTK::Vec3 m_aud_H = aud_dir_head_out->getValue(state);
        const double aud_cert = std::clamp(aud_certainty_out->getValue(state), 0.0, 1.0);
        SimTK::Vec3 aud_att_err_H(0.0);
        double w_aud_conflict = 0.0;
        if (m_aud_H.normSqr() > 0.25) {
            const SimTK::Vec3 m_unit_H(m_aud_H.normalize());
            if (state.getTime() < 0.095) {
                aud_anchor_locked = false;
            } else if (!aud_anchor_locked && aud_cert >= 0.55) {
                aud_anchor_W_locked = SimTK::Vec3((R_est_HW * m_unit_H).normalize());
                aud_anchor_locked = true;
            }
            if (aud_anchor_locked && aud_cert > 1e-4) {
                const SimTK::Vec3 exp_aud_H = (~R_est_HW) * aud_anchor_W_locked;
                aud_att_err_H = m_unit_H % exp_aud_H;
                const double sig_aud = std::max(0.02, get_auditory_conflict_sigma());
                w_aud_conflict = aud_cert / (1.0 + aud_att_err_H.normSqr() / (sig_aud * sig_aud));
            }
        }
        dbg_last_auditory_conflict_weight = w_aud_conflict;
        dbg_last_auditory_att_err_H = aud_att_err_H;
        port_ic_auditory_state.dir_head = m_aud_H;
        port_ic_auditory_state.anchor_world = aud_anchor_W_locked;
        port_ic_auditory_state.certainty = aud_cert;
        port_ic_auditory_state.conflict_weight = w_aud_conflict;
        port_ic_auditory_state.mahony_att_err_H = aud_att_err_H;
        tot_att_err_H += (std::max(0.0, get_w_auditory_mahony()) * w_aud_conflict) * aud_att_err_H;
    }

    const double Kp_mah = std::max(0.0, get_Kp_mahony());
    const double Ki_mah = std::max(0.0, get_Ki_mahony());
    const double vs_lk  = std::max(0.0, get_vs_leak_rate()) * (1.0 - 0.85 * vol_posture_gate);
    const SimTK::Vec3 w_fused_H = omega_H_cb + Kp_mah * tot_att_err_H + kp_vis_s * vis_omega_innov_H;
    mahony_omega_cached = baseline_R_head_to_trunk.asMat33() * (omega_H_cb + kp_vis_s * vis_omega_innov_H);

    const double q0_dot = 0.5 * (-q_obx * w_fused_H[0] - q_oby * w_fused_H[1] - q_obz * w_fused_H[2]);
    const double q1_dot = 0.5 * ( q_obs * w_fused_H[0] + q_oby * w_fused_H[2] - q_obz * w_fused_H[1]);
    const double q2_dot = 0.5 * ( q_obs * w_fused_H[1] - q_obx * w_fused_H[2] + q_obz * w_fused_H[0]);
    const double q3_dot = 0.5 * ( q_obs * w_fused_H[2] + q_obx * w_fused_H[1] - q_oby * w_fused_H[0]);

    const SimTK::Mat33 arr_R_est_HW = (!history.empty() && del_2b.record.valid) ? del_2b.record.estimated_rotation_head_to_world : R_est_HW.asMat33();
    const SimTK::Vec3 a_lin_W = (arr_R_est_HW * f_oto_H_cb) + g_world;
    const SimTK::Vec3 v_lin_dot = a_lin_W + vis_parallax_vdot_W - (1.0 / std::max(0.2, get_tau_vel_leak())) * est_lin_v;
    const SimTK::Vec3 p_lin_dot = est_lin_v - (1.0 / std::max(0.2, get_tau_pos_leak())) * est_lin_p;

    const bool mah_on = get_enable_mahony();
    const double w_cup_reg = 1.0 / 5.7;
    const double gvs_dump = get_enable_gvs() ? std::max(0.0, get_gvs_vs_dump_rate()) : 0.0;
    for (int i = 0; i < 3; ++i) {
        state_variable_vs_omega[i]->setDerivative(
            state, w_cup_reg * luen_omega_H[i] + (mah_on ? (Ki_mah * tot_att_err_H[i] + 0.25 * kp_vis_s * vis_omega_innov_H[i] - (vs_lk + gvs_dump) * vs_omega_H[i]) : (-(0.05 + gvs_dump) * vs_omega_H[i])));
        state_variable_observer_velocity[i]->setDerivative(state, mah_on ? v_lin_dot[i] : 0.0);
        state_variable_observer_position[i]->setDerivative(state, mah_on ? p_lin_dot[i] : 0.0);
    }
    state_variable_observer_quaternion[0]->setDerivative(state, mah_on ? q0_dot : 0.0);
    state_variable_observer_quaternion[1]->setDerivative(state, mah_on ? q1_dot : 0.0);
    state_variable_observer_quaternion[2]->setDerivative(state, mah_on ? q2_dot : 0.0);
    state_variable_observer_quaternion[3]->setDerivative(state, mah_on ? q3_dot : 0.0);

    // 8. Cerebellar Gravity Adaptation & Brainstem VCR 2nd-Order Filter ODEs on so(3)
    const SimTK::Vec3 cb_grav_H = (~R_est_HW.asMat33()) * g_world;
    SimTK::Vec3 cb_g_adp(0.0);
    for (int i = 0; i < 3; ++i) {
        cb_g_adp[i] = state_variable_cb_grav_adapt[i]->getValue(state);
        state_variable_cb_grav_adapt[i]->setDerivative(state, (cb_grav_H[i] - cb_g_adp[i]) / irr_adp_tau);
    }
    const SimTK::Vec3 cb_adapted_grav_H = (irr_adp_r - 1.0) * cb_g_adp + cb_grav_H;

    DelayedData del_1a = getDelayedData(state.getTime(), tau_1a_tilt);
    DelayedData del_1b = getDelayedData(state.getTime(), tau_1b_can);
    DelayedData del_2a = getDelayedData(state.getTime(), tau_2a_vn);
    DelayedData del_4a = getDelayedData(state.getTime(), tau_4a_unc);

    SimTK::Vec3 fb_rot = (!history.empty() && del_1a.record.valid) ? del_1a.record.traj_rot_1a : traj_xi;
    SimTK::Vec3 fb_vel = (!history.empty() && del_1b.record.valid) ? del_1b.record.traj_vel_1b : traj_om;
    SimTK::Vec3 fb_acc = (!history.empty() && del_1b.record.valid) ? del_1b.record.traj_acc_1b : traj_al;
    SimTK::Vec3 fb_tac = (!history.empty() && del_1b.record.valid) ? del_1b.record.traj_trans_acc_1b : SimTK::Vec3(0.0);
    if (!get_enable_efference_cancellation()) {
        fb_rot = SimTK::Vec3(0.0); fb_vel = SimTK::Vec3(0.0); fb_acc = SimTK::Vec3(0.0); fb_tac = SimTK::Vec3(0.0);
    }
    const SimTK::Vec3 fb_acc_H = (~R_est_HW.asMat33()) * fb_tac;
    const SimTK::Vec3 arr_eff_ton = (!history.empty() && del_4a.record.valid) ? del_4a.record.eff_tonic_tilt_3a : (xi_head_now - fb_rot);
    const SimTK::Vec3 arr_eff_sc  = (!history.empty() && del_4a.record.valid) ? del_4a.record.eff_canal_vel_3a  : fb_vel;
    const SimTK::Vec3 arr_eff_ph  = (!history.empty() && del_4a.record.valid) ? del_4a.record.eff_phasic_eta_3a : (-cb_adapted_grav_H + fb_acc_H);

    const SimTK::Vec3 irr_omega_A_now = baseline_R_head_to_trunk.asMat33() * irr_omega_raw;
    const SimTK::Vec3 arr_irr_om_A  = (!history.empty() && del_2a.record.valid) ? del_2a.record.canal_irr_omega_2a : irr_omega_A_now;
    const SimTK::Vec3 arr_irr_oto_H = (!history.empty() && del_2a.record.valid) ? del_2a.record.oto_irr_force_2a   : curr_irr_oto_H;

    // Coordinate-free apparent inertial whiplash vector in frame A: eta_whip = df_A x u_up_A
    // (+X accel -> +5*e_z extension whiplash; +Z accel -> -5*e_x leftward whiplash; +Y accel -> 0!)
    const SimTK::Vec3 df_phas_H = arr_irr_oto_H - arr_eff_ph;
    const SimTK::Vec3 df_phas_A = baseline_R_head_to_trunk.asMat33() * df_phas_H;
    const SimTK::Vec3 u_up_est_A = (~R_est_AW) * SimTK::Vec3(0.0, 1.0, 0.0);
    SimTK::Vec3 u_ton_in  = applyDeadbandVec3(R_WT * arr_eff_ton, std::max(0.0, get_thresh_vest_tilt()));
    SimTK::Vec3 u_sc_in   = applyDeadbandVec3(R_AT * arr_irr_om_A - R_WT * arr_eff_sc, std::max(0.0, get_thresh_vest_scc()));
    SimTK::Vec3 u_phas_in = applyDeadbandVec3(R_AT * (df_phas_A % u_up_est_A), std::max(0.0, get_thresh_vest_oto()));
    const double ph_in_sat = std::max(0.0, get_phasic_oto_sat_mps2());
    u_phas_in = applyRadialLinearKneeSat(u_phas_in, 0.85 * ph_in_sat, ph_in_sat);

    // Coordinate-free somatogravic Hill-4 horizontal acceleration reweighting & high-G envelope
    const SimTK::Vec3 a_tr_H = f_oto_H_cb - 9.81 * exp_up_H;
    const SimTK::Vec3 a_tr_horiz = a_tr_H - (~exp_up_H * a_tr_H) * exp_up_H;
    const double a_horiz_mag = a_tr_horiz.norm();
    const double rw_env = state_variable_oto_reweight_env->getValue(state);
    const double rw_rec = std::max(0.020, get_oto_reweight_tau_s());
    const double w_att  = 0.5 * (1.0 + std::tanh((a_horiz_mag - rw_env) / 0.15));
    const double tau_rw = rw_rec + (0.005 - rw_rec) * w_att;
    state_variable_oto_reweight_env->setDerivative(state, (a_horiz_mag - rw_env) / tau_rw);
    const double rw_a0 = std::max(0.0, get_oto_reweight_a0_mps2());
    const double rw_eff = std::max(rw_env, a_horiz_mag);
    const double rw_r2  = (rw_a0 > 1e-6) ? ((rw_eff * rw_eff) / (rw_a0 * rw_a0)) : 0.0;
    const double w_oto_rw = (rw_a0 > 1e-6) ? (1.0 / (1.0 + rw_r2 * rw_r2)) : 1.0;
    const double sqrt_w_oto = std::sqrt(w_oto_rw);

    // Ascending Spinovestibular (C5-T1 lower-cervical shear velocity filter)
    SimTK::Vec3 sv_vel_der(0.0);
    {
        const double tau_sv_f = std::clamp(get_tau_spinovest_filt(), 0.004, 0.100);
        const SimTK::Vec3 om_low_now = (get_enable_decoder() && num_neck_dofs > 0 && J_omega_low_d.ncol() == num_neck_dofs)
            ? mulMatVec3(J_omega_low_d, estimated_neck_qd)
            : SimTK::Vec3(0.0);
        SimTK::Vec3 arr_om_low_sv = om_low_now;
        if (std::abs(get_k_spinovest_pos()) > 1e-9 || std::abs(get_d_spinovest_vel()) > 1e-9 || std::abs(get_c_spinovest_rfn()) > 1e-9) {
            const DelayedData del_sv_d = getDelayedData(state.getTime(), 0.0040);
            if (!history.empty() && del_sv_d.record.valid) arr_om_low_sv = del_sv_d.record.spinovest_om_low;
        }
        for (int i = 0; i < 3; ++i) {
            const double sv_i = state_variable_spinovest_vel[i] ? state_variable_spinovest_vel[i]->getValue(state) : 0.0;
            sv_vel_der[i] = sv_i;
            if (state_variable_spinovest_vel[i]) {
                state_variable_spinovest_vel[i]->setDerivative(state, (arr_om_low_sv[i] - sv_i) / tau_sv_f);
            }
        }
    }

    // Sensor-only rFN bimodal trunk-in-space tilt signed vector LPF + envelope
    const SimTK::Vec3 rfn_tilt_raw = computeRfnTrunkTiltVec(state, R_est_HW);
    SimTK::Vec3 rfn_tilt_filt(0.0);
    for (int i = 0; i < 3; ++i) {
        const double v = state_variable_rfn_tilt_vec[i] ? state_variable_rfn_tilt_vec[i]->getValue(state) : 0.0;
        rfn_tilt_filt[i] = v;
        if (state_variable_rfn_tilt_vec[i]) {
            state_variable_rfn_tilt_vec[i]->setDerivative(state, (rfn_tilt_raw[i] - v) / 0.25);
        }
    }
    const double theta_trunk_tilt = rfn_tilt_filt.norm() + std::max(0.0, get_c_spinovest_rfn()) * sv_vel_der.norm();
    const double rfn_env = state_variable_rfn_tilt_env ? state_variable_rfn_tilt_env->getValue(state) : 0.0;
    const double tau_rfn_rel = std::clamp(get_rfn_reweight_tau_s(), 0.05, 5.00);
    const double w_att_rfn = 0.5 * (1.0 + std::tanh((theta_trunk_tilt - rfn_env) / 0.005));
    const double tau_rfn_eff = tau_rfn_rel + (0.080 - tau_rfn_rel) * w_att_rfn;
    if (state_variable_rfn_tilt_env) {
        state_variable_rfn_tilt_env->setDerivative(state, (theta_trunk_tilt - rfn_env) / tau_rfn_eff);
    }
    const double rfn_lin = state_variable_rfn_lin_env ? state_variable_rfn_lin_env->getValue(state) : 0.0;
    const double w_att_lin = 0.5 * (1.0 + std::tanh((a_horiz_mag - rfn_lin) / 0.15));
    const double tau_lin_eff = tau_rfn_rel + (0.120 - tau_rfn_rel) * w_att_lin;
    if (state_variable_rfn_lin_env) {
        state_variable_rfn_lin_env->setDerivative(state, (a_horiz_mag - rfn_lin) / tau_lin_eff);
    }
    const double sig_tilt_d = std::clamp(get_rfn_tilt_sigma_rad(), 0.002, 0.250);
    const double lam_lin_d  = std::clamp(get_rfn_lin_acc_weight(), 1e-5, 1.0000);
    const double et2_d      = std::max(0.0, rfn_env) * std::max(0.0, rfn_env);
    const double el_d       = std::max(0.0, rfn_lin);
    const double den_rw_d   = sig_tilt_d * sig_tilt_d + lam_lin_d * el_d * el_d;
    const double u_rw_d     = (den_rw_d > 1e-12) ? (et2_d / den_rw_d) : 0.0;
    const double s_rw_d     = (u_rw_d * u_rw_d) / (1.0 + u_rw_d * u_rw_d);

    const double hg_knee = std::max(0.0, get_highg_oto_knee_mps2());
    const double hg_env  = std::max(0.0, state_variable_highg_acc_env->getValue(state));
    const double ex_reg  = (hg_knee > 1e-6) ? std::max(0.0, std::sqrt(trans_sq_eff) - hg_knee) : 0.0;
    const double ex_irr  = (hg_knee > 1e-6) ? std::max(0.0, 0.5 * (u_phas_in.norm() - std::max(0.1, get_highg_irr_knee_ratio()) * hg_knee)) : 0.0;
    const double hg_ex   = std::max(ex_reg, ex_irr);
    state_variable_highg_acc_env->setDerivative(state, (hg_ex - hg_env) / ((hg_ex > hg_env) ? 0.002 : 0.250));
    const double g_highg = computeHighGAttenuation(hg_knee, std::max(hg_env, hg_ex), get_highg_transition_mps2());

    for (int k = 0; k < 7; ++k) {
        if (state_variable_drive_cov[k]) {
            state_variable_drive_cov[k]->setDerivative(state, -10.0 * state_variable_drive_cov[k]->getValue(state));
        }
    }
    if (state_variable_retic_tone) {
        const double r_tone = state_variable_retic_tone->getValue(state);
        const DelayedData del_1c_der = getDelayedData(state.getTime(), 0.0145);
        const SimTK::Vec3 p_xi_d = (!history.empty() && del_1c_der.record.valid) ? del_1c_der.record.traj_rot_1c : traj_xi;
        const SimTK::Vec3 p_om_d = (!history.empty() && del_1c_der.record.valid) ? del_1c_der.record.traj_vel_1c : traj_om;
        const std::vector<double>& p_qn_d = (!history.empty() && del_1c_der.record.valid && static_cast<int>(del_1c_der.record.traj_q_null_1c.size()) == num_neck_dofs)
            ? del_1c_der.record.traj_q_null_1c : q_null_ref;
        const std::vector<double>& p_qdn_d = (!history.empty() && del_1c_der.record.valid && static_cast<int>(del_1c_der.record.traj_qd_null_1c.size()) == num_neck_dofs)
            ? del_1c_der.record.traj_qd_null_1c : qd_null_ref;
        const double vg_der = e_eng * smoothstep01(std::max((p_xi_d.norm() + 0.5 * stdVecNorm(p_qn_d)) / 0.08, (p_om_d.norm() + 0.5 * stdVecNorm(p_qdn_d)) / 0.10));
        const double bkl_att_der = (num_neck_dofs > 6) ? (is_v2_vol_mode ? 0.94 : 0.96) : 0.82;
        const double tgt_retic = 1.0 - bkl_att_der * std::max(vg_der, (shift_gate > 0.5) ? 1.0 : 0.0);
        const double tau_rt = std::clamp(get_tau_retic_ode(), 0.008, 0.250);
        state_variable_retic_tone->setDerivative(state, (tgt_retic - r_tone) / tau_rt);
    }

    const bool vcr_on = get_enable_vcr();
    const bool ton_on = vcr_on && get_enable_vcr_tonic();
    const bool sc_on  = vcr_on && get_enable_vcr_canal();
    const bool ph_on  = vcr_on && get_enable_vcr_phasic();

    const double vol_move_mag = std::max(
        std::max(xi_des.norm(), std::max(traj_xi.norm(), 0.25 * traj_om.norm())) / 0.0087,
        std::max(p_des.norm(),  std::max(traj_p.norm(),  0.25 * traj_v.norm()))  / 0.0020);
    const double vol_phas_sup   = e_eng * smoothstep01(vol_move_mag);
    const double brace_phas_sup = std::clamp(get_highg_brace_phas_suppress(), 0.0, 0.90) * smoothstep01((urgency_now - 0.50) / 0.50);
    const double phas_gate      = std::max(0.90 * vol_phas_sup, brace_phas_sup);

    const double p_fast = 250.0;
    const double p_sc_fast = std::clamp(get_p_sc_fast_pole(), 15.0, 500.0);
    const double p_ton_b  = std::max(0.5, get_p_ton());
    const double p_sc_b   = std::max(0.15, get_p_sc());
    const double p_sc_fl  = std::max(0.5, get_highg_p_sc_floor());
    const double p_sc_eff_base = (std::min(p_sc_b, p_sc_fl) + g_highg * std::max(0.0, p_sc_b - p_sc_fl)) * (1.0 + std::clamp(get_rfn_psc_boost_gain(), 0.0, 10.0) * s_rw_d);
    const double p_phas_b = std::max(0.05, get_p_phas()) + (1.0 - g_highg) * std::max(0.0, get_highg_phas_pole_boost());
    const double c_om_psc = get_c_omega_p_sc();
    const double c_mu_psc = get_c_musc_p_sc();
    const double tau_ti   = std::max(0.25, get_tau_ton_int());
    const double tau_sg   = std::max(0.10, get_tau_ton_schur());
    const double tau_osg  = std::max(0.20, get_tau_oto_schur());
    const SimTK::Vec3 eta_osg_A = (ton_on && ph_on)
        ? ((sqrt_w_oto * g_highg * (1.0 - phas_gate) / 9.81) * (R_AT * ((baseline_R_head_to_trunk.asMat33() * a_tr_H) % u_up_est_A)))
        : SimTK::Vec3(0.0);

    const SimTK::Vec3 x_sc_vec(
        state_variable_canal_state[0]->getValue(state),
        state_variable_canal_state[1]->getValue(state),
        state_variable_canal_state[2]->getValue(state));
    const SimTK::Vec3 v_sc_vec(
        state_variable_canal_vel[0]->getValue(state),
        state_variable_canal_vel[1]->getValue(state),
        state_variable_canal_vel[2]->getValue(state));
    // Coordinate-free Angelaki/Raphan-Cohen graviceptive-capacity canal pole pencil:
    // P_sc = p_sc * I_3 + PSD(c_omega_p_sc * I_3^-1 * K_g,3 + c_musc_p_sc * I_3^-1 * G_mu,3)
    const SimTK::Mat33 P_sc_op = SimTK::Mat33(p_sc_eff_base)
                               + projectSymmetric3x3PSD(c_om_psc * tensor_Omega_sq + c_mu_psc * tensor_Omega_musc_sq);
    const SimTK::Vec3 u_sc_eff = sc_on ? u_sc_in : SimTK::Vec3(0.0);
    const SimTK::Vec3 p_sc_err = P_sc_op * (u_sc_eff - x_sc_vec);
    const SimTK::Vec3 p_sc_vel = P_sc_op * v_sc_vec;

    for (int i = 0; i < 3; ++i) {
        const double ut = ton_on ? u_ton_in[i] : 0.0;
        const double xt = state_variable_tonic_state[i]->getValue(state);
        const double vt = state_variable_tonic_vel[i]->getValue(state);
        state_variable_tonic_state[i]->setDerivative(state, vt);
        state_variable_tonic_vel[i]->setDerivative(state, (p_ton_b * p_fast) * (ut - xt) - (p_ton_b + p_fast) * vt);
        const double xti = state_variable_tonic_int[i]->getValue(state);
        state_variable_tonic_int[i]->setDerivative(state, xt - xti / tau_ti);
        const double xsg = state_variable_tonic_sg[i]->getValue(state);
        state_variable_tonic_sg[i]->setDerivative(state, (xt - xsg) / tau_sg);
        const double osg1 = state_variable_oto_sg1[i]->getValue(state);
        const double osg2 = state_variable_oto_sg2[i]->getValue(state);
        const double osg3 = state_variable_oto_sg3[i]->getValue(state);
        state_variable_oto_sg1[i]->setDerivative(state, (eta_osg_A[i] - osg1) / tau_osg);
        state_variable_oto_sg2[i]->setDerivative(state, (osg1 - osg2) / tau_osg);
        state_variable_oto_sg3[i]->setDerivative(state, (osg2 - osg3) / tau_osg);

        const double vs = v_sc_vec[i];
        state_variable_canal_state[i]->setDerivative(state, vs);
        state_variable_canal_vel[i]->setDerivative(state, p_sc_fast * p_sc_err[i] - (p_sc_vel[i] + p_sc_fast * vs));

        const double up = ph_on ? (sqrt_w_oto * g_highg * (1.0 - phas_gate) * u_phas_in[i]) : 0.0;
        const double xp = state_variable_phasic_state[i]->getValue(state);
        const double vp = state_variable_phasic_vel[i]->getValue(state);
        state_variable_phasic_state[i]->setDerivative(state, vp);
        state_variable_phasic_vel[i]->setDerivative(state, (p_phas_b * p_fast) * (up - xp) - (p_phas_b + p_fast) * vp);
    }

    // 9. Spinal Fiber CCR & Tier B (GTO Ib, Renshaw, Articular Ligament) ODEs
    const double p_ccr_val = std::max(0.5, get_p_ccr());
    const bool ccr_sp_on = get_enable_ccr() && get_enable_ccr_spinal();
    for (int mi = 0; mi < n_mus; ++mi) {
        const double xc = state_variable_cervico_collic[mi]->getValue(state);
        const double vc = state_variable_cervico_collic_vel[mi]->getValue(state);
        const double u_ia = ccr_sp_on ? clean_ccr_ia_rates[mi] : 0.0;
        state_variable_cervico_collic[mi]->setDerivative(state, vc);
        state_variable_cervico_collic_vel[mi]->setDerivative(state, (p_ccr_val * p_fast) * (u_ia - xc) - (p_ccr_val + p_fast) * vc);
    }

    // 9b. 2nd-Order Butterworth Synaptic Bandwidth Filter on Spinal Tilt-CCR (Lamina VII/IX)
    const double f_ccr_rw_hz = get_rfn_ccr_filt_hz();
    if (f_ccr_rw_hz > 1e-6 && get_enable_ccr() && get_enable_ccr_task()) {
        const double wc = 2.0 * SimTK::Pi * std::clamp(f_ccr_rw_hz, 2.0, 40.0);
        const double s_sp_d = computeSpinalAlertness(urgency_now);
        const SimTK::Mat33 K_ccr_rw_d = s_sp_d * projectSymmetric3x3PSD(
            get_rfn_ccr_grav_gain() * tensor_Kg3 +
            get_rfn_ccr_musc_gain() * tensor_Gmu_horiz);
        const SimTK::Mat33 D_ccr_rw_d = s_sp_d * projectSymmetric3x3PSD(
            get_rfn_dccr_grav_gain() * tensor_Kg3 +
            get_rfn_dccr_musc_gain() * tensor_Gmu_horiz);
        const bool sp_canc_d = get_enable_fusimotor() && get_enable_efference_cancellation();
        const DelayedData del_1c_ccr = getDelayedData(state.getTime(), 0.0145);
        const SimTK::Vec3 p_xi_ccr = (!history.empty() && del_1c_ccr.record.valid) ? del_1c_ccr.record.traj_rot_1c : traj_xi;
        const SimTK::Vec3 p_om_ccr = (!history.empty() && del_1c_ccr.record.valid) ? del_1c_ccr.record.traj_vel_1c : traj_om;
        const double vg_ccr = e_eng * smoothstep01(std::max(p_xi_ccr.norm() / 0.08, p_om_ccr.norm() / 0.10));
        const double pgate_d = 1.0 - ((num_neck_dofs > 6) ? 0.95 : 0.85) * vg_ccr;
        const SimTK::Vec3 c_pe_d = pgate_d * (estimated_neck_rotvec - (sp_canc_d ? SimTK::Vec3(0.0) : p_xi_ccr));
        const SimTK::Vec3 c_ve_d = estimated_neck_omega - (sp_canc_d ? SimTK::Vec3(0.0) : p_om_ccr);
        const SimTK::Vec3 u_rw_ccr = -(K_ccr_rw_d * c_pe_d + D_ccr_rw_d * c_ve_d);
        constexpr double sqrt2 = 1.4142135623730951;
        for (int i = 0; i < 3; ++i) {
            if (!state_variable_rfn_ccr_f0[i] || !state_variable_rfn_ccr_f1[i]) continue;
            const double y0 = state_variable_rfn_ccr_f0[i]->getValue(state);
            const double y1 = state_variable_rfn_ccr_f1[i]->getValue(state);
            state_variable_rfn_ccr_f0[i]->setDerivative(state, y1);
            state_variable_rfn_ccr_f1[i]->setDerivative(state, (wc * wc) * (u_rw_ccr[i] - y0) - (sqrt2 * wc) * y1);
        }
    } else {
        for (int i = 0; i < 3; ++i) {
            if (state_variable_rfn_ccr_f0[i]) state_variable_rfn_ccr_f0[i]->setDerivative(state, -50.0 * state_variable_rfn_ccr_f0[i]->getValue(state));
            if (state_variable_rfn_ccr_f1[i]) state_variable_rfn_ccr_f1[i]->setDerivative(state, -50.0 * state_variable_rfn_ccr_f1[i]->getValue(state));
        }
    }

    if (get_enable_gto_reflex() && n_mus_cap > 0) {
        double ib_buf[160] = {0.0};
        const bool has_ib = sampleDelayedVector(state.getTime(), 0.0025, &HistoryRecord::raw_gto_ib_rate, ib_buf, n_mus_cap);
        const double p_ib = std::max(5.0, get_p_gto_ib());
        const double th_ib = std::max(0.0, get_thresh_gto_ib());
        for (int m = 0; m < n_mus_cap; ++m) {
            double ib_m = has_ib ? ib_buf[m]
                : (cached_tendon_afferent_outputs[m] ? cached_tendon_afferent_outputs[m]->getValue(state) : baseline_tendon_afferent_rates[m]);
            if (use_snoise && !has_ib) applySpindleNoise(ib_m, 24 + 3 * n_mus, 0.25, 0.015, m, noise_time, s_scale);
            const double ib_st = state_variable_gto_ib[m]->getValue(state);
            const double ib_net = std::max(0.0, applyBiologicalDeadband(ib_m - baseline_tendon_afferent_rates[m], th_ib));
            state_variable_gto_ib[m]->setDerivative(state, p_ib * (ib_net - ib_st));
        }
    } else {
        for (int m = 0; m < n_mus; ++m) state_variable_gto_ib[m]->setDerivative(state, -10.0 * state_variable_gto_ib[m]->getValue(state));
    }

    if (get_enable_renshaw() && n_mus_cap > 0) {
        double rn_buf[160] = {0.0};
        const bool has_rn = sampleDelayedVector(state.getTime(), 0.0020, &HistoryRecord::spinal_motor_excitations, rn_buf, n_mus_cap);
        const double tau_rn = std::max(0.004, get_tau_renshaw());
        for (int m = 0; m < n_mus_cap; ++m) {
            const double u_d = has_rn ? rn_buf[m] : last_alpha_motor_excitations[m];
            const double du_r = std::max(0.0, u_d - cached_minimum_excitations[m]);
            const double rv = state_variable_renshaw[m]->getValue(state);
            state_variable_renshaw[m]->setDerivative(state, (du_r - rv) / tau_rn);
        }
    } else {
        for (int m = 0; m < n_mus; ++m) state_variable_renshaw[m]->setDerivative(state, -20.0 * state_variable_renshaw[m]->getValue(state));
    }

    if (n_mus_cap > 0) {
        double ea_buf[160] = {0.0};
        const double tau_eff_arr = tau_7a_alpha + tau_emd_s;
        const bool has_ea = sampleDelayedVector(state.getTime(), tau_eff_arr, &HistoryRecord::spinal_motor_excitations, ea_buf, n_mus_cap);
        const bool use_sz_ea = get_enable_size_principle_recruitment();
        for (int m = 0; m < n_mus_cap; ++m) {
            if (!state_variable_eff_act[m]) continue;
            const double u_arr = has_ea ? ea_buf[m] : last_alpha_motor_excitations[m];
            const double a0_m  = (m < static_cast<int>(baseline_muscle_activations.size())) ? baseline_muscle_activations[m] : cached_minimum_excitations[m];
            const double da_m  = state_variable_eff_act[m]->getValue(state);
            const double a_hat = std::clamp(a0_m + da_m, 0.001, 1.0);
            const double f_asc = 0.5 + 1.5 * a_hat;
            const double w_ea  = 0.5 * (1.0 + std::tanh((u_arr - a_hat) / 0.002));
            const double t_ac  = (use_sz_ea ? cached_tau_act[m]   : 0.010) * f_asc;
            const double t_dc  = (use_sz_ea ? cached_tau_deact[m] : 0.040) / f_asc;
            const double tau_m = t_dc + (t_ac - t_dc) * w_ea;
            state_variable_eff_act[m]->setDerivative(state, (u_arr - a_hat) / tau_m);
        }
    }

    if (get_enable_ligament_reflex()) {
        DelayedData del_lg = getDelayedData(state.getTime(), 0.0150, false);
        const bool has_lg = (!history.empty() && del_lg.record.valid);
        const double vg = has_lg ? std::clamp(del_lg.record.voluntary_activity_gate, 0.0, 1.0) : 0.0;
        const double p_lg = std::max(5.0, get_p_lig_reflex());
        for (int r = 0; r < 4; ++r) {
            const double pac = has_lg ? del_lg.record.raw_lig_pac[r]   : 0.0;
            const double gol = has_lg ? del_lg.record.raw_lig_golgi[r] : 0.0;
            const double u_l = std::clamp(0.45 * pac + (1.0 - 0.85 * vg) * gol, 0.0, 1.0);
            const double lv  = state_variable_lig_reflex[r]->getValue(state);
            state_variable_lig_reflex[r]->setDerivative(state, p_lg * (u_l - lv));
        }
    } else {
        for (int r = 0; r < 4; ++r) state_variable_lig_reflex[r]->setDerivative(state, -10.0 * state_variable_lig_reflex[r]->getValue(state));
    }

    // 10. Proper Lead Compensator States & Inactive Rigid-Segment Muscle States
    const bool int_leads = (state.getTime() > 1e-9 && lead_u0_initialized);
    for (size_t k = 0; k < state_variable_lead_comp.size(); ++k) {
        if (!state_variable_lead_comp[k]) continue;
        const double xt = state_variable_lead_comp[k]->getValue(state);
        const double du = int_leads ? (lead_u_curr[k] - lead_u0[k]) : 0.0;
        const double tp = (k < lead_tau_p.size() && lead_tau_p[k] > 1e-4) ? lead_tau_p[k] : 0.0020;
        state_variable_lead_comp[k]->setDerivative(state, (du - xt) / tp);
    }
    for (const StateVariable* sv : inactive_muscle_svs) {
        if (sv) sv->setDerivative(state, 0.0);
    }

    // 11. Pure-ReLU E/I Push-Pull Lamina VII Premotor Rate-RNN States
    const int alloc_mode = get_premotor_allocator_mode();
    const double tau_pre = std::max(0.001, get_tau_premotor_ode());
    const double gamma_pre = std::clamp(get_gamma_premotor_ode(), 0.05, 4.0);
    const int d_cap_pre = std::min(num_neck_dofs, 32);
    for (int r = 0; r < 32; ++r) {
        const StateVariable* svp = state_variable_premotor_pos[r];
        const StateVariable* svn = state_variable_premotor_neg[r];
        if (!svp || !svn) continue;
        const double rp = std::max(0.0, svp->getValue(state));
        const double rn = std::max(0.0, svn->getValue(state));
        if (alloc_mode != 0 && r < d_cap_pre && state.getTime() > 1e-9) {
            const double e = premotor_err_curr[r];
            const double rp_tgt = std::max(0.0, rp - 0.2 * rn + gamma_pre * e);
            const double rn_tgt = std::max(0.0, rn - 0.2 * rp - gamma_pre * e);
            svp->setDerivative(state, (rp_tgt - rp) / tau_pre);
            svn->setDerivative(state, (rn_tgt - rn) / tau_pre);
        } else {
            svp->setDerivative(state, -50.0 * rp);
            svn->setDerivative(state, -50.0 * rn);
        }
    }

    // 12. Continuous-Time Proprioceptive S^2 Gain-Field Pure-ReLU Neuron ODEs
    // During voluntary turns (is_v2_vol_mode && e_eng > 0), drive Gain-Field posture basis neurons from the
    // 50 ms filtered cuneate_rot state at physiological postural timescale (>= 180 ms; Andersen & Zipser 1988;
    // Pouget & Snyder 2000), breaking the fast 12.5 Hz algebraic gf_rate <-> gf_D_kin/gf_A feedback loop
    // while keeping urgency == 0 passive Bode dynamics bit-identical.
    const bool slow_gf_vol = is_v2_vol_mode && (e_eng > 1e-12);
    const double tau_gf = slow_gf_vol ? std::max(0.18, get_tau_gf_ode()) : std::max(0.001, get_tau_gf_ode());
    const SimTK::Vec3 xi_cun_gf = get_enable_decoder()
        ? (slow_gf_vol ? xi_cun_now : cuneate_posture_rotvec)
        : SimTK::Vec3(0.0);
    const double xi_cun_norm = xi_cun_gf.norm();
    for (int k = 0; k < NUM_GF_PROTOS; ++k) {
        const StateVariable* svg = state_variable_gf_rate[k];
        if (!svg) continue;
        const double rg = std::max(0.0, svg->getValue(state));
        if (gf_initialized && state.getTime() > 1e-9) {
            const double proj = ~gf_unit_dirs[k] * xi_cun_gf;
            const double th_eff = std::max(0.08, gf_thetas[k] - 0.10);
            const double raw_s = (proj - 0.72 * xi_cun_norm - 0.28 * 0.10) / (0.28 * th_eff);
            const double s_tgt = std::max(0.0, raw_s) - std::max(0.0, raw_s - 2.5); // Pure 2-ReLU bounded cone
            svg->setDerivative(state, (s_tgt - rg) / tau_gf);
        } else {
            svg->setDerivative(state, -50.0 * rg);
        }
    }
    if (cb_adapt_states_allocated && sv_cb_grc[0][0][0] && sv_cb_w_pc[0][0][0][0]) {
        if (!get_enable_cerebellar_adaptation()) {
            for (int s = 0; s < 3; ++s)
                for (int k = 0; k < 3; ++k)
                    for (int i = 0; i < 3; ++i) {
                        sv_cb_grc[s][k][i]->setDerivative(state, 0.0);
                        sv_cb_el1[s][k][i]->setDerivative(state, 0.0);
                        sv_cb_el2[s][k][i]->setDerivative(state, 0.0);
                        for (int j = 0; j < 3; ++j) {
                            sv_cb_w_pc[s][k][i][j]->setDerivative(state, 0.0);
                            sv_cb_w_bs[s][k][i][j]->setDerivative(state, 0.0);
                        }
                    }
        } else {
            const bool sp_canc_cb = get_enable_fusimotor() && get_enable_efference_cancellation();
            const DelayedData del_1c_cb = getDelayedData(state.getTime(), 0.0145);
            const SimTK::Vec3 p_xi_cb = (!history.empty() && del_1c_cb.record.valid) ? del_1c_cb.record.traj_rot_1c : (e_eng * xi_neck_des);
            const SimTK::Vec3 p_om_cb = (!history.empty() && del_1c_cb.record.valid) ? del_1c_cb.record.traj_vel_1c : (e_eng * om_neck_des);
            const double vg_cb = e_eng * smoothstep01(std::max(p_xi_cb.norm() / 0.08, p_om_cb.norm() / 0.10));
            const double pgate_cb = 1.0 - ((num_neck_dofs > 6) ? 0.95 : 0.85) * vg_cb;
            const SimTK::Vec3 ccr_p_cb = get_enable_decoder() ? (pgate_cb * (estimated_neck_rotvec - (sp_canc_cb ? SimTK::Vec3(0.0) : p_xi_cb))) : SimTK::Vec3(0.0);
            const SimTK::Vec3 ccr_v_cb = get_enable_decoder() ? (estimated_neck_omega - (sp_canc_cb ? SimTK::Vec3(0.0) : p_om_cb)) : SimTK::Vec3(0.0);
            const SimTK::Mat33 R_est_del_cb = R_est_HW.asMat33() * (~baseline_R_head_to_world.asMat33());
            const SimTK::Mat33 R_trj_del_cb = expSO3(e_eng * traj_xi);
            const SimTK::Vec3 xi_err_T_cb = get_enable_mahony() ? (R_WT * logSO3(R_est_del_cb * (~R_trj_del_cb))) : SimTK::Vec3(0.0);
            const SimTK::Vec3 om_err_T_cb = get_enable_mahony() ? (R_AT * mahony_omega_cached - R_WT * (e_eng * traj_om)) : SimTK::Vec3(0.0);
            const SimTK::Vec3 u_up_T_cb   = get_enable_mahony() ? (R_WT * SimTK::Vec3(0.0, 1.0, 0.0)) : SimTK::Vec3(0.0, 1.0, 0.0);
            const double s_sup_cb = computeSupraspinalAlertness(urgency_now);
            NeckCbAdaptSnapshot cb_snap;
            evaluateNeckCerebellarAdaptation(
                state, xi_err_T_cb, om_err_T_cb, ccr_p_cb, ccr_v_cb, u_up_T_cb, s_sup_cb, cb_snap);
            for (int s = 0; s < 3; ++s)
                for (int k = 0; k < 3; ++k)
                    for (int i = 0; i < 3; ++i) {
                        sv_cb_grc[s][k][i]->setDerivative(state, cb_snap.d_grc[s][k][i]);
                        sv_cb_el1[s][k][i]->setDerivative(state, cb_snap.d_el1[s][k][i]);
                        sv_cb_el2[s][k][i]->setDerivative(state, cb_snap.d_el2[s][k][i]);
                        for (int j = 0; j < 3; ++j) {
                            sv_cb_w_pc[s][k][i][j]->setDerivative(state, cb_snap.d_w_pc[s][k][i][j]);
                            sv_cb_w_bs[s][k][i][j]->setDerivative(state, cb_snap.d_w_bs[s][k][i][j]);
                        }
                    }
        }
    }
}

SimTK::Vec3 HeadNeckNeuralController::computeRfnTrunkTiltVec(
    const SimTK::State& state,
    const SimTK::Rotation& R_est_HW) const
{
    const bool is_v2_rfn = (get_premotor_allocator_mode() == 4)
        && (get_enable_size_principle_recruitment() || std::abs(get_k_spinovest_pos()) > 1e-9 || std::abs(get_d_spinovest_vel()) > 1e-9);
    const double g_pass = is_v2_rfn
        ? (1.0 - 0.95 * computeVoluntaryEngagement(get_urgency()))
        : 1.0;
    if (g_pass <= 1e-6) return SimTK::Vec3(0.0);
    const SimTK::Vec3 xi_cun(
        (get_enable_decoder() && state_variable_cuneate_rot[0]) ? state_variable_cuneate_rot[0]->getValue(state) : 0.0,
        (get_enable_decoder() && state_variable_cuneate_rot[1]) ? state_variable_cuneate_rot[1]->getValue(state) : 0.0,
        (get_enable_decoder() && state_variable_cuneate_rot[2]) ? state_variable_cuneate_rot[2]->getValue(state) : 0.0);
    const SimTK::Mat33 R_hot = expSO3(xi_cun) * baseline_R_head_to_trunk.asMat33();
    const SimTK::Mat33 R_trunk_est_W = R_est_HW.asMat33() * (~R_hot);
    const SimTK::Mat33 R_trunk_delta = R_trunk_est_W * (~baseline_R_trunk_to_world.asMat33());
    const SimTK::Vec3 u_up_trunk = (~R_trunk_delta) * SimTK::Vec3(0.0, 1.0, 0.0);
    return g_pass * (u_up_trunk % SimTK::Vec3(0.0, 1.0, 0.0));
}

void HeadNeckNeuralController::evalPoENeckKinematics(
    const double* q_d,
    const double* qd_d,
    int n_d,
    SimTK::Vec3& out_xi,
    SimTK::Vec3* out_om) const
{
    SimTK::Mat33 R_acc(1.0);
    SimTK::Vec3 om_acc(0.0);
    const int n_use = std::min(n_d, J_omega_d.ncol());
    for (int r = 0; r < n_use; ++r) {
        const SimTK::Vec3 w0_r(J_omega_d(0, r), J_omega_d(1, r), J_omega_d(2, r));
        if (out_om && qd_d) {
            om_acc += (R_acc * w0_r) * qd_d[r];
        }
        const double qr = q_d ? q_d[r] : 0.0;
        if (std::abs(qr) > 1e-14) {
            R_acc = R_acc * expSO3(qr * w0_r);
        }
    }
    out_xi = logSO3(R_acc);
    if (out_om) *out_om = om_acc;
}

void HeadNeckNeuralController::evalSensorNeckKinematics(
    const SimTK::State& state,
    SimTK::Vec3& out_xi_neck,
    SimTK::Vec3& out_om_neck,
    double* out_q_d,
    double* out_qd_d) const
{
    out_xi_neck = SimTK::Vec3(0.0);
    out_om_neck = SimTK::Vec3(0.0);
    const int d_cap = std::min(num_neck_dofs, 32);
    if (out_q_d)  { for (int r = 0; r < d_cap; ++r) out_q_d[r]  = 0.0; }
    if (out_qd_d) { for (int r = 0; r < d_cap; ++r) out_qd_d[r] = 0.0; }
    if (!get_enable_decoder() || d_cap <= 0 || J_omega_d.ncol() < d_cap) return;

    const int n_mus_cap = std::min(static_cast<int>(active_muscle_indices.size()), 160);
    if (n_mus_cap <= 0 || static_cast<int>(state_variable_spindle_length_change.size()) < n_mus_cap) return;

    double dl_s[160] = {0.0}, vl_s[160] = {0.0};
    for (int m = 0; m < n_mus_cap; ++m) {
        dl_s[m] = state_variable_spindle_length_change[m] ? state_variable_spindle_length_change[m]->getValue(state) : 0.0;
        vl_s[m] = state_variable_spindle_velocity[m]      ? state_variable_spindle_velocity[m]->getValue(state)      : 0.0;
    }
    double D_loc[32 * 160];
    const bool use_gf_s = (get_premotor_allocator_mode() == 4 && gf_initialized
        && static_cast<int>(gf_D_kin[0].size()) >= d_cap * n_mus_cap);
    const bool use_poe_s = use_gf_s && isV2PlantMode();
    if (use_gf_s) {
        evalKinematicDecoderFromGF(state, d_cap, n_mus_cap, D_loc);
    }
    double q_loc[32] = {0.0}, qd_loc[32] = {0.0};
    for (int r = 0; r < d_cap; ++r) {
        double sq = 0.0, sv = 0.0;
        for (int m = 0; m < n_mus_cap; ++m) {
            const double dw_0   = proprioceptive_decoder_d(r, m);
            const double dw_tan = use_gf_s  ? D_loc[r * n_mus_cap + m] : dw_0;
            const double dw_sec = use_poe_s ? (0.5 * (dw_0 + dw_tan))  : dw_tan;
            sq += dw_sec * dl_s[m];
            sv += dw_tan * vl_s[m];
        }
        q_loc[r]  = sq;
        qd_loc[r] = sv;
        if (out_q_d)  out_q_d[r]  = sq;
        if (out_qd_d) out_qd_d[r] = sv;
    }
    if (use_poe_s) {
        evalPoENeckKinematics(q_loc, qd_loc, d_cap, out_xi_neck, &out_om_neck);
    } else {
        for (int a = 0; a < 3; ++a) {
            double sx = 0.0, so = 0.0;
            for (int r = 0; r < d_cap; ++r) {
                const double j_ar = J_omega_d(a, r);
                sx += j_ar * q_loc[r];
                so += j_ar * qd_loc[r];
            }
            out_xi_neck[a] = sx;
            out_om_neck[a] = so;
        }
    }
}

void HeadNeckNeuralController::computeControls(const SimTK::State& state, SimTK::Vector& controls) const {
    if (is_calibrating_baseline) return;
    if (!is_initialized) {
        initializeGeometryAndBaseline(state);
    }
    const int d = num_neck_dofs;
    const int M = static_cast<int>(active_muscle_indices.size());
    const auto& muscles = getModel().getMuscles();

    const SimTK::Vec3 traj_xi(
        state_variable_traj_rot[0]->getValue(state),
        state_variable_traj_rot[1]->getValue(state),
        state_variable_traj_rot[2]->getValue(state));
    const SimTK::Vec3 traj_om(
        state_variable_traj_vel[0]->getValue(state),
        state_variable_traj_vel[1]->getValue(state),
        state_variable_traj_vel[2]->getValue(state));
    const SimTK::Vec3 traj_al(
        state_variable_traj_acc[0]->getValue(state),
        state_variable_traj_acc[1]->getValue(state),
        state_variable_traj_acc[2]->getValue(state));
    const SimTK::Vec3 traj_p(
        state_variable_traj_pos[0]->getValue(state),
        state_variable_traj_pos[1]->getValue(state),
        state_variable_traj_pos[2]->getValue(state));
    const SimTK::Vec3 traj_v(
        state_variable_traj_tvel[0]->getValue(state),
        state_variable_traj_tvel[1]->getValue(state),
        state_variable_traj_tvel[2]->getValue(state));
    const SimTK::Vec3 traj_a(
        state_variable_traj_tacc[0]->getValue(state),
        state_variable_traj_tacc[1]->getValue(state),
        state_variable_traj_tacc[2]->getValue(state));

    double w_exact = 0.0;
    evaluateMomentArmMatrix(state, w_exact);
    if (get_premotor_allocator_mode() != 4 && state.getTime() - last_jacobian_update_time > 0.02) {
        if (scratch_J_curr.nrow() != d || scratch_J_curr.ncol() != M) scratch_J_curr.resize(d, M);
        for (int m = 0; m < M; ++m)
            for (int r = 0; r < d; ++r)
                scratch_J_curr(r, m) = flat_J_curr[m * d + r];
        updateDecoderAndSynergies(scratch_J_curr);
        last_jacobian_update_time = state.getTime();
    }

    const double noise_time = state.getTime();
    const double g_nscale   = std::max(0.0, get_noise_scale());
    const bool use_snoise   = get_enable_sensor_noise() && (g_nscale > 1e-9);
    const bool use_mnoise   = get_enable_motor_noise()  && (g_nscale > 1e-9);
    const double s_scale    = use_snoise ? g_nscale : 0.0;
    const double m_scale    = use_mnoise ? g_nscale : 0.0;
    if (use_snoise || use_mnoise) {
        noise_bank.ensureCapacity(noise_time, get_noise_seed(), std::max(1, M), get_enable_gto_reflex());
    }

    // 1. Reconstruct Peripheral Vestibular Signals & Mahony Attitude
    constexpr double reg_canal_t1_c = 0.0175, reg_canal_t2_c = 0.0027;
    constexpr double reg_passband_c = 2.83 * (reg_canal_t2_c / reg_canal_t1_c);
    constexpr double irr_passband_c = 27.09 * (0.0006 / 0.0300);
    constexpr double luen_ft_c = reg_canal_t2_c / reg_canal_t1_c;
    constexpr double luen_sw_c = 1.0 - luen_ft_c;

    double reg_out_c[6] = {0.0}, irr_out[6] = {0.0};
    evaluateBilateralCanalAfferents(state, reg_out_c, irr_out, true, use_snoise, noise_time, s_scale, false);
    const SimTK::Vec3 reg_omega_Hc = (0.5 / reg_passband_c) * (
        right_canal_inverse_matrix * SimTK::Vec3(reg_out_c[0], reg_out_c[1], reg_out_c[2]) +
        left_canal_inverse_matrix  * SimTK::Vec3(reg_out_c[3], reg_out_c[4], reg_out_c[5]));
    const SimTK::Vec3 irr_omega_H = (0.5 / irr_passband_c) * (
        right_canal_inverse_matrix * SimTK::Vec3(irr_out[0], irr_out[1], irr_out[2]) +
        left_canal_inverse_matrix  * SimTK::Vec3(irr_out[3], irr_out[4], irr_out[5]));
    const SimTK::Vec3 irr_omega_A = baseline_R_head_to_trunk.asMat33() * irr_omega_H;
    dbg_last_canal_irr_head = irr_omega_H;

    const double w_dim_c = std::clamp(get_vor_dimorphic_irr_share(), 0.0, 0.5);
    SimTK::Vec3 fused_canal_H(0.0), alpha_canal_H(0.0);
    for (int i = 0; i < 3; ++i) {
        const double ls = state_variable_luen_omega[i]->getValue(state);
        const double luen_raw_i = luen_sw_c * ls + luen_ft_c * reg_omega_Hc[i];
        const double luen_i = (w_dim_c > 1e-9) ? ((1.0 - w_dim_c) * luen_raw_i + w_dim_c * irr_omega_H[i]) : luen_raw_i;
        fused_canal_H[i] = luen_i + state_variable_vs_omega[i]->getValue(state);
        alpha_canal_H[i] = (reg_omega_Hc[i] - ls) / reg_canal_t1_c;
    }
    const SimTK::Vec3 alpha_canal_A = baseline_R_head_to_trunk.asMat33() * alpha_canal_H;
    mahony_omega_cached = get_enable_mahony() ? (baseline_R_head_to_trunk.asMat33() * fused_canal_H) : SimTK::Vec3(0.0);

    double q0 = state_variable_observer_quaternion[0]->getValue(state);
    double q1 = state_variable_observer_quaternion[1]->getValue(state);
    double q2 = state_variable_observer_quaternion[2]->getValue(state);
    double q3 = state_variable_observer_quaternion[3]->getValue(state);
    const double qn = std::sqrt(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3);
    if (qn > 1e-6) { q0 /= qn; q1 /= qn; q2 /= qn; q3 /= qn; }
    const SimTK::Rotation R_est_HW = get_enable_mahony()
        ? SimTK::Rotation(SimTK::Quaternion(q0, q1, q2, q3))
        : baseline_R_head_to_world;
    const SimTK::Mat33 R_est_AW = R_est_HW.asMat33() * (~baseline_R_head_to_trunk.asMat33());
    SimTK::Vec3 xi_neck_sc(0.0), om_neck_sc(0.0);
    double q_sens_ctrl[32] = {0.0}, qd_sens_ctrl[32] = {0.0};
    evalSensorNeckKinematics(state, xi_neck_sc, om_neck_sc, q_sens_ctrl, qd_sens_ctrl);
    const SimTK::Vec3 rfn_tr_xi_Wc(
        state_variable_rfn_tr_xi[0] ? state_variable_rfn_tr_xi[0]->getValue(state) : 0.0,
        state_variable_rfn_tr_xi[1] ? state_variable_rfn_tr_xi[1]->getValue(state) : 0.0,
        state_variable_rfn_tr_xi[2] ? state_variable_rfn_tr_xi[2]->getValue(state) : 0.0);
    const SimTK::Mat33 R_TW_c = expSO3(rfn_tr_xi_Wc) * baseline_R_trunk_to_world.asMat33();
    const SimTK::Mat33 R_WT_c = ~R_TW_c;
    const SimTK::Mat33 R_AT_c = R_WT_c * R_est_AW;
    const SimTK::Vec3 trunk_om_Wc(
        state_variable_rfn_tr_om[0] ? state_variable_rfn_tr_om[0]->getValue(state) : 0.0,
        state_variable_rfn_tr_om[1] ? state_variable_rfn_tr_om[1]->getValue(state) : 0.0,
        state_variable_rfn_tr_om[2] ? state_variable_rfn_tr_om[2]->getValue(state) : 0.0);
    const SimTK::Vec3 xi_neck_des_c = logSO3(R_WT_c * expSO3(traj_xi) * baseline_R_trunk_to_world.asMat33());
    const SimTK::Vec3 om_neck_des_c = R_WT_c * (traj_om - trunk_om_Wc);
    const SimTK::Vec3 al_neck_des_c = R_WT_c * traj_al;
    const SimTK::Vec3 xi_head_now = get_enable_mahony()
        ? logSO3(R_est_HW.asMat33() * (~baseline_R_head_to_world.asMat33()))
        : SimTK::Vec3(0.0);

    // Otolith specific force readout
    const SimTK::Rotation R_HW_true = cached_skull->getTransformInGround(state).R();
    const SimTK::Vec3 g_world(0.0, -9.81, 0.0);
    const SimTK::Vec3 v_sk_Wc = cached_skull->getVelocityInGround(state)[1];
    const double tau_acc_fc = std::clamp(get_tau_oto_acc_filt(), 0.0010, 0.0250);
    SimTK::Vec3 lin_acc_Wc(0.0);
    for (int i = 0; i < 3; ++i) {
        const double vt = state_variable_oto_vel_track[i] ? state_variable_oto_vel_track[i]->getValue(state) : v_sk_Wc[i];
        lin_acc_Wc[i] = (v_sk_Wc[i] - vt) / tau_acc_fc;
    }
    SimTK::Vec3 f_gif_H = (~R_HW_true) * (lin_acc_Wc - g_world);
    const double oto_vest_scale_c = 0.5 * ((get_enable_right_vestibular() ? 1.0 : 0.0) + (get_enable_left_vestibular() ? 1.0 : 0.0));
    const double oto_gvs_res_c = get_enable_gvs() ? get_gvs_otolith_residual_gain() : 0.0;
    if (oto_vest_scale_c < 0.999999 || std::abs(oto_gvs_res_c) > 1e-12) {
        const SimTK::Vec3 f_head0 = -(~baseline_R_head_to_world.asMat33()) * g_world;
        f_gif_H = f_head0 + oto_vest_scale_c * (f_gif_H - f_head0);
        if (std::abs(oto_gvs_res_c) > 1e-12 && oto_vest_scale_c > 0.0) {
            double iL = 0.0, iR = 0.0;
            evaluateGvsRawCurrents(state.getTime(), iL, iR);
            const double i_l_tilde = get_enable_left_vestibular()  ? shapeGvsEarCurrent(iL) : 0.0;
            const double i_r_tilde = get_enable_right_vestibular() ? shapeGvsEarCurrent(iR) : 0.0;
            f_gif_H[2] += oto_vest_scale_c * oto_gvs_res_c * 0.5 * (i_l_tilde - i_r_tilde);
        }
    }

    constexpr double reg_adp_r = 37.4 / 66.0, irr_adp_r = 37.4 / 245.0;
    constexpr double reg_t1 = 0.0276, reg_pb = 0.0175, irr_t1 = 0.0272, irr_pb = 0.0070;
    constexpr double reg_pg = 66.0 / 9.81;
    constexpr double reg_ft = reg_t1 / reg_pb, reg_sw = 1.0 - reg_ft;
    constexpr double irr_ft = irr_t1 / irr_pb, irr_sw = 1.0 - irr_ft;
    constexpr double luen_ft = reg_pb / reg_t1, luen_sw = 1.0 - luen_ft;
    constexpr double luen_adp_w = (1.0 / reg_adp_r) - 1.0;

    SimTK::Vec3 irr_s1(0.0);
    for (int i = 0; i < 3; ++i) {
        irr_s1[i] = (irr_adp_r - 1.0) * state_variable_irregular_otolith_adapt[i]->getValue(state) + f_gif_H[i];
    }
    const double hair_tanh = std::max(0.0, get_phasic_oto_tanh_mps2());
    if (hair_tanh > 1e-6) {
        const SimTK::Vec3 u_up0_H = (~baseline_R_head_to_world.asMat33()) * SimTK::Vec3(0.0, 1.0, 0.0);
        const SimTK::Vec3 ax_p = (~u_up0_H * irr_s1) * u_up0_H;
        irr_s1 = ax_p + applyRadialTanhSat(irr_s1 - ax_p, hair_tanh);
    }
    SimTK::Vec3 oto_irr_H(0.0), oto_luen_H(0.0);
    for (int i = 0; i < 3; ++i) {
        const double ra = state_variable_regular_otolith_adapt[i]->getValue(state);
        const double rm = state_variable_regular_otolith[i]->getValue(state);
        const double im = state_variable_irregular_otolith[i]->getValue(state);
        const double lm = state_variable_luenberger_otolith[i]->getValue(state);
        const double la = state_variable_luenberger_otolith_adapt[i]->getValue(state);
        const double reg_s1 = (reg_adp_r - 1.0) * ra + f_gif_H[i];
        double reg_rate = reg_pg * (reg_sw * rm + reg_ft * reg_s1);
        if (use_snoise) applyRegularOtolithNoise(reg_rate, reg_pg, i, noise_time, s_scale);
        const double reg_f = reg_rate / reg_pg;
        const double luen_s1 = luen_sw * lm + luen_ft * reg_f;
        oto_luen_H[i] = luen_adp_w * la + luen_s1;
        oto_irr_H[i]  = irr_sw * im + irr_ft * irr_s1[i];
        if (use_snoise) applyIrregularOtolithForceNoise(oto_irr_H[i], i, noise_time, s_scale);
    }
    dbg_last_oto_luen_head = oto_luen_H;
    dbg_last_oto_irr_head  = oto_irr_H;

    // 2. Anatomical Inter-Block Delays & Lead Compensators
    const double tau_2a_vn    = std::clamp(get_tau_2a_vn(),    0.0005, 0.0200);
    const double tau_2b_cb    = std::clamp(get_tau_2b_cb(),    0.0005, 0.0200);
    const double tau_ia_del   = std::clamp(get_tau_spindle_ia(), 0.0005, 0.0250);
    const double tau_ii_del   = std::clamp(get_tau_spindle_ii(), 0.0005, 0.0350);
    const double tau_3b_cun   = std::clamp(get_tau_3b_cun(),   0.0005, 0.0250);
    const double tau_4a_unc   = std::clamp(get_tau_4a_unc(),   0.0005, 0.0150);
    const double tau_4b_thal  = std::clamp(get_tau_4b_thal(),  0.0020, 0.0400);
    const double tau_5_mvst   = std::clamp(get_tau_5_mvst(),   0.0005, 0.0250);
    const double tau_7a_alpha = std::clamp(get_tau_7a_alpha(), 0.0005, 0.0150);
    const double tau_emd_s    = std::clamp(get_tau_emd_s(),    0.0000, 0.0400);
    const double tau_7b_gamma = std::clamp(get_tau_7b_gamma(), 0.0005, 0.0250);
    const double tau_1a_tilt  = std::max(0.0020, 0.0090 + (tau_2b_cb - 0.0030) + (tau_7a_alpha - 0.0025) + tau_emd_s);
    const double tau_1b_can   = std::max(0.0020, 0.0100 + (tau_2a_vn - 0.0020) - (tau_4a_unc - 0.0015) + (tau_7a_alpha - 0.0025) + tau_emd_s);
    const double tau_1c_cst   = 0.0145;
    const double alpha_vestib = std::clamp(get_alpha_lead_vestib(), 0.0, 1.2);
    const double alpha_mvst   = std::clamp(get_alpha_lead_mvst(),   0.0, 1.2);
    const double alpha_cb     = std::clamp(get_alpha_lead_cb(),     0.0, 1.2);
    const double alpha_motor  = std::clamp(get_alpha_lead_motor(),  0.0, 1.2);

    double urgency_ctrl  = get_urgency();
    if (get_enable_eye_head_synergy() && fix_eyes_gate_out && fix_conj_rot_out) {
        const double eyes_gc = fix_eyes_gate_out->getValue(state);
        if (eyes_gc > 0.05) {
            const SimTK::Vec3 syn_c(
                state_variable_synergy_xi[0]->getValue(state),
                state_variable_synergy_xi[1]->getValue(state),
                state_variable_synergy_xi[2]->getValue(state));
            const SimTK::Vec3 ecc_c = fix_conj_rot_out->getValue(state)
                + (fix_fov_err_out ? fix_fov_err_out->getValue(state) : SimTK::Vec3(0.0));
            const double dz_eh = std::max(0.01, get_eye_head_deadzone_rad());
            const double syn_act = smoothstep01((syn_c.norm() + 2.0 * std::max(0.0, ecc_c.norm() - dz_eh)) / 0.06);
            urgency_ctrl = std::max(urgency_ctrl, 0.35 * eyes_gc * syn_act);
        }
    }
    const double e_eng_ctrl    = computeVoluntaryEngagement(urgency_ctrl);
    const double s_supra_ctrl  = computeSupraspinalAlertness(urgency_ctrl);
    const double s_spinal_ctrl = computeSpinalAlertness(urgency_ctrl);
    const double hg_env_ctrl   = std::max(0.0, state_variable_highg_acc_env->getValue(state));
    const double g_highg_ctrl  = computeHighGAttenuation(std::max(0.0, get_highg_oto_knee_mps2()), hg_env_ctrl, get_highg_transition_mps2());
    const double tau_lead_eff  = std::clamp(get_tau_lead_pole(), 0.0020, 0.2000) + (1.0 - g_highg_ctrl) * std::max(0.0, get_highg_tau_lead_add_s());

    const double t_sim = state.getTime();
    DelayedData del_4b_ctrl = getDelayedData(t_sim, tau_4b_thal);
    const SimTK::Vec3 del_obs_p_c = (!get_enable_mahony()) ? SimTK::Vec3(0.0)
        : ((!history.empty() && del_4b_ctrl.record.valid) ? del_4b_ctrl.record.est_lin_pos : getObserverPositionVector(state));
    const SimTK::Vec3 del_obs_v_c = (!get_enable_mahony()) ? SimTK::Vec3(0.0)
        : ((!history.empty() && del_4b_ctrl.record.valid) ? del_4b_ctrl.record.est_lin_vel : getObserverVelocityVector(state));

    const double w_tr_c = std::clamp(get_w_translation(), 0.0, 1.0);
    const double k_op_c = get_k_shift_obs_pos(), k_ov_c = get_k_shift_obs_vel();
    const double g_obs_wc = get_enable_mahony() ? (e_eng_ctrl * w_tr_c * smoothstep01((std::abs(k_op_c) + std::abs(k_ov_c)) / 1e-3)) : 0.0;
    const double tau_w_c  = get_tau_obs_washout();
    SimTK::Vec3 obs_p_hpc(0.0), obs_v_hpc(0.0);
    for (int i = 0; i < 3; ++i) {
        obs_p_hpc[i] = (tau_w_c > 1e-3) ? (del_obs_p_c[i] - g_obs_wc * state_variable_obs_pos_wash[i]->getValue(state)) : del_obs_p_c[i];
        obs_v_hpc[i] = (tau_w_c > 1e-3) ? (del_obs_v_c[i] - g_obs_wc * state_variable_obs_vel_wash[i]->getValue(state)) : del_obs_v_c[i];
    }
    obs_p_hpc[1] = 0.0; obs_v_hpc[1] = 0.0;

    const SimTK::Vec3 p_des_c = get_desired_translation_vec();
    const double sh_mag_c = std::max(p_des_c.norm(), std::max(traj_p.norm(), traj_v.norm()));
    const double sh_gate_c = w_tr_c * std::max(g_obs_wc, smoothstep01(sh_mag_c / 1e-5));
    const SimTK::Vec3 p_ref_c = traj_p + k_op_c * obs_p_hpc + k_ov_c * obs_v_hpc;

    std::vector<double> q_null_c, qd_null_c, qdd_null_c;
    double gamma_ik_c = 0.0;
    solveNullspaceShiftIK(w_tr_c, sh_gate_c, get_shift_station_blend(), xi_neck_des_c, om_neck_des_c, al_neck_des_c, p_ref_c, traj_v, traj_a, q_null_c, qd_null_c, qdd_null_c, gamma_ik_c);

    // Active-set Riemannian metric-weighted ROM redistribution IK (inactive unless a joint hits its ROM bound)
    std::vector<double> dq_rom_null, dq_star_rom;
    SimTK::Vec3 lam3_rom_c(0.0);
    if (e_eng_ctrl > 1e-12) {
        solveActiveSetAttitudeIK(xi_neck_des_c, dq_rom_null, dq_star_rom, lam3_rom_c);
        if (static_cast<int>(dq_rom_null.size()) == d) {
            if (static_cast<int>(q_null_c.size()) != d) q_null_c.assign(static_cast<size_t>(d), 0.0);
            for (int k = 0; k < d; ++k) q_null_c[k] += dq_rom_null[k];
        }
    }

    // Build Priority-1 Jacobian J_1 (2x d tangent basis if S^2 gaze ray, else 3 x d J_omega) & Khatib projector N_1^T
    const int d_cap = std::min(d, 32);
    const int M_cap = std::min(M, 160);
    const SimTK::Mat33 R_skull_now_A = (~cached_R_A0_W) * R_HW_true.asMat33();
    SimTK::Vec3 s_gaze_now_A(1.0, 0.0, 0.0);
    int n_p1 = 3;
    double J_p1[3 * 32] = {0.0};
    if (get_enable_gaze_ray_priority()) {
        SimTK::Vec3 s0_g = get_gaze_ray_local_dir();
        if (s0_g.normSqr() > 1e-12) s0_g = s0_g.normalize();
        s_gaze_now_A = (R_WT_c * (R_HW_true.asMat33() * s0_g)).normalize();
        SimTK::Vec3 ref_v = (std::abs(s_gaze_now_A[1]) < 0.9) ? SimTK::Vec3(0.0, 1.0, 0.0) : SimTK::Vec3(1.0, 0.0, 0.0);
        SimTK::Vec3 e_a = (ref_v % s_gaze_now_A).normalize();
        SimTK::Vec3 e_b = (s_gaze_now_A % e_a).normalize();
        n_p1 = 2;
        for (int c = 0; c < d_cap; ++c) {
            const SimTK::Vec3 jw_c(J_omega_d(0, c), J_omega_d(1, c), J_omega_d(2, c));
            J_p1[0 * d_cap + c] = ~e_a * jw_c;
            J_p1[1 * d_cap + c] = ~e_b * jw_c;
        }
    } else {
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < d_cap; ++c) J_p1[r * d_cap + c] = J_omega_d(r, c);
    }

    const bool use_dyn_osc = get_use_dynamically_consistent_osc();
    SimTK::Matrix N1_dyn_wrench(d_cap, d_cap, 0.0);
    if (d_cap > 0) {
        for (int i = 0; i < d_cap; ++i) N1_dyn_wrench(i, i) = 1.0;
        if (use_dyn_osc && M_neck_inv_d.nrow() == d) {
            double Minv_JT[32 * 3] = {0.0};
            for (int r = 0; r < d_cap; ++r) {
                for (int a = 0; a < n_p1; ++a) {
                    double acc = 0.0;
                    for (int k = 0; k < d_cap; ++k) acc += M_neck_inv_d(r, k) * J_p1[a * d_cap + k];
                    Minv_JT[r * 3 + a] = acc;
                }
            }
            double JMJ[9] = {0.0};
            for (int a = 0; a < n_p1; ++a) {
                for (int b = 0; b < n_p1; ++b) {
                    double s = (a == b ? 1e-11 : 0.0);
                    for (int k = 0; k < d_cap; ++k) s += J_p1[a * d_cap + k] * Minv_JT[k * 3 + b];
                    JMJ[a * n_p1 + b] = s;
                }
            }
            double Lambda1[9] = {0.0};
            for (int b = 0; b < n_p1; ++b) {
                double rhs[3] = {0.0}, col[3] = {0.0}; rhs[b] = 1.0;
                if (solveSPDCholesky(n_p1, JMJ, rhs, col)) {
                    for (int a = 0; a < n_p1; ++a) Lambda1[a * n_p1 + b] = col[a];
                }
            }
            // N_1^T = I_d - J_1^T * Lambda_1 * J_1 * M_d^-1
            for (int r = 0; r < d_cap; ++r) {
                for (int c = 0; c < d_cap; ++c) {
                    double sub = 0.0;
                    for (int a = 0; a < n_p1; ++a) {
                        for (int b = 0; b < n_p1; ++b) {
                            sub += J_p1[a * d_cap + r] * Lambda1[a * n_p1 + b] * Minv_JT[c * 3 + b];
                        }
                    }
                    N1_dyn_wrench(r, c) -= sub;
                }
            }
        }
    }
    const SimTK::Matrix& active_null_proj = use_dyn_osc ? N1_dyn_wrench : Pi_null_wrench_d;
    const bool is_v2_ctrl = isV2PlantMode();
    double J_om_pose[3 * 32] = {0.0};
    double Pi_null_pose[32 * 32] = {0.0};
    double N_dyn_pose[32 * 32] = {0.0};
    double w0_gf_pose = 1.0;
    if (d_cap > 0) {
        evalPoseNullspaceFromGF(state, d_cap, J_om_pose, Pi_null_pose, N_dyn_pose, w0_gf_pose);
    }
    const bool use_pose_null_proj = (is_v2_ctrl && d_cap > 6 && gf_initialized);

    // Map filtered station force command + feedforward + ROM redistribution + S^2 intersegmental equilibrium wrench into d-DOF nullspace wrench
    const double b_sh_c = std::clamp(get_shift_station_blend(), 0.0, 1.0);
    const SimTK::Vec3 f_sh_filt(
        get_enable_task_controller() ? (sh_gate_c * state_variable_vol_shift_filt_pos[0]->getValue(state)) : 0.0,
        0.0,
        get_enable_task_controller() ? (sh_gate_c * state_variable_vol_shift_filt_pos[2]->getValue(state)) : 0.0);
    std::vector<double> w_null_vol_raw;
    const bool has_rom_redist = (static_cast<int>(dq_star_rom.size()) == d_cap);
    const bool has_eq_null_ff = (is_v2_ctrl && e_eng_ctrl > 1e-12);
    if (get_enable_task_controller() && (sh_gate_c > 1e-10 || has_rom_redist || has_eq_null_ff) && d_cap > 0) {
        w_null_vol_raw.assign(static_cast<size_t>(d), 0.0);
        double raw_sh_d[32] = {0.0};
        double w_eq_null_ff[32] = {0.0};
        if (has_eq_null_ff) {
            SimTK::Vec3 dummy_eq3(0.0);
            evalEquilibriumFeedforwardFromGF(xi_neck_des_c, d_cap, dummy_eq3, w_eq_null_ff);
        }
        const double ff_gain = w_tr_c * e_eng_ctrl * std::max(0.0, get_c_ff_shift());
        for (int r = 0; r < d_cap; ++r) {
            if (has_eq_null_ff) {
                raw_sh_d[r] += (0.50 * e_eng_ctrl) * w_eq_null_ff[r];
            }
            if (sh_gate_c > 1e-10) {
                double jtf = 0.0;
                for (int a = 0; a < 3; ++a) {
                    const double j_ar = (1.0 - b_sh_c) * J_c1_d(a, r) + b_sh_c * J_com_d(a, r);
                    jtf += j_ar * f_sh_filt[a];
                }
                double kd_qn = 0.0, md_qddn = 0.0;
                if (static_cast<int>(q_null_c.size()) == d && static_cast<int>(qdd_null_c.size()) == d) {
                    for (int c = 0; c < d_cap; ++c) {
                        kd_qn   += Kdisc_neck_d(r, c) * q_null_c[c];
                        md_qddn += M_neck_d(r, c)     * qdd_null_c[c];
                    }
                }
                raw_sh_d[r] += jtf + ff_gain * kd_qn + 0.02 * md_qddn;
            }
            if (has_rom_redist) {
                const double g_rom = computeVoluntaryEngagement(urgency_ctrl);
                double k_rom_w = 0.0;
                if (is_v2_ctrl) {
                    // Continuous open-loop elastic ROM redistribution (dq_rom_null = dq_star - q_unc == 0 at onset,
                    // avoiding both the active-set switching cliff and 2.5 Hz 17D cuneate_q closed-loop ringing):
                    if (static_cast<int>(dq_rom_null.size()) == d_cap) {
                        for (int c = 0; c < d_cap; ++c) {
                            k_rom_w += Kdisc_neck_d(r, c) * dq_rom_null[c];
                        }
                    }
                } else {
                    const double eps_mm = std::max(0.0, get_eps_musc_metric());
                    const double kp_rom = (d_cap > 6) ? 0.85 : 0.65;
                    const SimTK::Vec3 om_neck_rom = R_AT_c * mahony_omega_cached - R_WT_c * trunk_om_Wc;
                    for (int c = 0; c < d_cap; ++c) {
                        const double q_cun_c = (get_enable_decoder() && state_variable_cuneate_q[c])
                            ? state_variable_cuneate_q[c]->getValue(state)
                            : 0.0;
                        const double qd_cun_c = (P_comp_d.nrow() >= d_cap && P_comp_d.ncol() >= 3)
                            ? (P_comp_d(c, 0) * om_neck_rom[0] + P_comp_d(c, 1) * om_neck_rom[1] + P_comp_d(c, 2) * om_neck_rom[2])
                            : 0.0;
                        const double w_rc = Kdisc_neck_d(r, c) + eps_mm * Gmu_neck_d(r, c);
                        const double dq_err = dq_star_rom[c] - q_cun_c;
                        k_rom_w += w_rc * (kp_rom * dq_err - 0.10 * qd_cun_c);
                    }
                }
                raw_sh_d[r] += g_rom * k_rom_w;
            }
        }
        const bool pure_rom_20 = (d_cap > 6 && (has_rom_redist || has_eq_null_ff) && sh_gate_c <= 1e-10);
        const double rom_headroom = 1.0 - 0.85 * smoothstep01((last_qp_max_u - 0.65) / 0.25);
        const double w_rom_cap = (has_eq_null_ff ? 3.2 : 2.5) * rom_headroom;
        for (int r = 0; r < d_cap; ++r) {
            double acc = 0.0;
            for (int c = 0; c < d_cap; ++c) {
                // Compliance-consistent wrench projector Pi_null(q)^T guarantees P_comp(q)^T * w_null == 0 (zero static 3D skull leak):
                const double np_rc = use_pose_null_proj ? Pi_null_pose[c * d_cap + r] : active_null_proj(r, c);
                acc += np_rc * raw_sh_d[c];
            }
            if (pure_rom_20) {
                acc = (w_rom_cap > 1e-6) ? (w_rom_cap * std::tanh(acc / w_rom_cap)) : 0.0;
            }
            w_null_vol_raw[r] = acc;
        }
    }

    const SimTK::Vec3 vol_y(
        get_enable_task_controller() ? state_variable_vol_filt_pos[0]->getValue(state) : 0.0,
        get_enable_task_controller() ? state_variable_vol_filt_pos[1]->getValue(state) : 0.0,
        get_enable_task_controller() ? state_variable_vol_filt_pos[2]->getValue(state) : 0.0);

    // Sender-side proper lead compensators
    SimTK::Vec3 canal_irr_2a, oto_irr_2a, canal_luen_2b, oto_luen_2b;
    SimTK::Vec3 est_ori_4a, est_ori_4b, mah_om_4b;
    SimTK::Vec3 traj_rot_1a, traj_vel_1b, traj_acc_1b, traj_tacc_1b, vol_tau_1c, traj_rot_1c, traj_vel_1c;
    double qdd_plan_tot[32] = {0.0};
    for (int k = 0; k < d_cap; ++k) {
        qdd_plan_tot[k] = e_eng_ctrl * (P_comp_d(k, 0) * al_neck_des_c[0] + P_comp_d(k, 1) * al_neck_des_c[1] + P_comp_d(k, 2) * al_neck_des_c[2])
                        + (k < static_cast<int>(qdd_null_c.size()) ? qdd_null_c[k] : 0.0);
    }
    const SimTK::Vec3 trans_acc_plan = mulBlendedJsta(b_sh_c, J_c1_d, J_com_d, qdd_plan_tot, d_cap);
    for (int i = 0; i < 3; ++i) {
        canal_irr_2a[i] = evalProperLead(0  + i, irr_omega_A[i],         tau_2a_vn,   state, tau_lead_eff, alpha_vestib);
        oto_irr_2a[i]   = evalProperLead(3  + i, oto_irr_H[i],           tau_2a_vn,   state, tau_lead_eff, alpha_vestib);
        canal_luen_2b[i]= evalProperLead(6  + i, fused_canal_H[i],       tau_2b_cb,   state, tau_lead_eff, alpha_vestib);
        oto_luen_2b[i]  = evalProperLead(12 + i, oto_luen_H[i],          tau_2b_cb,   state, tau_lead_eff, alpha_vestib);
        est_ori_4a[i]   = evalProperLead(36 + i, xi_head_now[i],         tau_4a_unc,  state, tau_lead_eff, alpha_cb);
        est_ori_4b[i]   = evalProperLead(39 + i, xi_head_now[i],         tau_4b_thal, state, tau_lead_eff, alpha_cb);
        mah_om_4b[i]    = evalProperLead(42 + i, mahony_omega_cached[i], tau_4b_thal, state, tau_lead_eff, alpha_cb);
        traj_rot_1a[i]  = evalProperLead(45 + i, traj_xi[i],             tau_1a_tilt, state, tau_lead_eff, alpha_cb);
        traj_vel_1b[i]  = evalProperLead(48 + i, traj_om[i],             tau_1b_can,  state, tau_lead_eff, alpha_cb);
        traj_acc_1b[i]  = evalProperLead(51 + i, traj_al[i],             tau_1b_can,  state, tau_lead_eff, alpha_cb);
        vol_tau_1c[i]   = evalProperLead(54 + i, vol_y[i],               tau_1c_cst,  state, tau_lead_eff, alpha_cb);
        traj_rot_1c[i]  = evalProperLead(57 + i, e_eng_ctrl * xi_neck_des_c[i], tau_1c_cst, state, tau_lead_eff, alpha_cb);
        traj_vel_1c[i]  = evalProperLead(60 + i, e_eng_ctrl * om_neck_des_c[i], tau_1c_cst, state, tau_lead_eff, alpha_cb);
        traj_tacc_1b[i] = evalProperLead(71 + i, trans_acc_plan[i],      tau_1b_can,  state, tau_lead_eff, alpha_cb);
    }

    DelayedData del_1a_c = getDelayedData(t_sim, tau_1a_tilt);
    DelayedData del_1b_c = getDelayedData(t_sim, tau_1b_can);
    DelayedData del_1c_c = getDelayedData(t_sim, tau_1c_cst);
    DelayedData del_2a_c = getDelayedData(t_sim, tau_2a_vn);
    DelayedData del_4a_c = getDelayedData(t_sim, tau_4a_unc);

    SimTK::Vec3 cb_tr_1a  = (!history.empty() && del_1a_c.record.valid) ? del_1a_c.record.traj_rot_1a       : traj_xi;
    SimTK::Vec3 cb_tv_1b  = (!history.empty() && del_1b_c.record.valid) ? del_1b_c.record.traj_vel_1b       : traj_om;
    SimTK::Vec3 cb_tta_1b = (!history.empty() && del_1b_c.record.valid) ? del_1b_c.record.traj_trans_acc_1b : trans_acc_plan;
    if (!get_enable_efference_cancellation()) {
        cb_tr_1a = SimTK::Vec3(0.0); cb_tv_1b = SimTK::Vec3(0.0); cb_tta_1b = SimTK::Vec3(0.0);
    }
    const SimTK::Vec3 cb_grav_H = (~R_est_HW.asMat33()) * g_world;
    const SimTK::Vec3 cb_g_adp(
        state_variable_cb_grav_adapt[0]->getValue(state),
        state_variable_cb_grav_adapt[1]->getValue(state),
        state_variable_cb_grav_adapt[2]->getValue(state));
    const SimTK::Vec3 cb_adapted_grav_H = (irr_adp_r - 1.0) * cb_g_adp + cb_grav_H;
    const SimTK::Vec3 c_ton_raw  = xi_head_now - cb_tr_1a;
    const SimTK::Vec3 c_phas_raw = -cb_adapted_grav_H + ((~R_est_HW.asMat33()) * cb_tta_1b);

    SimTK::Vec3 eff_ton_3a, eff_sc_3a, eff_ph_3a;
    for (int i = 0; i < 3; ++i) {
        eff_ton_3a[i] = evalProperLead(24 + i, c_ton_raw[i],  tau_4a_unc, state, tau_lead_eff, alpha_cb);
        eff_sc_3a[i]  = evalProperLead(27 + i, cb_tv_1b[i],   tau_4a_unc, state, tau_lead_eff, alpha_cb);
        eff_ph_3a[i]  = evalProperLead(30 + i, c_phas_raw[i], tau_4a_unc, state, tau_lead_eff, alpha_cb);
    }

    // Diagnostic readout of phasic_oto_input in frame A (apparent whiplash df_A x u_up_A)
    {
        const SimTK::Vec3 arr_irr_oto = (!history.empty() && del_2a_c.record.valid) ? del_2a_c.record.oto_irr_force_2a   : oto_irr_H;
        const SimTK::Vec3 arr_eff_ph  = (!history.empty() && del_4a_c.record.valid) ? del_4a_c.record.eff_phasic_eta_3a  : c_phas_raw;
        const SimTK::Vec3 df_A = baseline_R_head_to_trunk.asMat33() * (arr_irr_oto - arr_eff_ph);
        const SimTK::Vec3 u_up_A = (~R_est_AW) * SimTK::Vec3(0.0, 1.0, 0.0);
        dbg_last_phasic_oto_input = R_AT_c * (df_A % u_up_A);
    }

    // 3. Populate HistoryRecord (recycled from history_pool for zero steady-state heap allocation) & Decode Spindle States
    HistoryRecord rec;
    if (!history_pool.empty()) {
        rec = std::move(history_pool.back());
        history_pool.pop_back();
    }
    rec.valid                            = true;
    rec.est_head_rotvec_4b               = est_ori_4b;
    rec.est_head_rotvec_4a               = est_ori_4a;
    rec.canal_irr_omega_2a               = canal_irr_2a;
    rec.canal_alpha_2a                   = alpha_canal_A;
    rec.canal_luen_omega_2b              = canal_luen_2b;
    rec.oto_irr_force_2a                 = oto_irr_2a;
    rec.oto_luen_force_2b                = oto_luen_2b;
    rec.estimated_rotation_head_to_world = R_est_HW.asMat33();
    rec.trunk_rotation_world             = R_TW_c;
    rec.trunk_omega_world                = trunk_om_Wc;
    rec.head_linear_velocity             = cached_skull->getVelocityInGround(state)[1];
    rec.mahony_omega_4b                  = mah_om_4b;
    rec.est_lin_vel                      = getObserverVelocityVector(state);
    rec.est_lin_pos                      = getObserverPositionVector(state);
    rec.cortical_vol_torque              = vol_tau_1c;
    rec.cortical_vol_null_wrench.assign(w_null_vol_raw.begin(), w_null_vol_raw.end());
    rec.traj_rot_1a                      = traj_rot_1a;
    rec.traj_vel_1b                      = traj_vel_1b;
    rec.traj_acc_1b                      = traj_acc_1b;
    rec.traj_trans_acc_1b                = traj_tacc_1b;
    rec.eff_tonic_tilt_3a                = eff_ton_3a;
    rec.eff_canal_vel_3a                 = eff_sc_3a;
    rec.eff_phasic_eta_3a                = eff_ph_3a;
    rec.traj_rot_1c                      = traj_rot_1c;
    rec.traj_vel_1c                      = traj_vel_1c;
    rec.traj_q_null_1c.assign(q_null_c.begin(), q_null_c.end());
    rec.traj_qd_null_1c.assign(qd_null_c.begin(), qd_null_c.end());

    if (history.empty()) {
        const double k_gs_init = get_enable_fusimotor() ? std::clamp(get_K_gamma_stat(), 0.0, 1.0) : 0.0;
        for (int mi = 0; mi < M; ++mi) {
            const Muscle& mus_i = muscles.get(active_muscle_indices[mi]);
            const double l_opt_i = std::max(1e-4, cached_optimal_fiber_lengths[mi]);
            double L0_i = baseline_normalized_fiber_lengths[mi];
            try { L0_i = std::clamp(mus_i.getFiberLength(state) / l_opt_i, 0.2, 2.5); } catch (...) {}
            baseline_normalized_fiber_lengths[mi] = L0_i;
            baseline_primary_afferent_rates[mi]   = cached_primary_afferent_outputs[mi]   ? cached_primary_afferent_outputs[mi]->getValue(state)   : 0.0;
            baseline_secondary_afferent_rates[mi] = cached_secondary_afferent_outputs[mi] ? cached_secondary_afferent_outputs[mi]->getValue(state) : 0.0;
            const double fd0 = state_variable_spindle_dynamic_fusimotor[mi]->getValue(state);
            const double fs0 = state_variable_spindle_static_fusimotor[mi]->getValue(state);
            const double gs0 = 100.0 * k_gs_init * cached_minimum_excitations[mi];
            double ria0 = 0.0, rii0 = 0.0, kp0 = 1.0;
            evaluateReferenceMileusnicSpindle(mi, L0_i, 0.0, fd0, fs0, gs0, ria0, rii0, kp0);
            baseline_reference_ia_rates[mi] = ria0;
            baseline_reference_ii_rates[mi] = rii0;
            if (cached_tendon_afferent_outputs[mi]) {
                try { baseline_tendon_afferent_rates[mi] = cached_tendon_afferent_outputs[mi]->getValue(state); } catch (...) {}
            }
        }
    }

    rec.raw_spindle_ia_rate.resize(static_cast<size_t>(M));
    rec.raw_spindle_ii_rate.resize(static_cast<size_t>(M));
    rec.raw_gto_ib_rate.resize(static_cast<size_t>(M));
    rec.raw_lig_pac   = SimTK::Vec4(0.0);
    rec.raw_lig_golgi = SimTK::Vec4(0.0);
    if (get_enable_ligament_reflex() && !cached_ligaments.empty()) {
        double sum_p[4] = {0.0}, max_p[4] = {0.0}, sum_g[4] = {0.0}, max_g[4] = {0.0};
        int cnt[4] = {0};
        for (const auto& entry : cached_ligaments) {
            const int r = entry.cluster;
            ++cnt[r];
            const double lam  = entry.strain_out ? entry.strain_out->getValue(state) : 1.0;
            const double edot = entry.rate_out   ? entry.rate_out->getValue(state)   : 0.0;
            const double eps  = std::max(0.0, lam - 1.0);
            if (eps > 0.03 && edot > 1.5) {
                const double dv = edot - 1.5;
                const double sp = smoothstep01((eps - 0.03) / 0.04) * (dv / (dv + 4.0));
                sum_p[r] += sp; if (sp > max_p[r]) max_p[r] = sp;
            }
            const double th_g = std::max(0.15, entry.toe_strain - 1.0);
            if (eps > th_g) {
                const double de = eps - th_g;
                const double sg = (de * de) / (de * de + 0.175 * 0.175);
                sum_g[r] += sg; if (sg > max_g[r]) max_g[r] = sg;
            }
        }
        for (int r = 0; r < 4; ++r) {
            if (cnt[r] > 0) {
                const double inv_n = 1.0 / static_cast<double>(cnt[r]);
                rec.raw_lig_pac[r]   = 0.5 * max_p[r] + 0.5 * (sum_p[r] * inv_n);
                rec.raw_lig_golgi[r] = 0.5 * max_g[r] + 0.5 * (sum_g[r] * inv_n);
            }
        }
    }

    const SimTK::Vec3 om_neck_est = R_AT_c * mahony_omega_cached - R_WT_c * trunk_om_Wc;
    double qd_pinv_c[32] = {0.0};
    for (int k = 0; k < d_cap; ++k) {
        qd_pinv_c[k] = J_omega_pinv(k, 0) * om_neck_est[0]
                     + J_omega_pinv(k, 1) * om_neck_est[1]
                     + J_omega_pinv(k, 2) * om_neck_est[2];
    }
    const double k_gs_c = get_enable_fusimotor() ? std::clamp(get_K_gamma_stat(), 0.0, 1.0) : 0.0;
    const double th_ii_c = std::max(0.0, get_thresh_spindle_ii());
    double ii_del_buf[160] = {0.0}, gs_del_buf[160] = {0.0};
    const bool has_ii_c = sampleDelayedVector(t_sim, tau_ii_del,   &HistoryRecord::raw_spindle_ii_rate,        ii_del_buf, M_cap);
    const bool has_gm_c = sampleDelayedVector(t_sim, tau_7b_gamma, &HistoryRecord::spinal_gamma_stat_commands, gs_del_buf, M_cap);

    double est_dl_c[160] = {0.0}, est_vl_c[160] = {0.0}, cun_dl_c[160] = {0.0};
    const double* j_curr_p = flat_J_curr.data();
    for (int mi = 0; mi < M_cap; ++mi) {
        est_dl_c[mi] = state_variable_spindle_length_change[mi]->getValue(state);
        est_vl_c[mi] = state_variable_spindle_velocity[mi]->getValue(state);
        double raw_ia = cached_primary_afferent_outputs[mi]   ? cached_primary_afferent_outputs[mi]->getValue(state)   : baseline_primary_afferent_rates[mi];
        double raw_ii = cached_secondary_afferent_outputs[mi] ? cached_secondary_afferent_outputs[mi]->getValue(state) : baseline_secondary_afferent_rates[mi];
        if (use_snoise) {
            applySpindleNoise(raw_ia, 24,     0.35, 0.025, mi, noise_time, s_scale);
            applySpindleNoise(raw_ii, 24 + M, 0.20, 0.015, mi, noise_time, s_scale);
        }
        rec.raw_spindle_ia_rate[mi] = raw_ia;
        rec.raw_spindle_ii_rate[mi] = raw_ii;
        if (cached_tendon_afferent_outputs[mi]) {
            double raw_ib = cached_tendon_afferent_outputs[mi]->getValue(state);
            if (use_snoise) applySpindleNoise(raw_ib, 24 + 3 * M, 0.25, 0.015, mi, noise_time, s_scale);
            rec.raw_gto_ib_rate[mi] = raw_ib;
        } else {
            rec.raw_gto_ib_rate[mi] = 0.0;
        }

        const double ii_del_v = has_ii_c ? ii_del_buf[mi] : raw_ii;
        const double fs_now = state_variable_spindle_static_fusimotor[mi]->getValue(state);
        const double gs_arr = has_gm_c ? gs_del_buf[mi] : (100.0 * k_gs_c * cached_minimum_excitations[mi]);
        const double a0_mc  = (mi < static_cast<int>(baseline_muscle_activations.size())) ? baseline_muscle_activations[mi] : cached_minimum_excitations[mi];
        const double act_m  = std::clamp(a0_mc + (state_variable_eff_act[mi] ? state_variable_eff_act[mi]->getValue(state) : 0.0), 0.001, 1.0);
        const double u_est  = last_alpha_motor_excitations[mi];
        const double w_t    = 0.5 * (1.0 + std::tanh((u_est - act_m) / 0.005));
        const bool use_sz_c = get_enable_size_principle_recruitment();
        const double tau_ac = use_sz_c ? cached_tau_act[mi] : 0.010;
        const double tau_dc = use_sz_c ? cached_tau_deact[mi] : 0.025;
        const double da_dt  = (u_est - act_m) / (tau_dc + (tau_ac - tau_dc) * w_t);
        double r_qd = 0.0;
        const int m_base = mi * d;
        for (int k = 0; k < d_cap; ++k) r_qd += j_curr_p[m_base + k] * qd_pinv_c[k];
        const double eff_sc = std::max(1e-4, cached_optimal_fiber_lengths[mi] * cached_cosine_pennation_angles[mi]);
        const double Lp_c = get_enable_efference_cancellation() ? (-(r_qd + 0.049 * cached_tendon_slack_lengths[mi] * da_dt) / eff_sc) : 0.0;
        const double rii_c = evaluateCuneateNeutralReferenceII(baseline_normalized_fiber_lengths[mi], Lp_c, fs_now, gs_arr);
        const double eii_c = get_enable_efference_cancellation()
            ? (baseline_secondary_afferent_rates[mi] + (rii_c - baseline_reference_ii_rates[mi]))
            : baseline_secondary_afferent_rates[mi];
        const double dl_c = cached_fiber_length_scales[mi] * applyBiologicalDeadband(ii_del_v - eii_c, th_ii_c);
        cun_dl_c[mi] = computeTendonCompensatedMtuLength(dl_c, act_m, baseline_muscle_activations[mi], cached_tendon_slack_lengths[mi], get_enable_efference_cancellation());
    }

    if (get_enable_decoder() && d > 0) {
        const int d_dec_c = std::min(d, 32);
        const bool use_gf_dec_c = (get_premotor_allocator_mode() == 4 && gf_initialized
            && static_cast<int>(scratch_D_kin_gf.size()) >= d_dec_c * M_cap
            && static_cast<int>(gf_D_kin[0].size()) >= d_dec_c * M_cap);
        const bool use_poe_dec_c = use_gf_dec_c && is_v2_ctrl;
        if (use_gf_dec_c) {
            evalKinematicDecoderFromGF(state, d_dec_c, M_cap, scratch_D_kin_gf.data());
        }
        double q_arr_c[32] = {0.0}, qd_arr_c[32] = {0.0}, qc_arr_c[32] = {0.0};
        for (int r = 0; r < d; ++r) {
            double sq = 0.0, sv = 0.0, sc = 0.0;
            for (int m = 0; m < M_cap; ++m) {
                const double dw_0   = proprioceptive_decoder_d(r, m);
                const double dw_tan = (use_gf_dec_c  && r < d_dec_c) ? scratch_D_kin_gf[r * M_cap + m] : dw_0;
                const double dw_sec = (use_poe_dec_c && r < d_dec_c) ? (0.5 * (dw_0 + dw_tan)) : dw_tan;
                sq += dw_sec * est_dl_c[m];
                sv += dw_tan * est_vl_c[m];
                sc += dw_sec * cun_dl_c[m];
            }
            estimated_neck_q[r]  = sq;
            estimated_neck_qd[r] = sv;
            cuneate_neck_q[r]    = sc;
            if (r < 32) { q_arr_c[r] = sq; qd_arr_c[r] = sv; qc_arr_c[r] = sc; }
        }
        if (use_poe_dec_c) {
            evalPoENeckKinematics(q_arr_c, qd_arr_c, d_dec_c, estimated_neck_rotvec, &estimated_neck_omega);
            evalPoENeckKinematics(qc_arr_c, nullptr, d_dec_c, cuneate_posture_rotvec, nullptr);
        } else {
            estimated_neck_rotvec   = mulMatVec3(J_omega_d, estimated_neck_q);
            estimated_neck_omega    = mulMatVec3(J_omega_d, estimated_neck_qd);
            cuneate_posture_rotvec  = mulMatVec3(J_omega_d, cuneate_neck_q);
        }
        cuneate_posture_shift_m = 0.945 * mulBlendedJstaVec(b_sh_c, J_c1_d, J_com_d, cuneate_neck_q);
    } else {
        estimated_neck_q.setToZero(); estimated_neck_qd.setToZero(); cuneate_neck_q.setToZero();
        estimated_neck_rotvec = SimTK::Vec3(0.0); estimated_neck_omega = SimTK::Vec3(0.0);
        cuneate_posture_rotvec = SimTK::Vec3(0.0); cuneate_posture_shift_m = SimTK::Vec3(0.0);
    }

    const SimTK::Vec3 sh_vel_vec = (get_enable_decoder() && sh_gate_c > 1e-12)
        ? (sh_gate_c * mulBlendedJstaVec(b_sh_c, J_c1_d, J_com_d, estimated_neck_qd))
        : SimTK::Vec3(0.0);
    for (int i = 0; i < 3; ++i) {
        const double cun_ri = get_enable_decoder() ? state_variable_cuneate_rot[i]->getValue(state) : 0.0;
        rec.est_neck_rotvec_1a3[i] = evalProperLead(15 + i, cun_ri,                  tau_3b_cun, state, tau_lead_eff, alpha_cb);
        rec.est_neck_omega_1a3[i]  = evalProperLead(18 + i, estimated_neck_omega[i], tau_3b_cun, state, tau_lead_eff, alpha_cb);
        const double sh_p = get_enable_decoder() ? (sh_gate_c * state_variable_cuneate_shift[i]->getValue(state)) : 0.0;
        rec.cuneate_shift_3b[i]     = evalProperLead(64 + i, sh_p,          tau_4b_thal, state, tau_lead_eff, alpha_cb);
        rec.cuneate_shift_vel_3b[i] = evalProperLead(67 + i, sh_vel_vec[i], tau_4b_thal, state, tau_lead_eff, alpha_cb);
    }

    // 4. Brainstem VCR Covariant Tensor Pencil Wrench on so(3)*
    const double rw_env_c = state_variable_oto_reweight_env->getValue(state);
    const SimTK::Vec3 exp_up_Hc = (~R_est_HW) * SimTK::Vec3(0.0, 1.0, 0.0);
    const SimTK::Vec3 a_tr_Hc   = oto_luen_H - 9.81 * exp_up_Hc;
    const double a_hor_c = (a_tr_Hc - (~exp_up_Hc * a_tr_Hc) * exp_up_Hc).norm();
    const double rw_a0_c = std::max(0.0, get_oto_reweight_a0_mps2());
    const double rw_ef_c = std::max(rw_env_c, a_hor_c);
    const double rw_r2_c = (rw_a0_c > 1e-6) ? ((rw_ef_c * rw_ef_c) / (rw_a0_c * rw_a0_c)) : 0.0;
    const double w_oto_c = (rw_a0_c > 1e-6) ? (1.0 / (1.0 + rw_r2_c * rw_r2_c)) : 1.0;
    const double sqrt_wo_c = std::sqrt(w_oto_c);
    dbg_last_w_oto_rw = w_oto_c;

    // Continuous Peterka variance-ratio sensory reweighting from filtered rFN trunk-tilt vs linear acceleration
    const double rfn_env_c = state_variable_rfn_tilt_env ? std::max(0.0, state_variable_rfn_tilt_env->getValue(state)) : 0.0;
    const double e_trunk_c = rfn_env_c;
    const double e_lin_c   = state_variable_rfn_lin_env ? std::max(0.0, state_variable_rfn_lin_env->getValue(state)) : rw_env_c;
    const double sig_tilt  = std::clamp(get_rfn_tilt_sigma_rad(), 0.002, 0.250);
    const double lam_lin   = std::clamp(get_rfn_lin_acc_weight(), 1e-5, 1.0000);
    const double et2       = e_trunk_c * e_trunk_c;
    const double den_rw_c  = sig_tilt * sig_tilt + lam_lin * e_lin_c * e_lin_c;
    const double u_rw_c    = (den_rw_c > 1e-12) ? (et2 / den_rw_c) : 0.0;
    const double s_rw_pet  = (u_rw_c * u_rw_c) / (1.0 + u_rw_c * u_rw_c);
    const double w_vcr_pet = 1.0 + std::clamp(get_rfn_vcr_boost_gain(), 0.0, 10.0) * s_rw_pet;
    const double w_ccr_pet = 1.0 - std::clamp(get_rfn_ccr_soften_frac(), 0.0, 0.90) * s_rw_pet;
    dbg_last_rfn_tilt_env = rfn_env_c;
    dbg_last_peterka_s_rw = s_rw_pet;
    dbg_last_peterka_vcr_scale = w_vcr_pet;

    // Explicit BG-PPN, SC, CB/rFN/ECN & Voluntary Plan Ports (evaluated prior to Spinovestibular + MVN/LVN)
    SimTK::Vec3 vol_arr = (!get_enable_task_controller()) ? SimTK::Vec3(0.0)
        : ((!history.empty() && del_1c_c.record.valid) ? del_1c_c.record.cortical_vol_torque : vol_tau_1c);
    if (get_enable_gaze_ray_priority()) {
        vol_arr -= (~s_gaze_now_A * vol_arr) * s_gaze_now_A;
    }
    static const std::vector<double> kEmptyStdVec;
    const std::vector<double>& vol_null_arr = (!get_enable_task_controller()) ? kEmptyStdVec
        : ((!history.empty() && del_1c_c.record.valid && static_cast<int>(del_1c_c.record.cortical_vol_null_wrench.size()) == d)
            ? del_1c_c.record.cortical_vol_null_wrench : w_null_vol_raw);
    const SimTK::Vec3 plan_xi_1c = (!history.empty() && del_1c_c.record.valid) ? del_1c_c.record.traj_rot_1c : traj_xi;
    const SimTK::Vec3 plan_om_1c = (!history.empty() && del_1c_c.record.valid) ? del_1c_c.record.traj_vel_1c : traj_om;
    const std::vector<double>& plan_qn_1c = (!history.empty() && del_1c_c.record.valid && static_cast<int>(del_1c_c.record.traj_q_null_1c.size()) == d)
        ? del_1c_c.record.traj_q_null_1c : q_null_c;
    const std::vector<double>& plan_qdn_1c = (!history.empty() && del_1c_c.record.valid && static_cast<int>(del_1c_c.record.traj_qd_null_1c.size()) == d)
        ? del_1c_c.record.traj_qd_null_1c : qd_null_c;

    const double vol_pos_n = (plan_xi_1c.norm() + 0.5 * stdVecNorm(plan_qn_1c)) / 0.08;
    const double vol_vel_n = (plan_om_1c.norm() + 0.5 * stdVecNorm(plan_qdn_1c)) / 0.10;
    const double vol_act_gate = e_eng_ctrl * smoothstep01(std::max(vol_pos_n, vol_vel_n));
    const double vol_w_pos_n = (traj_xi.norm() + 0.5 * stdVecNorm(plan_qn_1c)) / 0.08;
    const double vol_w_vel_n = (traj_om.norm() + 0.5 * stdVecNorm(plan_qdn_1c)) / 0.10;
    const double vol_world_gate = e_eng_ctrl * smoothstep01(std::max(vol_w_pos_n, vol_w_vel_n));
    const bool sp_cancels_plan = get_enable_fusimotor() && get_enable_efference_cancellation();

    double q_plan_d[32] = {0.0}, qd_plan_d[32] = {0.0};
    for (int k = 0; k < d_cap; ++k) {
        q_plan_d[k]  = P_comp_d(k, 0) * plan_xi_1c[0] + P_comp_d(k, 1) * plan_xi_1c[1] + P_comp_d(k, 2) * plan_xi_1c[2]
                     + (k < static_cast<int>(plan_qn_1c.size()) ? plan_qn_1c[k] : 0.0);
        qd_plan_d[k] = P_comp_d(k, 0) * plan_om_1c[0] + P_comp_d(k, 1) * plan_om_1c[1] + P_comp_d(k, 2) * plan_om_1c[2]
                     + (k < static_cast<int>(plan_qdn_1c.size()) ? plan_qdn_1c[k] : 0.0);
    }

    // Spinovestibular (C5-T1 lower-cervical base-shear afferent projection)
    const double k_sv_p = std::max(0.0, get_k_spinovest_pos());
    const double d_sv_v = std::max(0.0, get_d_spinovest_vel());
    const double c_sv_r = std::max(0.0, get_c_spinovest_rfn());
    const bool sv_active = (k_sv_p > 1e-9 || d_sv_v > 1e-9 || c_sv_r > 1e-9);
    SimTK::Vec3 xi_low_c(0.0), om_low_c(0.0);
    if (get_enable_decoder() && d_cap > 0 && J_omega_low_d.ncol() == d) {
        for (int r = 0; r < 3; ++r) {
            double sx = 0.0, so = 0.0;
            for (int k = 0; k < d_cap; ++k) {
                const double jl = J_omega_low_d(r, k);
                const double dq_l = estimated_neck_q[k]  - (sp_cancels_plan ? 0.0 : q_plan_d[k]);
                const double do_l = estimated_neck_qd[k] - (sp_cancels_plan ? 0.0 : qd_plan_d[k]);
                sx += jl * dq_l;
                so += jl * do_l;
            }
            xi_low_c[r] = sx;
            om_low_c[r] = so;
        }
    }
    if (sv_active) {
        for (int i = 0; i < 3; ++i) {
            rec.spinovest_xi_low[i] = evalProperLead(9 + i, xi_low_c[i], 0.0040, state, tau_lead_eff, alpha_cb);
            rec.spinovest_om_low[i] = om_low_c[i];
        }
    } else {
        rec.spinovest_xi_low = xi_low_c;
        rec.spinovest_om_low = om_low_c;
    }

    SimTK::Vec3 sv_vel_filt(0.0);
    for (int i = 0; i < 3; ++i) {
        sv_vel_filt[i] = state_variable_spinovest_vel[i] ? state_variable_spinovest_vel[i]->getValue(state) : 0.0;
    }
    SimTK::Vec3 tau_inc_now(0.0), tau_ton_now(0.0), tau_sc_now(0.0), tau_ph_now(0.0), tau_spinovest_now(0.0);
    SimTK::Vec3 vcr_x_ton(0.0), vcr_x_ti(0.0), tau_vcr_now(0.0);
    if (get_enable_vcr()) {
        const SimTK::Vec3 x_ton(state_variable_tonic_state[0]->getValue(state),  state_variable_tonic_state[1]->getValue(state),  state_variable_tonic_state[2]->getValue(state));
        const SimTK::Vec3 v_ton(state_variable_tonic_vel[0]->getValue(state),    state_variable_tonic_vel[1]->getValue(state),    state_variable_tonic_vel[2]->getValue(state));
        const SimTK::Vec3 x_ti( state_variable_tonic_int[0]->getValue(state),    state_variable_tonic_int[1]->getValue(state),    state_variable_tonic_int[2]->getValue(state));
        const SimTK::Vec3 x_sg( state_variable_tonic_sg[0]->getValue(state),     state_variable_tonic_sg[1]->getValue(state),     state_variable_tonic_sg[2]->getValue(state));
        const SimTK::Vec3 x_osg(state_variable_oto_sg3[0]->getValue(state),      state_variable_oto_sg3[1]->getValue(state),      state_variable_oto_sg3[2]->getValue(state));
        const SimTK::Vec3 x_sc( state_variable_canal_state[0]->getValue(state),  state_variable_canal_state[1]->getValue(state),  state_variable_canal_state[2]->getValue(state));
        const SimTK::Vec3 v_sc( state_variable_canal_vel[0]->getValue(state),    state_variable_canal_vel[1]->getValue(state),    state_variable_canal_vel[2]->getValue(state));
        const SimTK::Vec3 x_ph( state_variable_phasic_state[0]->getValue(state), state_variable_phasic_state[1]->getValue(state), state_variable_phasic_state[2]->getValue(state));
        const SimTK::Vec3 v_ph( state_variable_phasic_vel[0]->getValue(state),   state_variable_phasic_vel[1]->getValue(state),   state_variable_phasic_vel[2]->getValue(state));
        vcr_x_ton = x_ton;
        vcr_x_ti  = x_ti;

        // Keep fast (~14 ms) brainstem tonic trajectory stiffness (tau_ton_now around traj_rot_1a) at 100%,
        // and mildly attenuate only the irregular-canal high-frequency phase-lead mismatch in tau_sc_now
        // during active voluntary turns (Roy & Cullen 2001, 2004). Identically 1.0 when urgency == 0.
        const double g_vo_sc = is_v2_ctrl ? (1.0 - 0.55 * vol_act_gate) : 1.0;

        if (get_enable_vcr_tonic()) {
            const double w_t = std::max(0.0, get_omega_ton());
            const SimTK::Mat33 K_ton_mat = s_supra_ctrl * projectSymmetric3x3PSD(
                get_alpha_grav_ton() * tensor_Kg3 +
                (w_t * w_t)          * tensor_I3 +
                get_gamma_musc_ton() * tensor_Gmu3 +
                get_c_disc_ton()     * tensor_Kdisc3);
            const SimTK::Mat33 K_ton_rw_mat = s_supra_ctrl * projectSymmetric3x3PSD(
                get_rfn_kton_grav_gain() * tensor_Kg3 +
                get_rfn_kton_musc_gain() * tensor_Gmu_horiz);
            const SimTK::Mat33 Ki_ton_mat = s_supra_ctrl * projectSymmetric3x3PSD(
                get_ki_grav_ton()   * tensor_Kg3 +
                get_c_musc_ki_ton() * tensor_Gmu_horiz);
            const SimTK::Vec3 tau_ti_raw = Ki_ton_mat * x_ti;
            tau_inc_now = -applyRadialTanhSat(tau_ti_raw, 25.0);
            const double b_ts  = std::clamp(get_beta_ton_schur(), 0.0, 0.35);
            const double c_osg = get_enable_vcr_phasic() ? get_c_oto_schur() : 0.0;
            const SimTK::Vec3 schur_in = get_c_ton_schur() * x_sg + b_ts * v_ton + c_osg * x_osg;
            const SimTK::Vec3 tau_sg_schur = applyRadialTanhSat(s_supra_ctrl * (tensor_Gmu_schur * schur_in), 25.0);
            tau_ton_now = -(((w_vcr_pet * K_ton_mat) + (s_rw_pet * K_ton_rw_mat)) * x_ton) + tau_inc_now + (w_ccr_pet * tau_sg_schur);
        }

        if (get_enable_vcr_canal()) {
            const double sc_boost = 1.0 + std::max(0.0, get_highg_sc_gain_boost()) * (1.0 - g_highg_ctrl);
            const SimTK::Mat33 D_sc_mat = (s_supra_ctrl * sc_boost * w_vcr_pet) * projectSymmetric3x3PSD(
                std::max(0.0, get_omega_sc()) * tensor_I3 +
                get_beta_musc_sc()            * tensor_Gmu3 +
                get_c_disc_sc()               * tensor_Kdisc3 +
                get_c_grav_sc()               * tensor_Kg3);
            const SimTK::Mat33 D_sc_rw_mat = (s_supra_ctrl * sc_boost) * projectSymmetric3x3PSD(
                get_rfn_dsc_grav_gain() * tensor_Kg3 +
                get_rfn_dsc_musc_gain() * tensor_Gmu_horiz);
            const SimTK::Mat33 D_sc_tot = D_sc_mat + s_rw_pet * D_sc_rw_mat;
            const double z_s  = std::clamp(get_z_sc() + std::clamp(get_rfn_canal_lead_add_s(), 0.0, 1.00) * s_rw_pet, 0.0, 1.000);
            const double c_in = std::clamp(get_c_inert_sc(), 0.0, 2.0);
            const double in_gate = (1.0 - e_eng_ctrl) * (1.0 - sh_gate_c);
            SimTK::Vec3 tau_in_sc(0.0);
            if (c_in > 1e-8 && in_gate > 1e-6) {
                const SimTK::Vec3 eff_al = get_enable_efference_cancellation()
                    ? ((!history.empty() && del_1b_c.record.valid) ? del_1b_c.record.traj_acc_1b : traj_al)
                    : SimTK::Vec3(0.0);
                const SimTK::Vec3 arr_al = (!history.empty() && del_4b_ctrl.record.valid) ? del_4b_ctrl.record.canal_alpha_2a : alpha_canal_A;
                tau_in_sc = applyRadialTanhSat((s_supra_ctrl * c_in * in_gate) * (tensor_I3_horiz * applyDeadbandVec3(R_AT_c * arr_al - R_WT_c * eff_al, std::max(0.0, get_thresh_vest_scc()))), 25.0);
            }
            tau_sc_now = -g_vo_sc * (D_sc_tot * (x_sc + z_s * v_sc)) + tau_in_sc;
        }

        if (get_enable_vcr_phasic()) {
            constexpr double inv_g = 1.0 / 9.81;
            const SimTK::Mat33 K_phas_mat = (s_supra_ctrl * inv_g) * projectSymmetric3x3PSD(
                get_alpha_inert_phas() * tensor_Kg3 +
                get_gamma_musc_phas()  * tensor_Gmu3 +
                get_c_disc_phas()      * tensor_Kdisc3);
            const double z_p = std::clamp(get_z_phas(), 0.0, 0.500);
            const double s_fl = std::clamp(get_highg_phas_sust_floor(), 0.0, 1.0);
            const double s_mu = s_fl + (1.0 - s_fl) * std::sqrt(g_highg_ctrl);
            SimTK::Vec3 t_sust = -(s_mu * (K_phas_mat * x_ph));
            SimTK::Vec3 t_lead = -(g_highg_ctrl * z_p * (K_phas_mat * v_ph));
            const double l_sat = std::max(0.0, get_phasic_lead_sat_nm());
            if (l_sat > 1e-6) t_lead = applyRadialLinearKneeSat(t_lead, 0.90 * l_sat, l_sat);
            const double p_sat = std::max(0.0, get_phasic_torque_sat_nm());
            if (p_sat > 1e-6) t_sust = applyRadialLinearKneeSat(t_sust, 0.90 * p_sat, p_sat);
            tau_ph_now = sqrt_wo_c * (t_sust + t_lead);
            tau_ph_now = applyRadialTanhSat(tau_ph_now, std::max(0.0, get_phasic_torque_tanh_nm()));
        }

        if ((k_sv_p > 1e-9 || d_sv_v > 1e-9) && get_enable_decoder()) {
            const DelayedData del_sv_c = getDelayedData(t_sim, 0.0040);
            const SimTK::Vec3 arr_xi_low = (!history.empty() && del_sv_c.record.valid) ? del_sv_c.record.spinovest_xi_low : xi_low_c;
            tau_spinovest_now = -s_supra_ctrl * (1.0 - vol_act_gate) * (k_sv_p * (tensor_Kdisc3 * arr_xi_low) + d_sv_v * (tensor_I3 * sv_vel_filt));
        }
        tau_vcr_now = tau_ton_now + tau_sc_now + tau_ph_now + tau_spinovest_now;
    }

    // Snapshot Nucleus Ports 1-6 (Spinovestibular, CB/rFN/ECN, INC, MVN/LVN, SC, BG-PPN)
    port_spinovest_state.xi_low_3         = xi_low_c;
    port_spinovest_state.omega_low_raw_3  = om_low_c;
    port_spinovest_state.omega_low_filt_3 = sv_vel_filt;
    port_spinovest_state.tau_spinovest_3  = tau_spinovest_now;

    port_cb_rfn_state.s_rw_peterka        = s_rw_pet;
    port_cb_rfn_state.w_vcr_scale         = w_vcr_pet;
    port_cb_rfn_state.w_ccr_scale         = w_ccr_pet;
    port_cb_rfn_state.cuneate_posture_3   = cuneate_posture_rotvec;
    port_cb_rfn_state.cuneate_shift_3     = cuneate_posture_shift_m;

    port_inc_state.x_ton_3                = vcr_x_ton;
    port_inc_state.x_ti_3                 = vcr_x_ti;
    port_inc_state.tau_inc_3              = tau_inc_now;
    const double tau_ti_p                 = std::max(0.25, get_tau_ton_int());
    port_inc_state.dx_ti_dt_3             = vcr_x_ton - vcr_x_ti / tau_ti_p;

    port_mvn_lvn_state.tau_ton_3          = tau_ton_now;
    port_mvn_lvn_state.tau_sc_3           = tau_sc_now;
    port_mvn_lvn_state.tau_ph_3           = tau_ph_now;
    port_mvn_lvn_state.tau_spinovest_3    = tau_spinovest_now;
    port_mvn_lvn_state.tau_mvn_lvn_total_3 = tau_vcr_now;

    port_sc_state.xi_sc_target_3          = traj_xi;
    port_sc_state.urgency_sc_boost        = std::max(0.0, urgency_ctrl - get_urgency());

    port_bg_ppn_state.e_eng               = e_eng_ctrl;
    port_bg_ppn_state.s_supra             = s_supra_ctrl;
    port_bg_ppn_state.s_spinal            = s_spinal_ctrl;
    port_bg_ppn_state.vol_act_gate        = vol_act_gate;
    port_bg_ppn_state.vol_world_gate      = vol_world_gate;

    port_inc_last_torque       = tau_inc_now;
    port_spinovest_last_torque = tau_spinovest_now;
    port_mvn_lvn_last_torque   = tau_vcr_now;
    port_bg_ppn_last_gates     = SimTK::Vec3(e_eng_ctrl, s_supra_ctrl, vol_act_gate);
    port_sc_last_target_rotvec = traj_xi;

    for (int i = 0; i < 3; ++i) {
        rec.brainstem_vcr_torque[i] = evalProperLead(33 + i, tau_vcr_now[i], tau_5_mvst, state, tau_lead_eff, alpha_mvst);
    }

    // 5. Spinal Fiber + Tucker/SVD Synergy Ia Reflex Drive (GL(d)-Invariant Tensor Contraction, normalized per 100 pps)
    rec.spinal_ccr_drive.assign(static_cast<size_t>(M), 0.0);
    double ia_drive_norm_sq = 0.0;
    if (get_enable_ccr() && get_enable_ccr_spinal() && M_cap > 0) {
        const double k_loc = s_spinal_ctrl * std::max(0.0, get_kappa_ia_local());
        const double k_syn = s_spinal_ctrl * std::max(0.0, get_kappa_ia_synergy());
        const double z_c   = std::clamp(get_z_ccr(), 0.0, 5.0);
        const bool has_wh  = (static_cast<int>(ccr_hemispheric_weights.size()) == M);
        double ia_sig[160] = {0.0};
        double ia_bal[160] = {0.0};
        double syn_drive[160] = {0.0};
        for (int m = 0; m < M_cap; ++m) {
            const double xc = state_variable_cervico_collic[m]->getValue(state);
            const double vc = state_variable_cervico_collic_vel[m]->getValue(state);
            const double wh = has_wh ? ccr_hemispheric_weights[m] : 1.0;
            ia_sig[m] = 0.01 * std::max(0.0, xc + z_c * vc);
            ia_bal[m] = wh * ia_sig[m];
        }
        // Rank-r synergy projection on hemispherically balanced Ia drive: P_syn * ia_bal = V_syn * (V_syn^T * ia_bal)
        if (k_syn > 1e-10 && synergy_proj_V.nrow() == M) {
            const int r_cols = std::min(synergy_proj_V.ncol(), 32);
            double coeff[32] = {0.0};
            for (int c = 0; c < r_cols; ++c)
                for (int m = 0; m < M_cap; ++m) coeff[c] += synergy_proj_V(m, c) * ia_bal[m];
            for (int m = 0; m < M_cap; ++m) {
                double s = 0.0;
                for (int c = 0; c < r_cols; ++c) s += synergy_proj_V(m, c) * coeff[c];
                syn_drive[m] = std::max(0.0, s);
            }
        }
        for (int m = 0; m < M_cap; ++m) {
            const double dm = std::clamp(w_ccr_pet * (k_loc * ia_bal[m] + k_syn * syn_drive[m]), 0.0, 1.0);
            rec.spinal_ccr_drive[m] = dm;
            ia_drive_norm_sq += dm * dm;
        }
    }

    // 6. Spinal Lamina IX Summing Junction: Descending Voluntary + MVST VCR + Covariant CCR + Nullspace Anti-Buckling
    DelayedData del_mvst = getDelayedData(t_sim, tau_5_mvst);
    const SimTK::Vec3 vcr_arr = (!get_enable_vcr()) ? SimTK::Vec3(0.0)
        : ((!history.empty() && del_mvst.record.valid) ? del_mvst.record.brainstem_vcr_torque : rec.brainstem_vcr_torque);

    SimTK::Vec3 tau_ccr_3(0.0);
    if (get_enable_ccr() && get_enable_ccr_task()) {
        const SimTK::Mat33 K_ccr_mat = s_spinal_ctrl * projectSymmetric3x3PSD(
            get_c_disc_ccr()     * tensor_Kdisc3 +
            get_gamma_musc_ccr() * tensor_Gmu3 +
            get_c_grav_ccr()     * tensor_Kg3);
        const SimTK::Mat33 K_ccr_rw_mat = s_spinal_ctrl * projectSymmetric3x3PSD(
            get_rfn_ccr_grav_gain() * tensor_Kg3 +
            get_rfn_ccr_musc_gain() * tensor_Gmu_horiz);
        const SimTK::Mat33 D_ccr_rw_mat = s_spinal_ctrl * projectSymmetric3x3PSD(
            get_rfn_dccr_grav_gain() * tensor_Kg3 +
            get_rfn_dccr_musc_gain() * tensor_Gmu_horiz);
        const SimTK::Vec3 ref_xi = sp_cancels_plan ? SimTK::Vec3(0.0) : plan_xi_1c;
        const SimTK::Vec3 ref_om = sp_cancels_plan ? SimTK::Vec3(0.0) : plan_om_1c;
        const double pos_gate = 1.0 - ((num_neck_dofs > 6) ? 0.95 : 0.85) * vol_act_gate;
        const double z_c   = std::clamp(get_z_ccr(), 0.0, 5.0);
        const double k_ob  = s_spinal_ctrl * get_kappa_obliq_ccr();
        const double b_ob  = s_spinal_ctrl * get_beta_obliq_ccr();
        const double c_sch = s_spinal_ctrl * get_c_schur_obliq_ccr();
        const SimTK::Vec3 ccr_pos_err = pos_gate * (estimated_neck_rotvec - ref_xi);
        const SimTK::Vec3 ccr_vel_err = estimated_neck_omega - ref_om;
        const double b_ccr_add = std::clamp(get_rfn_ccr_damp_boost(), 0.0, 12.0) * s_rw_pet;
        const SimTK::Vec3 ccr_pos_w = w_ccr_pet * ccr_pos_err;
        const SimTK::Vec3 ccr_base_w = ccr_pos_w + (w_ccr_pet * z_c) * ccr_vel_err;
        const bool use_rfn_ccr_f2 = (get_rfn_ccr_filt_hz() > 1e-6) && state_variable_rfn_ccr_f0[0];
        const SimTK::Vec3 tau_ccr_rw_3 = use_rfn_ccr_f2
            ? SimTK::Vec3(
                  state_variable_rfn_ccr_f0[0]->getValue(state),
                  state_variable_rfn_ccr_f0[1]->getValue(state),
                  state_variable_rfn_ccr_f0[2]->getValue(state))
            : SimTK::Vec3(-(K_ccr_rw_mat * ccr_pos_err + D_ccr_rw_mat * ccr_vel_err));
        tau_ccr_3 = -(K_ccr_mat * (ccr_base_w + b_ccr_add * ccr_vel_err))
                  + (s_rw_pet * tau_ccr_rw_3)
                  + (tensor_Gmu_off * (k_ob * ccr_pos_w + (w_ccr_pet * b_ob) * ccr_vel_err))
                  + c_sch * (tensor_Gmu_schur * ccr_base_w);
    }

    SimTK::Vec3 total_tau_3 = vol_arr + vcr_arr + tau_ccr_3;
    if (get_enable_cerebellar_adaptation() && cb_adapt_states_allocated && sv_cb_grc[0][0][0] && sv_cb_w_pc[0][0][0][0]) {
        const SimTK::Vec3 ccr_p_adp = get_enable_decoder()
            ? ((1.0 - ((num_neck_dofs > 6) ? 0.95 : 0.85) * vol_act_gate) * (estimated_neck_rotvec - (sp_cancels_plan ? SimTK::Vec3(0.0) : plan_xi_1c)))
            : SimTK::Vec3(0.0);
        const SimTK::Vec3 ccr_v_adp = get_enable_decoder()
            ? (estimated_neck_omega - (sp_cancels_plan ? SimTK::Vec3(0.0) : plan_om_1c))
            : SimTK::Vec3(0.0);
        const SimTK::Mat33 R_est_del_c = R_est_HW.asMat33() * (~baseline_R_head_to_world.asMat33());
        const SimTK::Mat33 R_trj_del_c = expSO3(e_eng_ctrl * traj_xi);
        const SimTK::Vec3 xi_err_T_c = get_enable_mahony() ? (R_WT_c * logSO3(R_est_del_c * (~R_trj_del_c))) : SimTK::Vec3(0.0);
        const SimTK::Vec3 om_err_T_c = get_enable_mahony() ? (R_AT_c * mahony_omega_cached - R_WT_c * (e_eng_ctrl * traj_om)) : SimTK::Vec3(0.0);
        const SimTK::Vec3 u_up_T_c   = get_enable_mahony() ? (R_WT_c * SimTK::Vec3(0.0, 1.0, 0.0)) : SimTK::Vec3(0.0, 1.0, 0.0);
        NeckCbAdaptSnapshot cb_snap_c;
        evaluateNeckCerebellarAdaptation(
            state, xi_err_T_c, om_err_T_c, ccr_p_adp, ccr_v_adp, u_up_T_c, s_supra_ctrl, cb_snap_c);
        cb_adapt_last_s_supra = s_supra_ctrl;
        cb_adapt_last_cf_err  = cb_snap_c.cf_err_T;
        total_tau_3 += cb_snap_c.total_out_T;
    } else {
        cb_adapt_last_s_supra = 1.0;
        cb_adapt_last_cf_err  = SimTK::Vec3(0.0);
    }
    total_tau_3 = applyRadialLinearKneeSat(total_tau_3, 120.0, 150.0);

    // Refresh pose-updated J_om_pose, Pi_null_pose, N_dyn_pose with current decoded spindle states:
    if (d_cap > 0) {
        evalPoseNullspaceFromGF(state, d_cap, J_om_pose, Pi_null_pose, N_dyn_pose, w0_gf_pose);
    }

    // Chain Nullspace Curvature Anti-Buckling & PRF/MRF Reticulospinal Wrench in ker(J_omega(q)):
    double w_buckle_d[32] = {0.0};
    double w_retic_damp_d[32] = {0.0};
    SimTK::Vec3 dbg_bkl_dipole(0.0);
    double vol_bkl_gate_eff = 1.0;
    const bool shift_active_20 = (d > 6 && sh_gate_c > 0.5);
    const double vol_bkl_atten = (d > 6) ? (is_v2_ctrl ? 0.94 : 0.96) : 0.82;
    const double vol_bkl_gate_raw = 1.0 - vol_bkl_atten * std::max(vol_act_gate, (shift_active_20 || sh_gate_c > 0.5) ? 1.0 : 0.0);
    const double retic_tone_val = (get_enable_retic_dynamics() && state_variable_retic_tone)
        ? std::clamp(state_variable_retic_tone->getValue(state), 0.0, 1.0)
        : vol_bkl_gate_raw;
    vol_bkl_gate_eff = retic_tone_val;
    if (get_enable_antibuckling() && d_cap > 0) {
        const double kap_b = s_spinal_ctrl * std::max(0.0, get_kappa_buckle()) * vol_bkl_gate_eff;
        const double bet_cfg = std::max(0.0, get_beta_buckle());
        const double bet_vol_floor = (d <= 6) ? 0.05 : (shift_active_20 ? 0.001 : std::max(is_v2_ctrl ? 0.003 : 0.0, get_beta_buckle_vol()));
        const double bet_b = std::max(s_spinal_ctrl * bet_cfg, vol_act_gate * bet_vol_floor);
        const double d_ret = s_spinal_ctrl * std::max(0.0, get_d_retic_postural()) * vol_bkl_gate_eff;
        double stat_null[32] = {0.0};
        double dyn_null[32] = {0.0};
        double r_qd_err[32] = {0.0};
        const bool use_bkl_lp = get_use_tonic_nullspace_posture() && !shift_active_20;
        for (int r = 0; r < d_cap; ++r) {
            double qn = 0.0, qdn = 0.0;
            if (use_bkl_lp) {
                qn = state_variable_bkl_null[r] ? state_variable_bkl_null[r]->getValue(state) : 0.0;
                for (int c = 0; c < d_cap; ++c) qdn += Pi_null_pose[r * d_cap + c] * estimated_neck_qd[c];
                if (r < static_cast<int>(plan_qdn_1c.size())) qdn -= plan_qdn_1c[r];
            } else {
                for (int c = 0; c < d_cap; ++c) {
                    qn  += Pi_null_pose[r * d_cap + c] * estimated_neck_q[c];
                    qdn += Pi_null_pose[r * d_cap + c] * estimated_neck_qd[c];
                }
                if (!sp_cancels_plan) {
                    if (r < static_cast<int>(plan_qn_1c.size()))  qn  -= plan_qn_1c[r];
                    if (r < static_cast<int>(plan_qdn_1c.size())) qdn -= plan_qdn_1c[r];
                }
            }
            stat_null[r] = kap_b * qn;
            dyn_null[r]  = bet_b * qdn;
            r_qd_err[r]  = d_ret * (estimated_neck_qd[r] - (sp_cancels_plan ? 0.0 : qd_plan_d[r]));
        }
        double raw_stat[32] = {0.0};
        double raw_dyn[32] = {0.0};
        double raw_ret_d[32] = {0.0};
        for (int r = 0; r < d_cap; ++r) {
            double acc_s = 0.0, acc_d = 0.0, acc_rd = 0.0;
            for (int c = 0; c < d_cap; ++c) {
                acc_s  -= Kdisc_neck_d(r, c) * stat_null[c];
                acc_d  -= Kdisc_neck_d(r, c) * dyn_null[c];
                if (d_ret > 1e-12) acc_rd -= Kdisc_neck_d(r, c) * r_qd_err[c];
            }
            raw_stat[r]  = acc_s;
            raw_dyn[r]   = acc_d;
            raw_ret_d[r] = acc_rd;
        }
        const double e_vol_np = use_pose_null_proj ? e_eng_ctrl : 0.0;
        const bool split_khatib_bkl = (!get_use_dynamically_consistent_osc() && d > 6 && N_dyn_wrench_d.nrow() == d_cap);
        for (int k = 0; k < d_cap; ++k) {
            double wb = 0.0, wrd = 0.0;
            if (e_vol_np > 1e-12) {
                for (int c = 0; c < d_cap; ++c) {
                    const double np_base = active_null_proj(k, c);
                    const double np_stat = (1.0 - e_vol_np) * np_base + e_vol_np * Pi_null_pose[c * d_cap + k];
                    const double np_dyn  = (1.0 - e_vol_np) * np_base + e_vol_np * N_dyn_pose[k * d_cap + c];
                    wb += np_stat * raw_stat[c] + np_dyn * raw_dyn[c];
                    if (d_ret > 1e-12) wrd += np_dyn * raw_ret_d[c];
                }
            } else if (split_khatib_bkl) {
                for (int c = 0; c < d_cap; ++c) {
                    wb  += N_dyn_pose[k * d_cap + c] * (raw_stat[c] + raw_dyn[c]);
                    if (d_ret > 1e-12) wrd += N_dyn_pose[k * d_cap + c] * raw_ret_d[c];
                }
            } else {
                for (int c = 0; c < d_cap; ++c) {
                    wb  += active_null_proj(k, c) * (raw_stat[c] + raw_dyn[c]);
                    if (d_ret > 1e-12) wrd += active_null_proj(k, c) * raw_ret_d[c];
                }
            }
            w_buckle_d[k]     = wb;
            w_retic_damp_d[k] = wrd;
            const SimTK::Vec3 jk_col(J_om_pose[0 * d_cap + k], J_om_pose[1 * d_cap + k], J_om_pose[2 * d_cap + k]);
            dbg_bkl_dipole += (0.5 * neck_dipole_sign[k] * (-(wb + wrd))) * jk_col;
        }
    }

    // Distribute 3D wrench + nullspace wrenches + SE(3)* station wrench onto d generalized coordinates for Bounded QP:
    double target_torque_qp[32] = {0.0};
    double null_tot_d[32] = {0.0};
    double vcr_d[32] = {0.0};
    double ccr_d[32] = {0.0};
    if (d_cap > 0) {
        const double e_vol_np = use_pose_null_proj ? e_eng_ctrl : 0.0;
        const double comp_sh = std::clamp(get_vcr_compliant_share(), 0.0, 1.0);
        const double ccr_comp_sh = std::clamp(get_retic_ccr_compliant_share(), 0.0, 1.0);
        const SimTK::Vec3 eff_total = (ccr_comp_sh > 1e-6) ? (total_tau_3 - vcr_arr - tau_ccr_3) : (total_tau_3 - vcr_arr);
        for (int r = 0; r < d_cap; ++r) {
            vcr_d[r] = J_om_pose[0 * d_cap + r] * vcr_arr[0] + J_om_pose[1 * d_cap + r] * vcr_arr[1] + J_om_pose[2 * d_cap + r] * vcr_arr[2];
        }
        if (comp_sh > 1e-6) {
            try {
                const SimTK::Vec3 a_vcr = tensor_I3.invert() * vcr_arr;
                double qdd_vcr[32] = {0.0}, w_in[32] = {0.0};
                for (int r = 0; r < d_cap; ++r)
                    qdd_vcr[r] = P_comp_d(r, 0) * a_vcr[0] + P_comp_d(r, 1) * a_vcr[1] + P_comp_d(r, 2) * a_vcr[2];
                for (int r = 0; r < d_cap; ++r)
                    for (int c = 0; c < d_cap; ++c) w_in[r] += M_neck_d(r, c) * qdd_vcr[c];
                for (int r = 0; r < d_cap; ++r) {
                    double nw = 0.0;
                    for (int c = 0; c < d_cap; ++c) {
                        const double np_rc = (1.0 - e_vol_np) * active_null_proj(r, c) + e_vol_np * N_dyn_pose[r * d_cap + c];
                        nw += np_rc * w_in[c];
                    }
                    vcr_d[r] += comp_sh * nw;
                }
            } catch (...) {}
        }
        if (ccr_comp_sh > 1e-6) {
            for (int r = 0; r < d_cap; ++r) {
                ccr_d[r] = J_om_pose[0 * d_cap + r] * tau_ccr_3[0] + J_om_pose[1 * d_cap + r] * tau_ccr_3[1] + J_om_pose[2 * d_cap + r] * tau_ccr_3[2];
            }
            try {
                const SimTK::Vec3 q_ccr = tensor_Kdisc3.invert() * tau_ccr_3;
                double q_comp_c[32] = {0.0}, w_kdisc_c[32] = {0.0};
                for (int r = 0; r < d_cap; ++r)
                    q_comp_c[r] = P_comp_d(r, 0) * q_ccr[0] + P_comp_d(r, 1) * q_ccr[1] + P_comp_d(r, 2) * q_ccr[2];
                for (int r = 0; r < d_cap; ++r)
                    for (int c = 0; c < d_cap; ++c) w_kdisc_c[r] += Kdisc_neck_d(r, c) * q_comp_c[c];
                for (int r = 0; r < d_cap; ++r) {
                    double nw = 0.0;
                    for (int c = 0; c < d_cap; ++c) {
                        const double np_rc = (1.0 - e_vol_np) * active_null_proj(r, c) + e_vol_np * Pi_null_pose[c * d_cap + r];
                        nw += np_rc * w_kdisc_c[c];
                    }
                    ccr_d[r] += ccr_comp_sh * nw;
                }
            } catch (...) {}
        }
        double vol_comp_null_d[32] = {0.0};
        if (use_pose_null_proj && e_eng_ctrl > 1e-12) {
            try {
                const SimTK::Vec3 q_vol_c = tensor_Kdisc3.invert() * eff_total;
                double q_comp_v[32] = {0.0}, w_kdisc_v[32] = {0.0};
                for (int r = 0; r < d_cap; ++r)
                    q_comp_v[r] = P_comp_d(r, 0) * q_vol_c[0] + P_comp_d(r, 1) * q_vol_c[1] + P_comp_d(r, 2) * q_vol_c[2];
                for (int r = 0; r < d_cap; ++r)
                    for (int c = 0; c < d_cap; ++c) w_kdisc_v[r] += Kdisc_neck_d(r, c) * q_comp_v[c];
                for (int r = 0; r < d_cap; ++r) {
                    double nw = 0.0;
                    for (int c = 0; c < d_cap; ++c) nw += Pi_null_pose[c * d_cap + r] * w_kdisc_v[c];
                    vol_comp_null_d[r] = (0.30 * e_eng_ctrl) * nw;
                }
            } catch (...) {}
        }
        for (int r = 0; r < d_cap; ++r) {
            const double vn_r = (r < static_cast<int>(vol_null_arr.size())) ? vol_null_arr[r] : 0.0;
            null_tot_d[r] = vn_r + vol_comp_null_d[r] + w_buckle_d[r] + w_retic_damp_d[r];
        }
        for (int r = 0; r < d_cap; ++r) {
            const double vc_r = J_om_pose[0 * d_cap + r] * eff_total[0] + J_om_pose[1 * d_cap + r] * eff_total[1] + J_om_pose[2 * d_cap + r] * eff_total[2];
            target_torque_qp[r] = vc_r + vcr_d[r] + ((ccr_comp_sh > 1e-6) ? ccr_d[r] : 0.0) + null_tot_d[r];
        }

        port_prf_mrf_state.retic_tone       = retic_tone_val;
        port_prf_mrf_state.vol_bkl_gate_eff = vol_bkl_gate_eff;
        port_prf_mrf_state.dbg_retic_dipole_3 = dbg_bkl_dipole;
        for (int r = 0; r < 32; ++r) {
            port_prf_mrf_state.vcr_d[r]          = (r < d_cap) ? vcr_d[r]          : 0.0;
            port_prf_mrf_state.ccr_d[r]          = (r < d_cap) ? ccr_d[r]          : 0.0;
            port_prf_mrf_state.w_buckle_d[r]     = (r < d_cap) ? w_buckle_d[r]     : 0.0;
            port_prf_mrf_state.w_retic_damp_d[r] = (r < d_cap) ? w_retic_damp_d[r] : 0.0;
        }
        port_prf_mrf_last_torque = dbg_bkl_dipole;

        // Direct SE(3)* spatial wrench interface at configurable task_station_body + task_station_offset
        const SimTK::Vec3 m_cmd = get_commanded_moment_vec();
        const SimTK::Vec3 f_cmd = get_commanded_force_vec();
        if ((m_cmd.normSqr() > 1e-18 || f_cmd.normSqr() > 1e-18) && !cached_body_names.empty()) {
            const std::string target_body = get_task_station_body().empty() ? std::string("skull") : get_task_station_body();
            int bi = -1;
            for (int b = 0; b < static_cast<int>(cached_body_names.size()); ++b) {
                if (cached_body_names[b] == target_body) { bi = b; break; }
            }
            if (bi >= 0 && static_cast<int>(cached_body_v_cols.size()) >= d_cap) {
                const SimTK::Vec3 dr_W = cached_body_R0_W[bi] * (get_task_station_offset() - cached_body_com_loc[bi]);
                for (int r = 0; r < d_cap; ++r) {
                    const SimTK::Vec3 w_W = cached_body_R0_W[bi] * cached_body_w_cols[r][bi];
                    const SimTK::Vec3 v_W = cached_body_v_cols[r][bi] + (w_W % dr_W);
                    const SimTK::Vec3 w_A = (~cached_R_A0_W) * w_W;
                    const SimTK::Vec3 v_A = (~cached_R_A0_W) * v_W;
                    target_torque_qp[r] += (~w_A * m_cmd) + (~v_A * f_cmd);
                }
            }
        }
        if (d_cap > 6) {
            for (int r = 0; r < d_cap; ++r) {
                const double qlo = neck_qmin[r];
                const double qhi = neck_qmax[r];
                if ((qhi - qlo) > 0.12) continue;
                const double qr = neck_q0[r] + estimated_neck_q[r];
                if (target_torque_qp[r] > 0.0) {
                    target_torque_qp[r] *= smoothstep01((qhi - qr) / 0.008);
                } else if (target_torque_qp[r] < 0.0) {
                    target_torque_qp[r] *= smoothstep01((qr - qlo) / 0.008);
                }
            }
        }
    }

    // Evaluate dynamic Priority-1 acceleration leak || J_1 * M_d^-1 * (w_null + w_buckle) ||_2
    double leak_sq = 0.0;
    if (d_cap > 0 && M_neck_inv_d.nrow() == d) {
        double qdd_n[32] = {0.0};
        for (int r = 0; r < d_cap; ++r) {
            double s = 0.0;
            for (int c = 0; c < d_cap; ++c) s += M_neck_inv_d(r, c) * null_tot_d[c];
            qdd_n[r] = s;
        }
        for (int a = 0; a < n_p1; ++a) {
            double s = 0.0;
            for (int r = 0; r < d_cap; ++r) s += J_p1[a * d_cap + r] * qdd_n[r];
            leak_sq += s * s;
        }
    }
    dbg_last_osc_accel_leak = std::sqrt(leak_sq);

    // 7. Muscle Allocator: Exact d-DOF Semismooth-Newton Bounded QP (mode 0) OR
    //    Pure-ReLU E/I Lamina VII Premotor Rate-RNN (1=live A(q), 2=static A0, 3=alpha-pool A0, 4=spindle Gain-Field A_hat/P_hat)
    double alpha_exc[160] = {0.0};
    const bool allow_bilateral_u0 = (getProperty_baseline_muscle_excitations().size() > 0);
    for (int m = 0; m < M_cap; ++m) alpha_exc[m] = cached_minimum_excitations[m];
    for (int r = 0; r < 32; ++r) premotor_err_curr[r] = 0.0;

    double deliv_qp_d[32] = {0.0};
    double premotor_lam_tot[32] = {0.0};
    const int alloc_mode = get_premotor_allocator_mode();
    const double* P_use_premotor = (d_cap > 0 && static_cast<int>(cached_P0_premotor.size()) >= d_cap * d_cap)
        ? cached_P0_premotor.data() : nullptr;
    const double* A_use_diag = nullptr;
    double diag_rho_eff = 1e-3 * (1.0 + 2.0 * w_exact);
    double relu_min_r_diag = 0.0;
    double relu_ov_max_diag = 0.0;
    double gf_min_r_diag = 1e9;

    const bool use_henn = get_enable_size_principle_recruitment() && (d_cap > 0) && (M_cap > 0) && (static_cast<int>(cached_slow_twitch_frac.size()) >= M_cap);
    double henn_w[160];
    for (int m = 0; m < M_cap; ++m) henn_w[m] = 1.0;
    double s_burst_sz = 0.0;
    if (use_henn) {
        SimTK::Vec3 tgt_3_pre(0.0);
        for (int a = 0; a < 3; ++a) {
            double st = 0.0;
            for (int r = 0; r < d_cap; ++r) st += P_comp_d(r, a) * target_torque_qp[r];
            tgt_3_pre[a] = st;
        }
        s_burst_sz = smoothstep01((tgt_3_pre.norm() - 3.5) / 12.0);
        const double k_sp = std::clamp(get_k_size_principle(), 0.0, 1.0);
        for (int m = 0; m < M_cap; ++m) {
            henn_w[m] = std::clamp(1.0 + k_sp * ((1.0 - 1.5 * s_burst_sz) * (cached_slow_twitch_frac[m] - 0.50)), 0.65, 1.40);
        }
    }

    if (d_cap > 0 && M_cap > 0) {
        const double rho = 1e-3 * (1.0 + 2.0 * w_exact);
        diag_rho_eff = rho;
        const bool use_gain_field = (alloc_mode == 4 && gf_initialized
            && static_cast<int>(scratch_A_gf.size()) >= M_cap * d_cap
            && static_cast<int>(scratch_P_gf.size()) >= d_cap * d_cap
            && static_cast<int>(cached_A0_premotor.size()) >= M_cap * d_cap
            && static_cast<int>(cached_P0_premotor.size()) >= d_cap * d_cap);
        const bool use_static_a0 = ((alloc_mode == 2 || alloc_mode == 3)
            && static_cast<int>(cached_A0_premotor.size()) >= M_cap * d_cap
            && static_cast<int>(cached_P0_premotor.size()) >= d_cap * d_cap);

        if (use_gain_field) {
            double s_gf[NUM_GF_PROTOS] = {0.0};
            double s_sum = 0.0;
            for (int k = 0; k < NUM_GF_PROTOS; ++k) {
                const double rg_k = (t_sim > 1e-9 && state_variable_gf_rate[k])
                    ? std::max(0.0, state_variable_gf_rate[k]->getValue(state)) : 0.0;
                gf_min_r_diag = std::min(gf_min_r_diag, rg_k);
                s_gf[k] = rg_k;
                s_sum += rg_k;
            }
            double w0_gf = 0.0;
            double w_gf[NUM_GF_PROTOS] = {0.0};
            if (s_sum <= 1.0) {
                w0_gf = 1.0 - s_sum;
                for (int k = 0; k < NUM_GF_PROTOS; ++k) w_gf[k] = s_gf[k];
            } else {
                for (int k = 0; k < NUM_GF_PROTOS; ++k) w_gf[k] = s_gf[k] / s_sum;
            }
            const int nA = M_cap * d_cap;
            const int nP = d_cap * d_cap;
            for (int i = 0; i < nA; ++i) scratch_A_gf[i] = w0_gf * cached_A0_premotor[i];
            for (int i = 0; i < nP; ++i) scratch_P_gf[i] = w0_gf * cached_P0_premotor[i];
            for (int k = 0; k < NUM_GF_PROTOS; ++k) {
                const double wk = w_gf[k];
                if (wk <= 1e-7) continue;
                const double* Ak = gf_A[k].data();
                const double* Pk = gf_P[k].data();
                for (int i = 0; i < nA; ++i) scratch_A_gf[i] += wk * Ak[i];
                for (int i = 0; i < nP; ++i) scratch_P_gf[i] += wk * Pk[i];
            }
            diag_rho_eff = 1e-3 * (1.0 + 2.0 * (1.0 - w0_gf));
        }

        double* A_qp = nullptr;
        if (!use_static_a0 && !use_gain_field) {
            if (static_cast<int>(scratch_A_qp.size()) < M_cap * d_cap) {
                scratch_A_qp.assign(static_cast<size_t>(M_cap * d_cap), 0.0);
            }
            A_qp = scratch_A_qp.data();
            for (int m = 0; m < M_cap; ++m) {
                double f_eff = cached_maximum_isometric_forces[m];
                if (w_exact > 0.0) {
                    const Muscle& mus = muscles.get(active_muscle_indices[m]);
                    const double fl = std::clamp(mus.getActiveForceLengthMultiplier(state), 0.10, 1.25);
                    const double ca = std::clamp(mus.getCosPennationAngle(state), 0.50, 1.0);
                    f_eff *= ((1.0 - w_exact) + w_exact * (fl * ca));
                }
                for (int r = 0; r < d_cap; ++r) A_qp[m * d_cap + r] = j_curr_p[m * d + r] * f_eff;
            }
        }

        if (alloc_mode != 0 && (use_gain_field || P_use_premotor != nullptr)) {
            const double* A_use = use_gain_field ? scratch_A_gf.data()
                                : (use_static_a0 ? cached_A0_premotor.data() : A_qp);
            if (use_gain_field) P_use_premotor = scratch_P_gf.data();
            A_use_diag = A_use;
            double lam_tot[32] = {0.0};
            double ff_lam[32] = {0.0};
            const int n_ff_passes = std::clamp(get_premotor_ff_passes(), 0, 12);
            const double g_uni_ff = std::clamp(get_premotor_unilateral_ff_gain(), 0.0, 1.0);
            const double sat_leak = is_v2_ctrl ? 0.03 : 0.10;
            const double rho_loop = use_gain_field ? diag_rho_eff : rho;
            relu_min_r_diag = use_gain_field ? gf_min_r_diag : 1e9;
            relu_ov_max_diag = 0.0;
            for (int r = 0; r < d_cap; ++r) {
                double ff = 0.0;
                for (int c = 0; c < d_cap; ++c) ff += P_use_premotor[r * d_cap + c] * target_torque_qp[c];
                ff_lam[r] = ff;
            }
            if (n_ff_passes > 0 && g_uni_ff > 1e-8) {
                double z_ff[160] = {0.0};
                for (int m = 0; m < M_cap; ++m) {
                    const double* a_m = A_use + m * d_cap;
                    double z0 = 0.0;
                    for (int r = 0; r < d_cap; ++r) z0 += a_m[r] * ff_lam[r];
                    z_ff[m] = use_henn ? (henn_w[m] * z0) : z0;
                }
                double p_prev[32] = {0.0};
                double r_prev[32] = {0.0};
                double rz_prev = 0.0;
                bool has_prev = false;
                for (int pass = 0; pass < n_ff_passes; ++pass) {
                    double deliv_ff[32] = {0.0};
                    double sat_ff[32] = {0.0};
                    for (int m = 0; m < M_cap; ++m) {
                        const double* a_m = A_use + m * d_cap;
                        const double u0_m = cached_minimum_excitations[m];
                        const double u_lo_m = allow_bilateral_u0 ? 0.005 : u0_m;
                        const double u_raw = u0_m + z_ff[m];
                        const double r_a = std::max(0.0, u_raw - u_lo_m);
                        const double r_s = std::max(0.0, u_raw - 1.0);
                        const double du_m = (u_lo_m + r_a - r_s) - u0_m;
                        if (std::abs(du_m) > 1e-18) {
                            for (int r = 0; r < d_cap; ++r) deliv_ff[r] += a_m[r] * du_m;
                        }
                        if (r_s > 1e-18) {
                            for (int r = 0; r < d_cap; ++r) sat_ff[r] += a_m[r] * r_s;
                        }
                    }
                    double res_ff[32] = {0.0};
                    for (int r = 0; r < d_cap; ++r) {
                        res_ff[r] = target_torque_qp[r] - deliv_ff[r] - rho_loop * ff_lam[r] - sat_leak * sat_ff[r];
                    }
                    double z_p[32] = {0.0};
                    double rz = 0.0;
                    for (int r = 0; r < d_cap; ++r) {
                        double zr = 0.0;
                        for (int c = 0; c < d_cap; ++c) zr += P_use_premotor[r * d_cap + c] * res_ff[c];
                        z_p[r] = zr;
                        rz += res_ff[r] * zr;
                    }
                    if (rz <= 1e-12) break;
                    double p_ff[32] = {0.0};
                    if (!has_prev || rz_prev <= 1e-18) {
                        for (int r = 0; r < d_cap; ++r) p_ff[r] = z_p[r];
                    } else {
                        double num_pr = 0.0;
                        for (int r = 0; r < d_cap; ++r) num_pr += (res_ff[r] - r_prev[r]) * z_p[r];
                        const double beta = std::clamp(num_pr / rz_prev, 0.0, 2.0);
                        double rp_dot = 0.0;
                        for (int r = 0; r < d_cap; ++r) {
                            p_ff[r] = z_p[r] + beta * p_prev[r];
                            rp_dot += res_ff[r] * p_ff[r];
                        }
                        if (rp_dot <= 0.0) {
                            for (int r = 0; r < d_cap; ++r) p_ff[r] = z_p[r];
                        }
                    }
                    double q_ff[160] = {0.0};
                    double q_ff_unsc[160] = {0.0};
                    for (int m = 0; m < M_cap; ++m) {
                        const double* a_m = A_use + m * d_cap;
                        double qm = 0.0;
                        for (int r = 0; r < d_cap; ++r) qm += a_m[r] * p_ff[r];
                        q_ff_unsc[m] = qm;
                        q_ff[m] = use_henn ? (henn_w[m] * qm) : qm;
                    }
                    double c0 = 0.0;
                    double pp = 0.0;
                    for (int r = 0; r < d_cap; ++r) {
                        c0 += p_ff[r] * (target_torque_qp[r] - rho_loop * ff_lam[r]);
                        pp += p_ff[r] * p_ff[r];
                    }
                    double a = 0.0;
                    double a_lo = 0.0;
                    double a_hi = 10.0;
                    for (int it1d = 0; it1d < 4; ++it1d) {
                        double f_a = c0 - rho_loop * a * pp;
                        double fp_a = rho_loop * pp + 1e-12;
                        for (int m = 0; m < M_cap; ++m) {
                            const double qm = q_ff[m];
                            const double q_u = q_ff_unsc[m];
                            const double u0_m = cached_minimum_excitations[m];
                            const double u_lo_m = allow_bilateral_u0 ? 0.005 : u0_m;
                            const double ur = u0_m + z_ff[m] + a * qm;
                            const double r_a = std::max(0.0, ur - u_lo_m);
                            const double r_s = std::max(0.0, ur - 1.0);
                            const double du_m = (u_lo_m + r_a - r_s) - u0_m;
                            f_a -= q_u * (du_m + sat_leak * r_s);
                            const bool act = (ur > u_lo_m && ur < 1.0);
                            const bool sat = (ur >= 1.0);
                            if (act || sat) {
                                fp_a += ((act ? 1.0 : 0.0) + (sat ? sat_leak : 0.0)) * (q_u * qm);
                            }
                        }
                        if (f_a > 0.0) a_lo = std::max(a_lo, a);
                        else a_hi = std::min(a_hi, a);
                        const double step_1d = f_a / fp_a;
                        double a_try = a + step_1d;
                        if (a_try <= a_lo || a_try >= a_hi) a_try = 0.5 * (a_lo + a_hi);
                        a = std::clamp(a_try, 0.0, 10.0);
                        if (std::abs(step_1d) < 1e-7) break;
                    }
                    const double alpha_step = g_uni_ff * a;
                    for (int r = 0; r < d_cap; ++r) {
                        ff_lam[r] += alpha_step * p_ff[r];
                        p_prev[r] = p_ff[r];
                        r_prev[r] = res_ff[r];
                    }
                    for (int m = 0; m < M_cap; ++m) z_ff[m] += alpha_step * q_ff[m];
                    rz_prev = rz;
                    has_prev = true;
                }
            }
            for (int r = 0; r < d_cap; ++r) {
                const double rp = state_variable_premotor_pos[r]
                    ? std::max(0.0, state_variable_premotor_pos[r]->getValue(state)) : 0.0;
                const double rn = state_variable_premotor_neg[r]
                    ? std::max(0.0, state_variable_premotor_neg[r]->getValue(state)) : 0.0;
                relu_min_r_diag = std::min(relu_min_r_diag, std::min(rp, rn));
                relu_ov_max_diag = std::max(relu_ov_max_diag, rp * rn);
                lam_tot[r] = ff_lam[r] + (rp - rn);
                premotor_lam_tot[r] = lam_tot[r];
            }
            double max_u = 0.0;
            double sat_torque_d[32] = {0.0};
            for (int m = 0; m < M_cap; ++m) {
                const double* a_m = A_use + m * d_cap;
                double z = 0.0;
                for (int r = 0; r < d_cap; ++r) z += a_m[r] * lam_tot[r];
                if (use_henn) z *= henn_w[m];
                const double u0_m = cached_minimum_excitations[m];
                const double u_lo_m = allow_bilateral_u0 ? 0.005 : u0_m;
                const double u_raw = u0_m + z;
                const double r_alpha = std::max(0.0, u_raw - u_lo_m);
                const double r_sat   = std::max(0.0, u_raw - 1.0);
                const double u_m     = u_lo_m + r_alpha - r_sat;
                const double du_m    = u_m - u0_m;
                alpha_exc[m] = u_m;
                max_u = std::max(max_u, u_m);
                if (std::abs(du_m) > 1e-18) {
                    for (int r = 0; r < d_cap; ++r) deliv_qp_d[r] += a_m[r] * du_m;
                }
                if (r_sat > 1e-18) {
                    for (int r = 0; r < d_cap; ++r) sat_torque_d[r] += a_m[r] * r_sat;
                }
            }
            last_qp_max_u = max_u;
            double res_d[32] = {0.0};
            for (int r = 0; r < d_cap; ++r) {
                res_d[r] = target_torque_qp[r] - deliv_qp_d[r] - rho_loop * lam_tot[r] - sat_leak * sat_torque_d[r];
            }
            for (int r = 0; r < d_cap; ++r) {
                double e = 0.0;
                for (int c = 0; c < d_cap; ++c) e += P_use_premotor[r * d_cap + c] * res_d[c];
                premotor_err_curr[r] = e;
            }
        } else {
            A_use_diag = A_qp;
            double u_max_qp[160] = {0.0};
            double u_min_qp[160] = {0.0};
            for (int m = 0; m < M_cap; ++m) {
                u_max_qp[m] = std::max(0.0, 1.0 - cached_minimum_excitations[m]);
                u_min_qp[m] = allow_bilateral_u0 ? std::min(0.0, 0.005 - cached_minimum_excitations[m]) : 0.0;
            }

            auto evalDual = [&](const double* lam, double* du_o, double* z_o, double* g_o) -> double {
                double psi = 0.0;
                for (int r = 0; r < d_cap; ++r) {
                    psi += 0.5 * rho * lam[r] * lam[r] - target_torque_qp[r] * lam[r];
                    g_o[r] = rho * lam[r] - target_torque_qp[r];
                }
                for (int m = 0; m < M_cap; ++m) {
                    const double* a_m = A_qp + m * d_cap;
                    double z = 0.0;
                    for (int r = 0; r < d_cap; ++r) z += a_m[r] * lam[r];
                    if (use_henn) z *= henn_w[m];
                    z_o[m] = z;
                    double du = 0.0;
                    if (z >= u_max_qp[m]) {
                        du = u_max_qp[m];
                        psi += u_max_qp[m] * z - 0.5 * u_max_qp[m] * u_max_qp[m];
                    } else if (z <= u_min_qp[m]) {
                        du = u_min_qp[m];
                        psi += u_min_qp[m] * z - 0.5 * u_min_qp[m] * u_min_qp[m];
                    } else {
                        du = z;
                        psi += 0.5 * z * z;
                    }
                    du_o[m] = du;
                    if (std::abs(du) > 1e-18) {
                        for (int r = 0; r < d_cap; ++r) g_o[r] += a_m[r] * du;
                    }
                }
                return psi;
            };

            double G_full[32 * 32] = {0.0};
            double H_qp[32 * 32]   = {0.0};
            for (int m = 0; m < M_cap; ++m) {
                const double* a_m = A_qp + m * d_cap;
                const double wh_g = use_henn ? henn_w[m] : 1.0;
                for (int r = 0; r < d_cap; ++r) {
                    const double ar = a_m[r] * wh_g;
                    for (int c = 0; c < d_cap; ++c) G_full[r * d_cap + c] += ar * a_m[c];
                }
            }
            for (int i = 0; i < d_cap * d_cap; ++i) H_qp[i] = G_full[i];
            for (int r = 0; r < d_cap; ++r) H_qp[r * d_cap + r] += rho;

            double lam_qp[32] = {0.0};
            if (!solveSPDCholesky(d_cap, H_qp, target_torque_qp, lam_qp)) {
                for (int r = 0; r < d_cap; ++r) lam_qp[r] = target_torque_qp[r] / std::max(1e-6, H_qp[r * d_cap + r]);
            }

            double du_qp[160] = {0.0}, z_qp[160] = {0.0}, grad_qp[32] = {0.0};
            double psi_curr = evalDual(lam_qp, du_qp, z_qp, grad_qp);
            double neg_g[32] = {0.0}, dlam[32] = {0.0}, lam_try[32] = {0.0}, du_try[160] = {0.0}, z_try[160] = {0.0}, g_try[32] = {0.0};

            const int max_qp_it = (d_cap > 6) ? 35 : 20;
            for (int it = 0; it < max_qp_it; ++it) {
                double g_inf = 0.0;
                for (int r = 0; r < d_cap; ++r) g_inf = std::max(g_inf, std::abs(grad_qp[r]));
                if (g_inf < 1e-6) break;

                for (int i = 0; i < d_cap * d_cap; ++i) H_qp[i] = 0.0;
                for (int r = 0; r < d_cap; ++r) H_qp[r * d_cap + r] = rho;
                int n_free = 0;
                for (int m = 0; m < M_cap; ++m) {
                    if (z_qp[m] > u_min_qp[m] && z_qp[m] < u_max_qp[m]) {
                        ++n_free;
                        const double* a_m = A_qp + m * d_cap;
                        const double wh_h = use_henn ? henn_w[m] : 1.0;
                        for (int r = 0; r < d_cap; ++r) {
                            const double arm = a_m[r] * wh_h;
                            for (int c = 0; c < d_cap; ++c) H_qp[r * d_cap + c] += arm * a_m[c];
                        }
                    }
                }
                if (n_free < d_cap) {
                    for (int i = 0; i < d_cap * d_cap; ++i) H_qp[i] += 0.05 * G_full[i];
                }

                for (int r = 0; r < d_cap; ++r) neg_g[r] = -grad_qp[r];
                if (!solveSPDCholesky(d_cap, H_qp, neg_g, dlam)) {
                    for (int r = 0; r < d_cap; ++r) dlam[r] = neg_g[r] / std::max(1e-6, H_qp[r * d_cap + r]);
                }

                double gd = 0.0;
                for (int r = 0; r < d_cap; ++r) gd += grad_qp[r] * dlam[r];
                if (gd >= 0.0) {
                    gd = 0.0;
                    for (int r = 0; r < d_cap; ++r) { dlam[r] = neg_g[r]; gd += grad_qp[r] * dlam[r]; }
                }

                bool acc = false;
                double alpha = 1.0;
                const int max_qp_ls = (d_cap > 6) ? 28 : 12;
                for (int ls = 0; ls < max_qp_ls; ++ls) {
                    for (int r = 0; r < d_cap; ++r) lam_try[r] = lam_qp[r] + alpha * dlam[r];
                    const double psi_try = evalDual(lam_try, du_try, z_try, g_try);
                    if (psi_try <= psi_curr + 1e-4 * alpha * gd || psi_try < psi_curr) {
                        for (int r = 0; r < d_cap; ++r) { lam_qp[r] = lam_try[r]; grad_qp[r] = g_try[r]; }
                        for (int m = 0; m < M_cap; ++m) { du_qp[m] = du_try[m]; z_qp[m] = z_try[m]; }
                        psi_curr = psi_try;
                        acc = true; break;
                    }
                    alpha *= 0.5;
                }
                if (!acc) break;
            }

            double max_u = 0.0;
            for (int m = 0; m < M_cap; ++m) {
                const double u_lo_m = allow_bilateral_u0 ? 0.005 : cached_minimum_excitations[m];
                alpha_exc[m] = std::clamp(cached_minimum_excitations[m] + du_qp[m], u_lo_m, 1.0);
                max_u = std::max(max_u, alpha_exc[m]);
                if (std::abs(du_qp[m]) > 1e-18) {
                    const double* a_m = A_qp + m * d_cap;
                    for (int r = 0; r < d_cap; ++r) deliv_qp_d[r] += a_m[r] * du_qp[m];
                }
            }
            last_qp_max_u = max_u;
        }

        if (get_enable_premotor_diagnostics() && A_use_diag != nullptr) {
            SimTK::State diag_state = state;
            getModel().realizeVelocity(diag_state);
            std::vector<double> A_true(static_cast<size_t>(M_cap * d_cap), 0.0);
            double a_true_sq = 0.0, a_diff_sq = 0.0;
            double deliv_true[32] = {0.0};
            for (int m = 0; m < M_cap; ++m) {
                const Muscle& mus = muscles.get(active_muscle_indices[m]);
                const double fl = std::clamp(mus.getActiveForceLengthMultiplier(diag_state), 0.10, 1.25);
                const double ca = std::clamp(mus.getCosPennationAngle(diag_state), 0.50, 1.0);
                const double f_t = cached_maximum_isometric_forces[m] * fl * ca;
                const double du_m = alpha_exc[m] - cached_minimum_excitations[m];
                for (int r = 0; r < d_cap; ++r) {
                    const double at = mus.computeMomentArm(diag_state, *const_cast<Coordinate*>(neck_coords[r])) * f_t;
                    const double au = A_use_diag[m * d_cap + r];
                    A_true[m * d_cap + r] = at;
                    a_true_sq += at * at;
                    a_diff_sq += (au - at) * (au - at);
                    deliv_true[r] += at * du_m;
                }
            }
            dbg_last_premotor_a_frob_err = std::sqrt(a_diff_sq) / std::sqrt(std::max(1e-12, a_true_sq));

            double tgt_sq = 0.0, t_err_sq = 0.0;
            for (int r = 0; r < d_cap; ++r) {
                tgt_sq += target_torque_qp[r] * target_torque_qp[r];
                const double de = target_torque_qp[r] - deliv_true[r];
                t_err_sq += de * de;
            }
            dbg_last_premotor_torque_err_rel = std::sqrt(t_err_sq) / std::max(0.05, std::sqrt(tgt_sq));

            if (P_use_premotor != nullptr) {
                double G_true[32 * 32] = {0.0};
                for (int m = 0; m < M_cap; ++m) {
                    const double* am = A_true.data() + m * d_cap;
                    for (int r = 0; r < d_cap; ++r) {
                        const double ar = am[r];
                        for (int c = 0; c < d_cap; ++c) G_true[r * d_cap + c] += ar * am[c];
                    }
                }
                for (int r = 0; r < d_cap; ++r) G_true[r * d_cap + r] += diag_rho_eff;
                double ortho_sq = 0.0;
                for (int i = 0; i < d_cap; ++i) {
                    for (int j = 0; j < d_cap; ++j) {
                        double pg = 0.0;
                        for (int k = 0; k < d_cap; ++k) pg += P_use_premotor[i * d_cap + k] * G_true[k * d_cap + j];
                        const double df = pg - ((i == j) ? 1.0 : 0.0);
                        ortho_sq += df * df;
                    }
                }
                dbg_last_premotor_p_ortho_err = std::sqrt(ortho_sq / static_cast<double>(d_cap));
            } else {
                dbg_last_premotor_p_ortho_err = 0.0;
            }
            dbg_last_premotor_relu_min_rate = (relu_min_r_diag > 1e8) ? 0.0 : relu_min_r_diag;
            dbg_last_premotor_relu_overlap = relu_ov_max_diag;
        }
    }
    if (static_cast<int>(last_alpha_motor_excitations.size()) != M) last_alpha_motor_excitations.resize(static_cast<size_t>(M));
    for (int m = 0; m < M_cap; ++m) last_alpha_motor_excitations[m] = alpha_exc[m];

    // Project delivered d-DOF wrench onto 3D skull wrench via P_comp_d^T (exact dual of compliant chain)
    SimTK::Vec3 deliv_3dof(0.0), tgt_3dof(0.0);
    for (int a = 0; a < 3; ++a) {
        double sd = 0.0, st = 0.0;
        for (int r = 0; r < d_cap; ++r) {
            const double jpr = P_comp_d(r, a);
            sd += jpr * deliv_qp_d[r];
            st += jpr * target_torque_qp[r];
        }
        deliv_3dof[a] = sd;
        tgt_3dof[a]   = st;
    }
    last_qp_torque_deficit      = tgt_3dof - deliv_3dof;
    dbg_last_qp_delivered_3dof  = deliv_3dof;
    dbg_last_vcr_torque         = vcr_arr;
    dbg_last_vol_torque         = vol_arr;
    dbg_last_ccr_torque         = tau_ccr_3;
    dbg_last_buckle_torque      = dbg_bkl_dipole;
    dbg_last_vol_shift_wrench   = f_sh_filt;
    dbg_last_vol_gate           = vol_act_gate;
    rec.voluntary_activity_gate = vol_act_gate;

    port_lam8_ccr_state.tau_ccr_3             = tau_ccr_3;
    port_lam8_ccr_state.spinal_ccr_drive_norm = std::sqrt(ia_drive_norm_sq);
    port_lam7_9_state.s_burst                 = s_burst_sz;
    port_lam7_9_state.deliv_3dof              = deliv_3dof;
    port_lam7_9_state.max_u                   = last_qp_max_u;

    // 8. Sherrington Reciprocal Inhibition, Tier B Pool Sum, & Two-Stage Coordinate-Free Fusimotor Law
    const double recip_gain = get_enable_reciprocal_inhibition()
        ? (1.0 - vol_act_gate * (1.0 - get_K_recip_inhib()))
        : 1.0;

    const bool fus_en  = get_enable_fusimotor();
    // Planned voluntary recruitment lambda_vol for smooth fusimotor inversion (only nonzero when vol_act_gate > 0)
    double lambda_vol[32] = {0.0};
    if (fus_en && vol_act_gate > 1e-12 && d_cap > 0 && M_cap > 0) {
        double vol_d[32] = {0.0};
        for (int r = 0; r < d_cap; ++r) {
            vol_d[r] = J_omega_d(0, r) * vol_arr[0] + J_omega_d(1, r) * vol_arr[1] + J_omega_d(2, r) * vol_arr[2]
                     + (r < static_cast<int>(vol_null_arr.size()) ? vol_null_arr[r] : 0.0);
        }
        if (alloc_mode != 0 && P_use_premotor != nullptr) {
            for (int r = 0; r < d_cap; ++r) {
                double lv = 0.0;
                for (int c = 0; c < d_cap; ++c) lv += P_use_premotor[r * d_cap + c] * vol_d[c];
                lambda_vol[r] = lv;
            }
        } else {
            double G_vol[32 * 32] = {0.0};
            for (int m = 0; m < M_cap; ++m) {
                const double fm = cached_maximum_isometric_forces[m];
                const int mb = m * d;
                for (int r = 0; r < d_cap; ++r) {
                    const double jr = j_curr_p[mb + r] * fm;
                    for (int c = 0; c < d_cap; ++c) G_vol[r * d_cap + c] += jr * (j_curr_p[mb + c] * fm);
                }
            }
            for (int r = 0; r < d_cap; ++r) G_vol[r * d_cap + r] += 1e-3;
            if (!solveSPDCholesky(d_cap, G_vol, vol_d, lambda_vol)) {
                for (int r = 0; r < d_cap; ++r) lambda_vol[r] = vol_d[r] / std::max(1e-3, G_vol[r * d_cap + r]);
            }
        }
    }

    const double k_gd  = fus_en ? std::clamp(get_K_gamma_dyn(),  0.0, 1.0) : 0.0;
    const double k_gs  = fus_en ? std::clamp(get_K_gamma_stat(), 0.0, 1.0) : 0.0;
    const bool gto_on  = get_enable_gto_reflex();
    const bool ren_on  = get_enable_renshaw();
    const bool lig_on  = get_enable_ligament_reflex();
    const double k_gto = gto_on ? (s_spinal_ctrl * std::max(0.0, get_K_gto_ib()) * (1.0 - std::clamp(get_K_gto_vol_suppress(), 0.0, 1.0) * vol_act_gate)) : 0.0;
    // Physiological descending corticospinal inhibition of Renshaw recurrent inhibition during strong voluntary effort
    // (Hultborn & Pierrot-Deseilligny 1979; Katz & Pierrot-Deseilligny 1999); identically 1.0 when urgency == 0.
    const double k_ren = ren_on ? (s_spinal_ctrl * std::max(0.0, get_K_renshaw()) * (is_v2_ctrl ? (1.0 - 0.85 * vol_act_gate) : 1.0)) : 0.0;
    const double k_lig = lig_on ? (s_spinal_ctrl * std::max(0.0, get_K_lig_protective())) : 0.0;

    double lig_st[4] = {0.0};
    if (lig_on) {
        for (int r = 0; r < 4; ++r) {
            lig_st[r] = std::max(0.0, state_variable_lig_reflex[r]->getValue(state));
            if (use_snoise) applyLigamentNoise(lig_st[r], r, M, get_enable_gto_reflex(), noise_time, s_scale);
        }
    }

    constexpr double K_SR_sp = 10.4649, K_PR_sp = 0.15, L_0SR_sp = 0.04, L_0PR_sp = 0.76, R_sp = 0.46;
    constexpr double a_pow_sp = 0.3, C_L_sp = 1.0, C_S_sp = 0.42;
    constexpr double beta_0_b2_sp = 0.0822, beta_2_b2_sp = -0.046, Gamma_2_b2_sp = 0.0636;
    constexpr double tau_s_sp = 0.205, freq_b2_sp = 60.0, freq_b1_sp = 60.0, sigma_v_sp = 0.50;

    rec.spinal_motor_excitations.resize(static_cast<size_t>(M));
    rec.spinal_alpha_excitations.resize(static_cast<size_t>(M));
    rec.spinal_gamma_dyn_commands.resize(static_cast<size_t>(M));
    rec.spinal_gamma_stat_commands.resize(static_cast<size_t>(M));
    rec.expected_normalized_fiber_lengths.resize(static_cast<size_t>(M));
    rec.expected_normalized_fiber_velocities.resize(static_cast<size_t>(M));
    rec.planned_voluntary_alpha.resize(static_cast<size_t>(M));

    const double tau_5b_comp = tau_7b_gamma;
    const bool ccr_sp_active = get_enable_ccr() && get_enable_ccr_spinal();
    const bool use_mode3_alpha_fb = (alloc_mode == 3 && d_cap > 0 && M_cap > 0
        && static_cast<int>(cached_A0_premotor.size()) >= M_cap * d_cap
        && static_cast<int>(cached_P0_premotor.size()) >= d_cap * d_cap);
    const double rho_pre_mode3 = 1e-3 * (1.0 + 2.0 * w_exact);
    double deliv_alpha_d[32] = {0.0};
    const bool use_sz_lead = get_enable_size_principle_recruitment();

    for (int mi = 0; mi < M_cap; ++mi) {
        const double tau_5a_comp = (tau_7a_alpha + tau_emd_s) + (use_sz_lead ? cached_tau_act[mi] : 0.0100);
        const double u_min = cached_minimum_excitations[mi];
        const double u_qp  = alpha_exc[mi];
        const int bl = NUM_FIXED_LEAD_SLOTS + 5 * mi;

        double ccr_inh = 0.0;
        if (ccr_sp_active) {
            double inh_f = 1.0;
            const double u_tr = u_min + 0.05;
            if (u_qp <= u_min) inh_f = recip_gain;
            else if (u_qp < u_tr) {
                const double tf = (u_qp - u_min) / (u_tr - u_min);
                inh_f = recip_gain + (tf * tf * (3.0 - 2.0 * tf)) * (1.0 - recip_gain);
            }
            ccr_inh = std::max(0.0, inh_f * rec.spinal_ccr_drive[mi]);
        }

        const double u_ib  = gto_on ? (k_gto * std::max(0.0, state_variable_gto_ib[mi]->getValue(state)))  : 0.0;
        const double u_ren = ren_on ? (k_ren * std::max(0.0, state_variable_renshaw[mi]->getValue(state))) : 0.0;
        double u_lig = 0.0;
        if (lig_on && lig_to_muscle_weights.nrow() == M) {
            for (int r = 0; r < 4; ++r) u_lig += lig_to_muscle_weights(mi, r) * lig_st[r];
            u_lig *= k_lig;
        }

        const double u_lo_m = allow_bilateral_u0 ? 0.005 : u_min;
        if (get_use_tonic_nullspace_posture()) ccr_inh *= (1.0 - ((d_cap > 6) ? 0.95 : 0.85) * vol_world_gate);
        const double a_tilde = std::clamp(u_qp + ccr_inh + u_lig - u_ib - u_ren, u_lo_m, 1.0);
        const double a0_fb = (mi < static_cast<int>(baseline_muscle_activations.size())) ? baseline_muscle_activations[mi] : u_min;
        const double a_hat_fb = std::clamp(a0_fb + (state_variable_eff_act[mi] ? state_variable_eff_act[mi]->getValue(state) : 0.0), 0.001, 1.0);
        if (use_mode3_alpha_fb) {
            const double du_fb = 0.70 * (a_tilde - u_min) + 0.30 * (a_hat_fb - a0_fb);
            if (std::abs(du_fb) > 1e-18) {
                const double* a0_m = cached_A0_premotor.data() + mi * d_cap;
                for (int r = 0; r < d_cap; ++r) deliv_alpha_d[r] += a0_m[r] * du_fb;
            }
        }
        const double k_af = std::clamp(get_k_act_feedback(), 0.0, 2.0);
        double exc_raw = a_tilde;
        if (k_af > 1e-8) {
            exc_raw = std::clamp(a_tilde + k_af * (a_tilde - a_hat_fb), u_lo_m, 1.0);
        }
        const double exc_7a  = std::clamp(evalProperLead(bl + 0, exc_raw, tau_5a_comp, state, tau_lead_eff, alpha_motor), u_lo_m, 1.0);
        rec.spinal_motor_excitations[mi] = exc_7a;
        rec.spinal_alpha_excitations[mi] = u_qp;

        double du_vol = 0.0;
        const int mb = mi * d;
        if (fus_en && vol_act_gate > 1e-12) {
            const double fm = cached_maximum_isometric_forces[mi];
            for (int k = 0; k < d_cap; ++k) du_vol += (j_curr_p[mb + k] * fm) * lambda_vol[k];
        }
        const double u_plan = fus_en ? std::clamp(u_min + vol_act_gate * std::max(0.0, du_vol), u_min, 1.0) : u_min;
        last_voluntary_alpha_excitations[mi] = u_plan;
        rec.planned_voluntary_alpha[mi] = u_plan;

        const double u_plan_7b = fus_en ? std::clamp(evalProperLead(bl + 1, u_plan, tau_5b_comp, state, tau_lead_eff, alpha_motor), u_min, 1.0) : u_min;
        const double L0_eq = baseline_normalized_fiber_lengths[mi];
        const double eff_sc = std::max(1e-4, cached_optimal_fiber_lengths[mi] * cached_cosine_pennation_angles[mi]);

        double r_dot_q = 0.0, r_dot_qd = 0.0;
        for (int k = 0; k < d_cap; ++k) {
            const double jkm = j_curr_p[mb + k];
            r_dot_q  += jkm * q_plan_d[k];
            r_dot_qd += jkm * qd_plan_d[k];
        }
        const double dL_kin = -r_dot_q / eff_sc;
        const double dL_ten = -(0.049 * cached_tendon_slack_lengths[mi] * std::max(0.0, u_plan - u_min)) / eff_sc;
        const double L_hat  = fus_en ? std::clamp(L0_eq + dL_kin + dL_ten, 0.2, 2.5) : L0_eq;
        const double Lp_hat = fus_en ? std::clamp(-r_dot_qd / eff_sc, -20.0, 20.0) : 0.0;

        const double L_hat_7b  = fus_en ? std::clamp(evalProperLead(bl + 2, L_hat,  tau_5b_comp, state, tau_lead_eff, alpha_motor), 0.2, 2.5)   : L0_eq;
        const double Lp_hat_7b = fus_en ? std::clamp(evalProperLead(bl + 3, Lp_hat, tau_5b_comp, state, tau_lead_eff, alpha_motor), -20.0, 20.0) : 0.0;

        const double gs_base = 100.0 * k_gs * u_plan_7b;
        const double fs_base = (gs_base * gs_base) / (gs_base * gs_base + 3600.0);
        const double T_base  = (K_SR_sp / (K_SR_sp + K_PR_sp)) * (K_PR_sp * (L0_eq - L_0SR_sp - L_0PR_sp) + Gamma_2_b2_sp * fs_base);

        const double C_2   = (Lp_hat_7b >= 0.0) ? C_L_sp : C_S_sp;
        const double phi_v = Lp_hat_7b * std::pow(std::sqrt(Lp_hat_7b * Lp_hat_7b + 1e-4), a_pow_sp - 1.0);
        const double len_t = std::max(0.0, L_hat_7b - L_0SR_sp - (T_base / K_SR_sp) - R_sp);
        const double v_b2  = C_2 * len_t * phi_v;
        const double num_s = T_base - K_PR_sp * (L_hat_7b - L_0SR_sp - (T_base / K_SR_sp) - L_0PR_sp) - beta_0_b2_sp * v_b2;
        const double den_s = std::max(0.015, Gamma_2_b2_sp + beta_2_b2_sp * v_b2);
        const double fs_st = std::clamp(num_s / den_s, 0.0, 0.99);
        const double dfs   = std::clamp((-K_PR_sp * Lp_hat_7b) / den_s, -2.0, 2.0);
        const double u_s   = std::clamp(fs_st + tau_s_sp * dfs, 0.0, 0.99);
        const double gs_cmd = std::clamp(freq_b2_sp * std::sqrt(u_s / std::max(1e-6, 1.0 - u_s)), 0.0, 100.0);

        const double gd_tsk = 100.0 * k_gd * (0.25 + 0.75 * u_plan_7b);
        const double fd_tsk = (gd_tsk * gd_tsk) / (gd_tsk * gd_tsk + 3600.0);
        const double v_str  = std::max(0.0, Lp_hat_7b);
        const double fd_st  = std::clamp(fd_tsk * std::exp(-(v_str * v_str) / (2.0 * sigma_v_sp * sigma_v_sp)), 0.0, 0.99);
        const double gd_cmd = std::clamp(freq_b1_sp * std::sqrt(fd_st / std::max(1e-6, 1.0 - fd_st)), 0.0, 100.0);

        rec.spinal_gamma_dyn_commands[mi]            = gd_cmd;
        rec.spinal_gamma_stat_commands[mi]           = gs_cmd;
        rec.expected_normalized_fiber_lengths[mi]    = L_hat_7b;
        rec.expected_normalized_fiber_velocities[mi] = Lp_hat_7b;
    }

    if (use_mode3_alpha_fb) {
        double res_alpha_d[32] = {0.0};
        for (int r = 0; r < d_cap; ++r) {
            res_alpha_d[r] = target_torque_qp[r] - deliv_alpha_d[r] - rho_pre_mode3 * premotor_lam_tot[r];
        }
        for (int r = 0; r < d_cap; ++r) {
            double e = 0.0;
            for (int c = 0; c < d_cap; ++c) e += cached_P0_premotor[r * d_cap + c] * res_alpha_d[c];
            premotor_err_curr[r] = e;
        }
    }

    if (!lead_u0_initialized) {
        lead_u0_initialized = true;
    }

    const double tau_7a_total = tau_7a_alpha + tau_emd_s;
    const double max_phys_delay = std::max({
        tau_7a_total, tau_7b_gamma, tau_4b_thal, tau_1c_cst, tau_1a_tilt, tau_1b_can,
        tau_5_mvst, tau_ia_del, tau_ii_del, tau_3b_cun, tau_2b_cb, tau_2a_vn, 0.0150
    });
    const bool extended_delays = (max_phys_delay > 0.0151 || tau_emd_s > 1e-6);
    const double hist_keep_s   = extended_delays ? std::max(0.080, max_phys_delay + 0.030) : 0.025;
    const size_t hist_pool_cap = extended_delays ? 192u : 64u;

    while (!history.empty() && history.back().first >= t_sim) {
        if (history_pool.size() < hist_pool_cap) history_pool.push_back(std::move(history.back().second));
        history.pop_back();
    }
    history.emplace_back(t_sim, std::move(rec));
    while (!history.empty() && history.front().first < t_sim - hist_keep_s) {
        if (history_pool.size() < hist_pool_cap) history_pool.push_back(std::move(history.front().second));
        history.pop_front();
    }

    // 9. Ventral Root Efferent Delivery (A-alpha & A-gamma)
    double del_mot_buf[160] = {0.0}, del_gd_buf[160] = {0.0}, del_gs_buf[160] = {0.0};
    const bool has_7a = sampleDelayedVector(t_sim, tau_7a_total, &HistoryRecord::spinal_motor_excitations, del_mot_buf, M_cap);
    const bool has_7b =
        sampleDelayedVector(t_sim, tau_7b_gamma, &HistoryRecord::spinal_gamma_dyn_commands,  del_gd_buf, M_cap) &&
        sampleDelayedVector(t_sim, tau_7b_gamma, &HistoryRecord::spinal_gamma_stat_commands, del_gs_buf, M_cap);

    for (int mi = 0; mi < M_cap; ++mi) {
        const Muscle& mus = muscles.get(active_muscle_indices[mi]);
        double exc = has_7a ? del_mot_buf[mi] : alpha_exc[mi];
        const double u_lo_ctrl = allow_bilateral_u0 ? 0.005 : cached_minimum_excitations[mi];
        exc = std::clamp(exc, u_lo_ctrl, 1.0);
        if (use_mnoise) applyMotorNoise(exc, mi, M, t_sim, m_scale);

        const int nc = mus.numControls();
        if (scratch_m_ctrl.size() != nc) scratch_m_ctrl.resize(nc);
        scratch_m_ctrl[0] = exc;
        if (nc >= 3) {
            scratch_m_ctrl[1] = has_7b ? del_gd_buf[mi] : (100.0 * k_gd * (0.25 + 0.75 * last_voluntary_alpha_excitations[mi]));
            scratch_m_ctrl[2] = has_7b ? del_gs_buf[mi] : (100.0 * k_gs * last_voluntary_alpha_excitations[mi]);
        }
        mus.addInControls(scratch_m_ctrl, controls);
    }
    for (int mi_inact : inactive_muscle_indices) {
        const Muscle& mus = muscles.get(mi_inact);
        const double u_inact = mus.hasProperty("default_activation")
            ? std::clamp(Property<double>::getAs(mus.getPropertyByName("default_activation")).getValue(), 0.005, 0.50)
            : 0.025;
        const int nc = mus.numControls();
        if (scratch_m_ctrl.size() != nc) scratch_m_ctrl.resize(nc);
        scratch_m_ctrl[0] = u_inact;
        if (nc >= 3) {
            scratch_m_ctrl[1] = 100.0 * k_gd * (0.25 + 0.75 * u_inact);
            scratch_m_ctrl[2] = 100.0 * k_gs * u_inact;
        }
        mus.addInControls(scratch_m_ctrl, controls);
    }
}

namespace {
inline void clampNeckAdaptMatrixFrob(double M[3][3], double max_norm) {
    double sq = 0.0;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            sq += M[i][j] * M[i][j];
    const double nrm = std::sqrt(sq);
    if (nrm > max_norm && nrm > 1e-12) {
        const double sc = max_norm / nrm;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                M[i][j] *= sc;
    }
}

inline void projectNeckAdaptMatrixBound(const double W[3][3], double dW[3][3], double w_lim) {
    double sq = 0.0, dot = 0.0;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            sq  += W[i][j] * W[i][j];
            dot += W[i][j] * dW[i][j];
        }
    if (sq >= w_lim * w_lim && dot > 0.0 && sq > 1e-12) {
        const double scale = dot / sq;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                dW[i][j] -= scale * W[i][j];
    }
}
} // namespace

void HeadNeckNeuralController::evaluateNeckCerebellarAdaptation(
    const SimTK::State& state,
    const SimTK::Vec3& xi_err_T,
    const SimTK::Vec3& om_err_T,
    const SimTK::Vec3& ccr_pos_err,
    const SimTK::Vec3& ccr_vel_err,
    const SimTK::Vec3& u_up_T,
    double s_supra,
    NeckCbAdaptSnapshot& out_snap) const
{
    out_snap = NeckCbAdaptSnapshot{};
    if (!get_enable_cerebellar_adaptation() || !cb_adapt_states_allocated || !sv_cb_grc[0][0][0] || !sv_cb_w_pc[0][0][0][0]) return;

    out_snap.cf_err_T = xi_err_T + 0.06 * om_err_T;

    const double g_scale = std::max(0.5, (tensor_Kg3(0, 0) + tensor_Kg3(1, 1) + tensor_Kg3(2, 2)) / 9.0);
    const SimTK::Vec3 u_in[3] = {
        (tensor_Kg3 + 0.5 * tensor_Kdisc3) * xi_err_T + (0.25 * tensor_Gmu3) * om_err_T,
        (tensor_Kdisc3 + 0.35 * tensor_Gmu3) * ccr_pos_err + (0.08 * tensor_Gmu3) * ccr_vel_err,
        g_scale * u_up_T
    };

    static constexpr double kTauGrc[3] = {0.020, 0.075, 0.220};
    const double tau_p    = std::max(0.008, 0.5 * std::max(0.0, get_tau_adapt_eligibility()));
    const double tau_c    = std::max(0.5, get_tau_adapt_cortex());
    const double tau_cons = std::max(1.0, get_tau_adapt_consolidation());
    const double w_lim    = std::max(0.05, get_adapt_weight_limit());
    const double k_teach  = std::max(0.0, get_adapt_teaching_gain());
    const double plast    = get_enable_cerebellar_plasticity() ? 1.0 : 0.0;
    const double cons     = get_enable_brainstem_consolidation() ? 1.0 : 0.0;
    const double out_g    = get_enable_cerebellar_output() ? 1.0 : 0.0;

    for (int s = 0; s < 3; ++s) {
        double grc[3][3] = {{0.0}}, el1[3][3] = {{0.0}}, el2[3][3] = {{0.0}}, b[3][3] = {{0.0}};
        double w_pc[3][3][3] = {{{0.0}}}, w_bs[3][3][3] = {{{0.0}}};
        double el2_sq_s = 0.0;
        for (int k = 0; k < 3; ++k) {
            for (int j = 0; j < 3; ++j) {
                grc[k][j] = sv_cb_grc[s][k][j]->getValue(state);
                el1[k][j] = sv_cb_el1[s][k][j]->getValue(state);
                el2[k][j] = sv_cb_el2[s][k][j]->getValue(state);
                el2_sq_s += el2[k][j] * el2[k][j];
                for (int i = 0; i < 3; ++i) {
                    w_pc[k][i][j] = sv_cb_w_pc[s][k][i][j]->getValue(state);
                    w_bs[k][i][j] = sv_cb_w_bs[s][k][i][j]->getValue(state);
                }
            }
        }
        for (int j = 0; j < 3; ++j) {
            b[0][j] = grc[0][j];
            b[1][j] = grc[0][j] - grc[1][j];
            b[2][j] = grc[1][j] - grc[2][j];
            for (int k = 0; k < 3; ++k) {
                out_snap.d_grc[s][k][j] = (u_in[s][j] - grc[k][j]) / kTauGrc[k];
                out_snap.d_el1[s][k][j] = (b[k][j] - el1[k][j]) / tau_p;
                out_snap.d_el2[s][k][j] = (el1[k][j] - el2[k][j]) / tau_p;
            }
        }
        const double denom = 0.25 + el2_sq_s;
        for (int k = 0; k < 3; ++k) {
            double R[3][3] = {{0.0}};
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j)
                    R[i][j] = k_teach * (4.0 * out_snap.cf_err_T[i] * el2[k][j]) / denom;
            clampNeckAdaptMatrixFrob(R, 6.0);

            double dW_pc[3][3] = {{0.0}}, dW_bs[3][3] = {{0.0}};
            for (int i = 0; i < 3; ++i) {
                for (int j = 0; j < 3; ++j) {
                    dW_pc[i][j] = (plast / tau_c) * R[i][j] - (cons / tau_cons) * w_pc[k][i][j];
                    dW_bs[i][j] = (cons / tau_cons) * w_pc[k][i][j];
                }
            }
            projectNeckAdaptMatrixBound(w_pc[k], dW_pc, w_lim);
            projectNeckAdaptMatrixBound(w_bs[k], dW_bs, w_lim);
            for (int i = 0; i < 3; ++i) {
                for (int j = 0; j < 3; ++j) {
                    out_snap.d_w_pc[s][k][i][j] = dW_pc[i][j];
                    out_snap.d_w_bs[s][k][i][j] = dW_bs[i][j];
                    out_snap.pc_out_T[i] += -s_supra * out_g * w_pc[k][i][j] * b[k][j];
                    out_snap.bs_out_T[i] += -s_supra * w_bs[k][i][j] * b[k][j];
                }
            }
        }
    }
    out_snap.total_out_T = out_snap.pc_out_T + out_snap.bs_out_T;
}

double HeadNeckNeuralController::getCbAdaptWPcNorm(const SimTK::State& state) const {
    if (!isEnabled() || !get_enable_cerebellar_adaptation() || !cb_adapt_states_allocated || !sv_cb_w_pc[0][0][0][0]) {
        return 0.0;
    }
    double sq = 0.0;
    for (int s = 0; s < 3; ++s)
        for (int k = 0; k < 3; ++k)
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j) {
                    const double w = sv_cb_w_pc[s][k][i][j]->getValue(state);
                    sq += w * w;
                }
    return std::sqrt(sq);
}

double HeadNeckNeuralController::getCbAdaptWBsNorm(const SimTK::State& state) const {
    if (!isEnabled() || !get_enable_cerebellar_adaptation() || !cb_adapt_states_allocated || !sv_cb_w_bs[0][0][0][0]) {
        return 0.0;
    }
    double sq = 0.0;
    for (int s = 0; s < 3; ++s)
        for (int k = 0; k < 3; ++k)
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j) {
                    const double w = sv_cb_w_bs[s][k][i][j]->getValue(state);
                    sq += w * w;
                }
    return std::sqrt(sq);
}

SimTK::Vec3 HeadNeckNeuralController::getCbAdaptPcOut(const SimTK::State& state) const {
    if (!isEnabled() || !get_enable_cerebellar_adaptation() || !get_enable_cerebellar_output()
        || !cb_adapt_states_allocated || !sv_cb_grc[0][0][0] || !sv_cb_w_pc[0][0][0][0]) {
        return SimTK::Vec3(0.0);
    }
    const double s_sup = computeSupraspinalAlertness(get_urgency());
    SimTK::Vec3 out(0.0);
    for (int s = 0; s < 3; ++s) {
        double b[3][3] = {{0.0}};
        for (int j = 0; j < 3; ++j) {
            const double g0 = sv_cb_grc[s][0][j]->getValue(state);
            const double g1 = sv_cb_grc[s][1][j]->getValue(state);
            const double g2 = sv_cb_grc[s][2][j]->getValue(state);
            b[0][j] = g0;
            b[1][j] = g0 - g1;
            b[2][j] = g1 - g2;
        }
        for (int k = 0; k < 3; ++k)
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j)
                    out[i] += -s_sup * sv_cb_w_pc[s][k][i][j]->getValue(state) * b[k][j];
    }
    return out;
}

SimTK::Vec3 HeadNeckNeuralController::getCbAdaptBsOut(const SimTK::State& state) const {
    if (!isEnabled() || !get_enable_cerebellar_adaptation()
        || !cb_adapt_states_allocated || !sv_cb_grc[0][0][0] || !sv_cb_w_bs[0][0][0][0]) {
        return SimTK::Vec3(0.0);
    }
    const double s_sup = computeSupraspinalAlertness(get_urgency());
    SimTK::Vec3 out(0.0);
    for (int s = 0; s < 3; ++s) {
        double b[3][3] = {{0.0}};
        for (int j = 0; j < 3; ++j) {
            const double g0 = sv_cb_grc[s][0][j]->getValue(state);
            const double g1 = sv_cb_grc[s][1][j]->getValue(state);
            const double g2 = sv_cb_grc[s][2][j]->getValue(state);
            b[0][j] = g0;
            b[1][j] = g0 - g1;
            b[2][j] = g1 - g2;
        }
        for (int k = 0; k < 3; ++k)
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j)
                    out[i] += -s_sup * sv_cb_w_bs[s][k][i][j]->getValue(state) * b[k][j];
    }
    return out;
}

SimTK::Vec3 HeadNeckNeuralController::getCbAdaptTotalOut(const SimTK::State& state) const {
    return getCbAdaptPcOut(state) + getCbAdaptBsOut(state);
}

SimTK::Vec3 HeadNeckNeuralController::getCbAdaptCfErr(const SimTK::State&) const {
    return (isEnabled() && get_enable_cerebellar_adaptation()) ? cb_adapt_last_cf_err : SimTK::Vec3(0.0);
}
