#include "FixationController.h"
#include <OpenSim/OpenSim.h>
#include <algorithm>
#include <cmath>
#include <iostream>

using namespace OpenSim;

namespace {

inline double smoothstep01(double x) {
    const double u = std::clamp(x, 0.0, 1.0);
    return u * u * (3.0 - 2.0 * u);
}

inline SimTK::Mat33 skewMat(const SimTK::Vec3& v) {
    return SimTK::Mat33(
         0.0,  -v[2],  v[1],
         v[2],  0.0,  -v[0],
        -v[1],  v[0],  0.0);
}

inline SimTK::Mat33 expSO3(const SimTK::Vec3& xi) {
    const double th2 = xi.normSqr();
    const SimTK::Mat33 K = skewMat(xi);
    if (th2 < 1e-10) {
        return SimTK::Mat33(1.0) + (1.0 - th2 / 6.0) * K + (0.5 - th2 / 24.0) * (K * K);
    }
    const double th = std::sqrt(th2);
    return SimTK::Mat33(1.0) + (std::sin(th) / th) * K + ((1.0 - std::cos(th)) / th2) * (K * K);
}

inline SimTK::Vec3 logSO3(const SimTK::Mat33& R) {
    const double tr = R(0, 0) + R(1, 1) + R(2, 2);
    const double cos_th = std::clamp(0.5 * (tr - 1.0), -1.0, 1.0);
    const SimTK::Vec3 vee(R(2, 1) - R(1, 2), R(0, 2) - R(2, 0), R(1, 0) - R(0, 1));
    if (cos_th > 0.999999) {
        return 0.5 * (1.0 + (1.0 - cos_th) / 3.0) * vee;
    }
    const double th = std::acos(cos_th);
    const double sin_th = std::sin(th);
    if (std::abs(sin_th) > 1e-5) {
        return (0.5 * th / sin_th) * vee;
    }
    SimTK::Vec3 axis(
        std::sqrt(std::max(0.0, 0.5 * (R(0, 0) + 1.0))),
        std::sqrt(std::max(0.0, 0.5 * (R(1, 1) + 1.0))),
        std::sqrt(std::max(0.0, 0.5 * (R(2, 2) + 1.0))));
    if (vee[0] < 0.0) axis[0] = -axis[0];
    if (vee[1] < 0.0) axis[1] = -axis[1];
    if (vee[2] < 0.0) axis[2] = -axis[2];
    if (axis.normSqr() > 1e-12) axis = axis.normalize();
    return th * axis;
}

// Maps Lie-algebra derivative xi_dot to right-trivialized spatial angular velocity omega = dexp_xi(xi_dot)
// Automatically enforces Tweed & Vilis (1987) non-commutative half-angle Listing velocity kinematics!
inline SimTK::Vec3 dexpSO3(const SimTK::Vec3& xi, const SimTK::Vec3& xi_dot) {
    const double th2 = xi.normSqr();
    const SimTK::Vec3 crs = xi % xi_dot;
    const SimTK::Vec3 crs2 = xi % crs;
    if (th2 < 1e-8) {
        return xi_dot + (0.5 - th2 / 24.0) * crs + (1.0 / 6.0 - th2 / 120.0) * crs2;
    }
    const double th = std::sqrt(th2);
    const double c1 = (1.0 - std::cos(th)) / th2;
    const double c2 = (th - std::sin(th)) / (th2 * th);
    return xi_dot + c1 * crs + c2 * crs2;
}

// Inverse differential dexp_xi^-1(omega): maps spatial angular velocity omega to xi_dot
inline SimTK::Vec3 dexpInvSO3(const SimTK::Vec3& xi, const SimTK::Vec3& omega) {
    const double th2 = xi.normSqr();
    const SimTK::Vec3 crs = xi % omega;
    const SimTK::Vec3 crs2 = xi % crs;
    if (th2 < 1e-8) {
        return omega - 0.5 * crs + (1.0 / 12.0 + th2 / 720.0) * crs2;
    }
    const double th = std::sqrt(th2);
    const double half_cot = 0.5 * th * (1.0 + std::cos(th)) / std::max(1e-12, std::sin(th));
    const double alpha = (1.0 - half_cot) / th2;
    return omega - 0.5 * crs + alpha * crs2;
}

// Geodesic S^2 rotation vector carrying unit ray a -> unit ray b with zero torsion about a x b
inline SimTK::Vec3 geodesicRayRotation(const SimTK::Vec3& a_in, const SimTK::Vec3& b_in) {
    if (a_in.normSqr() < 1e-16 || b_in.normSqr() < 1e-16) return SimTK::Vec3(0.0);
    const SimTK::Vec3 a = a_in.normalize();
    const SimTK::Vec3 b = b_in.normalize();
    const SimTK::Vec3 crs = a % b;
    const double cn = crs.norm();
    const double dp = std::clamp(~a * b, -1.0, 1.0);
    if (cn < 1e-10) {
        if (dp >= 0.0) return crs;
        // 180-deg antipodal fallback: pick deterministic orthogonal axis
        SimTK::Vec3 orth = (std::abs(a[0]) < 0.9) ? (a % SimTK::Vec3(1.0, 0.0, 0.0)) : (a % SimTK::Vec3(0.0, 1.0, 0.0));
        return SimTK::Pi * orth.normalize();
    }
    const double th = std::atan2(cn, dp);
    return (th / cn) * crs;
}

// Exact scale-invariant 3x3 matrix inverse on stack with safe Tikhonov regularization
inline SimTK::Mat33 invert3x3Safe(const SimTK::Mat33& M, double reg = 1e-12) {
    SimTK::Mat33 A = M;
    A(0, 0) += reg; A(1, 1) += reg; A(2, 2) += reg;
    const double scale = std::max({1e-15, std::abs(A(0, 0)), std::abs(A(1, 1)), std::abs(A(2, 2))});
    const SimTK::Mat33 S = (1.0 / scale) * A;
    const double c00 = S(1, 1) * S(2, 2) - S(1, 2) * S(2, 1);
    const double c01 = S(1, 2) * S(2, 0) - S(1, 0) * S(2, 2);
    const double c02 = S(1, 0) * S(2, 1) - S(1, 1) * S(2, 0);
    const double det = S(0, 0) * c00 + S(0, 1) * c01 + S(0, 2) * c02;
    if (std::abs(det) < 1e-18) return (1.0 / scale) * SimTK::Mat33(1.0);
    const double inv_det = 1.0 / (det * scale);
    return SimTK::Mat33(
        c00 * inv_det,
        (S(0, 2) * S(2, 1) - S(0, 1) * S(2, 2)) * inv_det,
        (S(0, 1) * S(1, 2) - S(0, 2) * S(1, 1)) * inv_det,
        c01 * inv_det,
        (S(0, 0) * S(2, 2) - S(0, 2) * S(2, 0)) * inv_det,
        (S(0, 2) * S(1, 0) - S(0, 0) * S(1, 2)) * inv_det,
        c02 * inv_det,
        (S(0, 1) * S(2, 0) - S(0, 0) * S(2, 1)) * inv_det,
        (S(0, 0) * S(1, 1) - S(0, 1) * S(1, 0)) * inv_det);
}

// Smooth C^infinity positive part softplus(x, beta) = log(1 + exp(beta*x))/beta - log(2)/beta?
// Here we use exact non-negative softplus: (1/beta) * log(1 + exp(beta * x)) -> 0 as x -> -inf, x as x -> +inf
inline double softplusPos(double x, double beta = 25.0) {
    const double bx = beta * x;
    if (bx > 30.0) return x;
    if (bx < -30.0) return 0.0;
    return std::log1p(std::exp(bx)) / beta;
}

// Causal equilibrium-anchored fractional biproper lead compensator:
//   C_lead(s) = (1 + (tau_p + alpha_lead * tau_d) * s) / (1 + tau_p * s)
// Zero input differentiation; state x_tilde tracks (u - u0) at pole tau_p.
inline double evalFractionalLeadScalar(
    double u,
    double u0,
    double x_tilde,
    double tau_d,
    double tau_pole_base,
    double alpha_lead,
    double& out_tau_p)
{
    const double td = std::max(0.0, tau_d);
    const double al = std::clamp(alpha_lead, 0.0, 0.60);
    out_tau_p = std::clamp(std::max(tau_pole_base, 0.50 * td), 0.0020, 0.1000);
    const double d_lead = (out_tau_p + al * td) / out_tau_p;
    const double du = u - u0;
    return u0 + d_lead * du + (1.0 - d_lead) * x_tilde;
}

} // namespace

FixationController::FixationController() : Controller() {
    constructProperties();
}

void FixationController::constructProperties() {
    constructProperty_target_location(SimTK::Vec3(2.0, 0.5, 0.0));
    constructProperty_target_velocity_world(SimTK::Vec3(0.0));
    constructProperty_target_is_head_relative_offset(false);
    constructProperty_eyes_open(true);
    constructProperty_enable_visual_horizon(true);
    constructProperty_visual_scene_omega_world(SimTK::Vec3(0.0));
    constructProperty_visual_scene_vel_world(SimTK::Vec3(0.0));

    constructProperty_K_avor(0.98);
    constructProperty_avor_torsion_gain(0.65);
    constructProperty_K_tvor(0.95);
    constructProperty_K_cor(0.08);
    constructProperty_K_pursuit(0.92);
    constructProperty_K_foveal_pos(8.5);
    constructProperty_saccade_vmax(9.6);
    constructProperty_saccade_theta0(0.14);
    constructProperty_saccade_deadzone_rad(0.010);
    constructProperty_K_vergence(6.5);
    constructProperty_listing_L2_vergence_tilt(0.25);
    constructProperty_K_listing_plane(14.0);

    constructProperty_tau_retinal_filter(0.010);
    constructProperty_tau_visual_delay(0.060);
    constructProperty_tau_saccade_extra_delay(0.055);
    constructProperty_tau_avor_delay(0.0035);
    constructProperty_tau_tvor_delay(0.0065);
    constructProperty_tau_cor_delay(0.0110);
    constructProperty_tau_eom_prop_delay(0.0040);
    constructProperty_tau_eom_motor_delay(0.0020);
    constructProperty_tau_eom_emd(0.0025);
    constructProperty_tau_eom_gamma_delay(0.0035);
    constructProperty_tau_ocular_lead_pole(0.010);
    constructProperty_alpha_lead_avor(0.14);
    constructProperty_alpha_lead_tvor(0.12);
    constructProperty_alpha_lead_eom_motor(0.12);
    constructProperty_tau_neural_integrator(22.0);
    constructProperty_tau_slide(0.045);
    constructProperty_K_ocular_pulse(0.80);
    constructProperty_K_ocular_slide(0.40);
    constructProperty_prior_fixation_distance(1.5);
    constructProperty_tau_depth_est(0.080);
    constructProperty_w_parallax_depth(1.5);

    constructProperty_eom_tonus_excitation(0.06);
    constructProperty_tau_motoneuron_ode(0.002);
    constructProperty_k_eom_act_lead(0.010);
    constructProperty_K_eom_gamma(0.45);
    constructProperty_w_eom_spindle_obs(1.5);
    constructProperty_enable_eom_fusimotor(true);
    constructProperty_enable_saccades(true);
    constructProperty_enable_avor_pvp_gating(true);
    constructProperty_enable_sensor_noise(false);
    constructProperty_noise_seed(108);
    constructProperty_noise_scale(1.0);

    constructProperty_enable_cerebellar_adaptation(false);
    constructProperty_enable_cerebellar_plasticity(true);
    constructProperty_enable_cerebellar_output(true);
    constructProperty_enable_brainstem_consolidation(true);
    constructProperty_tau_adapt_eligibility(0.105);
    constructProperty_tau_adapt_cortex(20.0);
    constructProperty_tau_adapt_consolidation(120.0);
    constructProperty_adapt_weight_limit(1.5);
    constructProperty_adapt_teaching_gain(1.0);
}

void FixationController::extendConnectToModel(Model& model) {
    Super::extendConnectToModel(model);
    is_initialized = false;
}

void FixationController::extendAddToSystem(SimTK::MultibodySystem& system) const {
    Super::extendAddToSystem(system);
    static const char* kEyeTag[2] = {"R", "L"};
    static const char* kAx[3] = {"x", "y", "z"};
    for (int e = 0; e < 2; ++e) {
        const std::string et(kEyeTag[e]);
        for (int i = 0; i < 3; ++i) {
            const std::string ax(kAx[i]);
            addStateVariable("ni_xi_" + et + "_" + ax, SimTK::Stage::Velocity);
            addStateVariable("slide_" + et + "_" + ax, SimTK::Stage::Velocity);
            addStateVariable("obs_xi_" + et + "_" + ax, SimTK::Stage::Velocity);
            addStateVariable("obs_xi_ret_" + et + "_" + ax, SimTK::Stage::Velocity);
            addStateVariable("obs_om_" + et + "_" + ax, SimTK::Stage::Velocity);
            addStateVariable("ret_err_" + et + "_" + ax, SimTK::Stage::Velocity);
            addStateVariable("ret_slip_" + et + "_" + ax, SimTK::Stage::Velocity);
            addStateVariable("pursuit_vel_" + et + "_" + ax, SimTK::Stage::Velocity);
        }
        for (int m = 0; m < 6; ++m) {
            addStateVariable("mn_u_" + et + "_" + std::to_string(m), SimTK::Stage::Velocity);
            addStateVariable("eom_lead_" + et + "_" + std::to_string(m), SimTK::Stage::Velocity);
            addStateVariable("eom_gdyn_" + et + "_" + std::to_string(m), SimTK::Stage::Velocity);
            addStateVariable("eom_gstat_" + et + "_" + std::to_string(m), SimTK::Stage::Velocity);
        }
    }
    for (int i = 0; i < 3; ++i) {
        addStateVariable(std::string("avor_lead_") + kAx[i], SimTK::Stage::Velocity);
        addStateVariable(std::string("tvor_lead_") + kAx[i], SimTK::Stage::Velocity);
        addStateVariable(std::string("vest_ret_") + kAx[i], SimTK::Stage::Velocity);
        addStateVariable(std::string("hvel_ret_") + kAx[i], SimTK::Stage::Velocity);
        addStateVariable(std::string("head_rot_ret_") + kAx[i], SimTK::Stage::Velocity);
        addStateVariable(std::string("par_slip_") + kAx[i], SimTK::Stage::Velocity);
        addStateVariable(std::string("par_basis_") + kAx[i], SimTK::Stage::Velocity);
    }
    addStateVariable("est_inv_depth", SimTK::Stage::Velocity);
    addStateVariable("eyes_open_env", SimTK::Stage::Velocity);
    addStateVariable("saccade_burst_env", SimTK::Stage::Velocity);

    cb_adapt_states_allocated = get_enable_cerebellar_adaptation();
    if (cb_adapt_states_allocated) {
        for (int s = 0; s < 2; ++s) {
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
}

void FixationController::extendInitStateFromProperties(SimTK::State& state) const {
    Super::extendInitStateFromProperties(state);
    is_initialized = false;
    history.clear();

    static const char* kEyeTag[2] = {"R", "L"};
    static const char* kAx[3] = {"x", "y", "z"};
    const double u_init = std::clamp(get_eom_tonus_excitation(), 0.01, 0.25);
    const bool use_fusi_init = get_enable_eom_fusimotor();
    const double u_exc_init = std::max(0.0, u_init - 0.02);
    const double gd_init = use_fusi_init ? (0.25 + 0.75 * u_exc_init) : 0.0;
    const double gs_init = use_fusi_init ? (0.15 + 0.85 * u_exc_init) : 0.0;
    for (int e = 0; e < 2; ++e) {
        const std::string et(kEyeTag[e]);
        for (int i = 0; i < 3; ++i) {
            const std::string ax(kAx[i]);
            setStateVariableValue(state, "ni_xi_" + et + "_" + ax, 0.0);
            setStateVariableValue(state, "slide_" + et + "_" + ax, 0.0);
            setStateVariableValue(state, "obs_xi_" + et + "_" + ax, 0.0);
            setStateVariableValue(state, "obs_xi_ret_" + et + "_" + ax, 0.0);
            setStateVariableValue(state, "obs_om_" + et + "_" + ax, 0.0);
            setStateVariableValue(state, "ret_err_" + et + "_" + ax, 0.0);
            setStateVariableValue(state, "ret_slip_" + et + "_" + ax, 0.0);
            setStateVariableValue(state, "pursuit_vel_" + et + "_" + ax, 0.0);
        }
        for (int m = 0; m < 6; ++m) {
            setStateVariableValue(state, "mn_u_" + et + "_" + std::to_string(m), u_init);
            setStateVariableValue(state, "eom_lead_" + et + "_" + std::to_string(m), 0.0);
            setStateVariableValue(state, "eom_gdyn_" + et + "_" + std::to_string(m), gd_init);
            setStateVariableValue(state, "eom_gstat_" + et + "_" + std::to_string(m), gs_init);
        }
    }
    for (int i = 0; i < 3; ++i) {
        setStateVariableValue(state, std::string("avor_lead_") + kAx[i], 0.0);
        setStateVariableValue(state, std::string("tvor_lead_") + kAx[i], 0.0);
        setStateVariableValue(state, std::string("vest_ret_") + kAx[i], 0.0);
        setStateVariableValue(state, std::string("hvel_ret_") + kAx[i], 0.0);
        setStateVariableValue(state, std::string("head_rot_ret_") + kAx[i], 0.0);
        setStateVariableValue(state, std::string("par_slip_") + kAx[i], 0.0);
        setStateVariableValue(state, std::string("par_basis_") + kAx[i], 0.0);
    }
    last_vest_omega_H = SimTK::Vec3(0.0);
    last_head_vel_H = SimTK::Vec3(0.0);
    last_mahony_rot_vec = SimTK::Vec3(0.0);
    const double d_prior = std::max(0.15, get_prior_fixation_distance());
    setStateVariableValue(state, "est_inv_depth", 1.0 / d_prior);
    setStateVariableValue(state, "eyes_open_env", get_eyes_open() ? 1.0 : 0.0);
    setStateVariableValue(state, "saccade_burst_env", 0.0);
    port_cb_adapt_state = OculomotorNuclei::FloccularAdaptiveCircuitPort{};
    if (cb_adapt_states_allocated || get_enable_cerebellar_adaptation()) {
        try {
            for (int s = 0; s < 2; ++s) {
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

void FixationController::initializeEyeGeometry(const SimTK::State& state) const {
    if (is_initialized) return;
    const Model& model = getModel();

    static const char* kEyeTag[2] = {"R", "L"};
    static const char* kAx[3] = {"x", "y", "z"};
    for (int e = 0; e < 2; ++e) {
        const std::string et(kEyeTag[e]);
        for (int i = 0; i < 3; ++i) {
            const std::string ax(kAx[i]);
            sv_ni_xi[e][i]       = traverseToStateVariable("ni_xi_" + et + "_" + ax);
            sv_slide[e][i]       = traverseToStateVariable("slide_" + et + "_" + ax);
            sv_obs_xi[e][i]      = traverseToStateVariable("obs_xi_" + et + "_" + ax);
            sv_obs_xi_ret[e][i]  = traverseToStateVariable("obs_xi_ret_" + et + "_" + ax);
            sv_obs_om[e][i]      = traverseToStateVariable("obs_om_" + et + "_" + ax);
            sv_ret_err_E[e][i]   = traverseToStateVariable("ret_err_" + et + "_" + ax);
            sv_ret_slip_E[e][i]  = traverseToStateVariable("ret_slip_" + et + "_" + ax);
            sv_pursuit_vel_H[e][i] = traverseToStateVariable("pursuit_vel_" + et + "_" + ax);
        }
        eye_cache[e].sv_gamma_dyn.assign(6, nullptr);
        eye_cache[e].sv_gamma_stat.assign(6, nullptr);
        for (int m = 0; m < 6; ++m) {
            sv_mn_u[e][m] = traverseToStateVariable("mn_u_" + et + "_" + std::to_string(m));
            sv_eom_lead[e][m] = traverseToStateVariable("eom_lead_" + et + "_" + std::to_string(m));
            eye_cache[e].sv_gamma_dyn[m]  = traverseToStateVariable("eom_gdyn_" + et + "_" + std::to_string(m));
            eye_cache[e].sv_gamma_stat[m] = traverseToStateVariable("eom_gstat_" + et + "_" + std::to_string(m));
        }
    }
    for (int i = 0; i < 3; ++i) {
        sv_avor_lead[i] = traverseToStateVariable(std::string("avor_lead_") + kAx[i]);
        sv_tvor_lead[i] = traverseToStateVariable(std::string("tvor_lead_") + kAx[i]);
        sv_vest_ret[i] = traverseToStateVariable(std::string("vest_ret_") + kAx[i]);
        sv_hvel_ret[i] = traverseToStateVariable(std::string("hvel_ret_") + kAx[i]);
        sv_head_rot_ret[i] = traverseToStateVariable(std::string("head_rot_ret_") + kAx[i]);
        sv_par_slip[i] = traverseToStateVariable(std::string("par_slip_") + kAx[i]);
        sv_par_basis[i] = traverseToStateVariable(std::string("par_basis_") + kAx[i]);
    }
    sv_inv_depth  = traverseToStateVariable("est_inv_depth");
    sv_eyes_gate  = traverseToStateVariable("eyes_open_env");
    sv_burst_gate = traverseToStateVariable("saccade_burst_env");
    if (cb_adapt_states_allocated) {
        for (int s = 0; s < 2; ++s) {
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
        for (int s = 0; s < 2; ++s)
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

    // Discover inter-controller sensory outputs on HeadNeckNeuralController (zero link dependency)
    hn_vest_omega_out = nullptr;
    hn_mahony_rot_out = nullptr;
    hn_obs_pos_out    = nullptr;
    hn_obs_vel_out    = nullptr;
    hn_neck_omega_out = nullptr;
    const auto& ctrls = model.getControllerSet();
    for (int ci = 0; ci < ctrls.getSize(); ++ci) {
        const Controller& c = ctrls.get(ci);
        if (&c == this) continue;
        try {
            hn_vest_omega_out = dynamic_cast<const OpenSim::Output<SimTK::Vec3>*>(&c.getOutput("fused_vestibular_omega_head"));
        } catch (...) {
            try { hn_vest_omega_out = dynamic_cast<const OpenSim::Output<SimTK::Vec3>*>(&c.getOutput("vestibular_omega")); } catch (...) {}
        }
        try { hn_mahony_rot_out = dynamic_cast<const OpenSim::Output<SimTK::Vec3>*>(&c.getOutput("mahony_rotvec")); } catch (...) {}
        try { hn_obs_pos_out    = dynamic_cast<const OpenSim::Output<SimTK::Vec3>*>(&c.getOutput("obs_pos_vec")); } catch (...) {}
        try { hn_obs_vel_out    = dynamic_cast<const OpenSim::Output<SimTK::Vec3>*>(&c.getOutput("obs_vel_vec")); } catch (...) {}
        try { hn_neck_omega_out = dynamic_cast<const OpenSim::Output<SimTK::Vec3>*>(&c.getOutput("est_neck_omega")); } catch (...) {}
    }

    cached_skull = model.getBodySet().contains("skull") ? &model.getBodySet().get("skull") : nullptr;
    const Body* trunk_body = model.getBodySet().contains("spine") ? &model.getBodySet().get("spine") : nullptr;
    eye_cache[0].body = model.getBodySet().contains("r_eye") ? &model.getBodySet().get("r_eye") : nullptr;
    eye_cache[1].body = model.getBodySet().contains("l_eye") ? &model.getBodySet().get("l_eye") : nullptr;

    if (!cached_skull || !eye_cache[0].body || !eye_cache[1].body) {
        is_initialized = true;
        return;
    }

    // Create isolated offline work_state to probe intrinsic ocular geometry & baseline EOM mechanics
    SimTK::State work_state = state;
    const auto& coord_set = model.getCoordinateSet();
    std::vector<double> saved_q(static_cast<size_t>(coord_set.getSize()), 0.0);
    std::vector<bool> saved_lock(static_cast<size_t>(coord_set.getSize()), false);
    for (int ci = 0; ci < coord_set.getSize(); ++ci) {
        const Coordinate& c = coord_set.get(ci);
        saved_q[static_cast<size_t>(ci)] = c.getValue(work_state);
        saved_lock[static_cast<size_t>(ci)] = c.getLocked(work_state);
    }

    model.realizePosition(work_state);
    const SimTK::Transform X_S0 = cached_skull->getTransformInGround(work_state);
    baseline_R_HW = X_S0.R().asMat33();
    const SimTK::Mat33 R_TW0 = trunk_body ? trunk_body->getTransformInGround(work_state).R().asMat33() : SimTK::Mat33(1.0);
    baseline_R_TH = (~R_TW0) * baseline_R_HW;

    for (int e = 0; e < 2; ++e) {
        EyePlantCache& ec = eye_cache[e];
        ec.coords.clear();
        const SimTK::Transform X_E0 = ec.body->getTransformInGround(work_state);
        const SimTK::Transform X_SE0 = (~X_S0) * X_E0;
        ec.orbit_pos_H = X_SE0.p();
        ec.R_E0_H = X_SE0.R().asMat33();

        // Globe rotational inertia mapped to skull frame H
        const SimTK::Inertia I_body = ec.body->getInertia();
        const SimTK::Mat33 I_E = I_body.toMat33();
        ec.inertia_H = ec.R_E0_H * I_E * (~ec.R_E0_H);
        for (int i = 0; i < 3; ++i) {
            if (ec.inertia_H(i, i) < 1e-8) ec.inertia_H(i, i) = 4.32e-7;
        }

        // Discover the 3 intrinsic ocular coordinates moving eye_body[e] relative to skull
        const double dq = 1e-4;
        for (int ci = 0; ci < coord_set.getSize(); ++ci) {
            Coordinate& mut_c = const_cast<Coordinate&>(coord_set.get(ci));
            const bool was_locked = mut_c.getLocked(work_state);
            const bool was_presc  = mut_c.isPrescribed(work_state);
            const double q0_val   = mut_c.getValue(work_state);
            try {
                mut_c.setLocked(work_state, false);
                mut_c.setIsPrescribed(work_state, false);
                mut_c.setValue(work_state, 0.0, false);
                model.realizePosition(work_state);
                const SimTK::Transform X_S_a = cached_skull->getTransformInGround(work_state);
                const SimTK::Transform X_E_a = ec.body->getTransformInGround(work_state);

                mut_c.setValue(work_state, dq, false);
                model.realizePosition(work_state);
                const SimTK::Transform X_S_b = cached_skull->getTransformInGround(work_state);
                const SimTK::Transform X_E_b = ec.body->getTransformInGround(work_state);

                mut_c.setValue(work_state, q0_val, false);
                mut_c.setIsPrescribed(work_state, was_presc);
                mut_c.setLocked(work_state, was_locked);
                model.realizePosition(work_state);

                const double skull_move = (X_S_b.p() - X_S_a.p()).norm()
                    + logSO3((~X_S_a.R().asMat33()) * X_S_b.R().asMat33()).norm();
                if (skull_move > 1e-7) continue;

                const SimTK::Mat33 R_SE_a = (~X_S_a.R().asMat33()) * X_E_a.R().asMat33();
                const SimTK::Mat33 R_SE_b = (~X_S_b.R().asMat33()) * X_E_b.R().asMat33();
                // Right-trivialized angular increment in skull frame H: R_SE_b = exp([dtheta_H x]) * R_SE_a
                const SimTK::Vec3 dtheta_H = logSO3(R_SE_b * (~R_SE_a));
                if (dtheta_H.norm() > 1e-7 && static_cast<int>(ec.coords.size()) < 3) {
                    const int col = static_cast<int>(ec.coords.size());
                    ec.coords.push_back(&coord_set.get(ci));
                    const SimTK::Vec3 j_col = dtheta_H / dq;
                    ec.J_omega_0(0, col) = j_col[0];
                    ec.J_omega_0(1, col) = j_col[1];
                    ec.J_omega_0(2, col) = j_col[2];
                }
            } catch (...) {
                mut_c.setValue(work_state, q0_val, false);
                mut_c.setIsPrescribed(work_state, was_presc);
                mut_c.setLocked(work_state, was_locked);
            }
        }
        ec.J_omega_inv_0 = invert3x3Safe(ec.J_omega_0, 1e-10);
    }

    // Anatomical cyclopean station & interpupillary baseline in skull frame H
    baseline_cyclopean_world = 0.5 * (
        eye_cache[0].body->getTransformInGround(work_state).p() +
        eye_cache[1].body->getTransformInGround(work_state).p());
    const SimTK::Vec3 b_vec_H = eye_cache[0].orbit_pos_H - eye_cache[1].orbit_pos_H;
    interpupillary_distance_m = (b_vec_H.norm() > 1e-3) ? b_vec_H.norm() : 0.068;
    interocular_axis_H = (b_vec_H.norm() > 1e-3) ? SimTK::Vec3(b_vec_H.normalize()) : SimTK::Vec3(0.0, 0.0, 1.0);

    // Primary gaze ray in skull frame H: anterior direction orthogonal to interocular axis
    // Derived geometrically from cyclopean anterior offset relative to skull origin (zero axis hardcoding)
    const SimTK::Vec3 cyc_H = 0.5 * (eye_cache[0].orbit_pos_H + eye_cache[1].orbit_pos_H);
    SimTK::Vec3 ant_H = cyc_H - (~cyc_H * interocular_axis_H) * interocular_axis_H;
    // Project onto horizontal skull plane orthogonal to resting world gravity up_H
    const SimTK::Vec3 up_H = (~baseline_R_HW) * SimTK::Vec3(0.0, 1.0, 0.0);
    ant_H -= (~ant_H * up_H) * up_H;
    primary_gaze_H = (ant_H.norm() > 1e-4) ? SimTK::Vec3(ant_H.normalize()) : SimTK::Vec3(1.0, 0.0, 0.0);
    for (int e = 0; e < 2; ++e) {
        eye_cache[e].fovea_dir_E = (~eye_cache[e].R_E0_H) * primary_gaze_H;
        if (eye_cache[e].fovea_dir_E.normSqr() > 1e-8) {
            eye_cache[e].fovea_dir_E = eye_cache[e].fovea_dir_E.normalize();
        }
    }

    // Temporarily unlock the 6 eye coordinates on work_state to characterize EOM moment arms,
    // passive+tonic equilibrium excitations u0_tonus, and exact orbital stiffness tensor K_plant_H!
    for (int e = 0; e < 2; ++e) {
        for (const Coordinate* cp : eye_cache[e].coords) {
            Coordinate& mut_c = const_cast<Coordinate&>(*cp);
            mut_c.setLocked(work_state, false);
            mut_c.setIsPrescribed(work_state, false);
            mut_c.setValue(work_state, 0.0, false);
            mut_c.setSpeedValue(work_state, 0.0);
        }
    }
    model.realizeVelocity(work_state);

    const auto& mus_set = model.getMuscles();
    for (int e = 0; e < 2; ++e) {
        EyePlantCache& ec = eye_cache[e];
        ec.num_muscles = 0;
        ec.actuator_slot.clear();
        ec.muscles.clear();
        ec.f_max.clear();
        ec.fl_slope.clear();
        ec.f_pass_0.clear();
        ec.u_min.clear();
        ec.u0_tonus.clear();
        ec.l_opt.clear();
        ec.base_ia_rate.clear();
        ec.base_ii_rate.clear();
        ec.spindle_active.clear();
        ec.base_fs.clear();
        ec.base_fc.clear();
        ec.ia_outputs.clear();
        ec.ii_outputs.clear();

        if (ec.coords.size() < 3) continue;

        for (int ai = 0; ai < mus_set.getSize(); ++ai) {
            const Muscle* mus = &mus_set.get(ai);
            double arm_sum = 0.0;
            for (int r = 0; r < 3; ++r) {
                arm_sum += std::abs(mus->computeMomentArm(work_state, *const_cast<Coordinate*>(ec.coords[r])));
            }
            if (arm_sum > 1e-5 && ec.num_muscles < 6) {
                const int m = ec.num_muscles++;
                ec.actuator_slot.push_back(ai);
                ec.muscles.push_back(mus);
                ec.l_opt.push_back(std::max(1e-3, mus->getOptimalFiberLength()));
                ec.u_min.push_back(0.01);

                for (int r = 0; r < 3; ++r) {
                    ec.ma_0[r][m] = mus->computeMomentArm(work_state, *const_cast<Coordinate*>(ec.coords[r]));
                }

                // Evaluate resting active force-length capacity, local slope d(log f_L)/d(l_norm), & passive fiber force at q=0
                double f_iso = mus->getMaxIsometricForce() * std::cos(mus->getPennationAngleAtOptimalFiberLength());
                double f_pas = 0.0;
                double fl_slp = 0.85;
                try {
                    mus->setActivation(work_state, 1.0);
                    const_cast<Model&>(model).equilibrateMuscles(work_state);
                    model.realizeDynamics(work_state);
                    const double fl_mult = std::max(0.25, mus->getActiveForceLengthMultiplier(work_state));
                    const double ln0 = mus->getNormalizedFiberLength(work_state);
                    // Exact local ascending/descending-limb slope of Millard active force-length curve around ln0 (~0.88)
                    fl_slp = std::clamp(-2.0 * (ln0 - 1.0) / 0.095, -3.2, 3.2);
                    f_iso = mus->getMaxIsometricForce() * fl_mult * std::cos(mus->getPennationAngle(work_state));
                    // Measure true resting passive fiber force at tonic excitation u_ref (not at a=1.0 where tendon stretch shortens fiber!)
                    const double u_ref_init = std::clamp(get_eom_tonus_excitation(), 0.02, 0.20);
                    mus->setActivation(work_state, u_ref_init);
                    const_cast<Model&>(model).equilibrateMuscles(work_state);
                    model.realizeDynamics(work_state);
                    f_pas = std::max(0.0, mus->getPassiveFiberForceAlongTendon(work_state));
                } catch (...) {}
                ec.f_max.push_back(std::max(0.05, f_iso));
                ec.fl_slope.push_back(fl_slp);
                ec.f_pass_0.push_back(f_pas);

                // Discover Mileusnic spindle primary_Ia / secondary_II outputs if present on EOM
                const OpenSim::Output<double>* ia_out = nullptr;
                const OpenSim::Output<double>* ii_out = nullptr;
                try {
                    const Component& sp_comp = mus->getComponent("spindle");
                    ia_out = dynamic_cast<const OpenSim::Output<double>*>(&sp_comp.getOutput("primary_Ia"));
                    ii_out = dynamic_cast<const OpenSim::Output<double>*>(&sp_comp.getOutput("secondary_II"));
                } catch (...) {
                    try { ia_out = dynamic_cast<const OpenSim::Output<double>*>(&mus->getOutput("primary_afferent")); } catch (...) {}
                    try { ii_out = dynamic_cast<const OpenSim::Output<double>*>(&mus->getOutput("secondary_afferent")); } catch (...) {}
                }
                ec.ia_outputs.push_back(ia_out);
                ec.ii_outputs.push_back(ii_out);
                ec.base_ia_rate.push_back(0.0);
                ec.base_ii_rate.push_back(0.0);
                bool sp_en = (ia_out != nullptr && ii_out != nullptr);
                if (sp_en) {
                    try {
                        if (mus->hasProperty("enable_eye_afferents")) {
                            sp_en = sp_en && mus->getPropertyByName("enable_eye_afferents").getValue<bool>();
                        }
                        const Component& sp_comp = mus->getComponent("spindle");
                        if (sp_comp.hasProperty("enable_eye_afferents")) {
                            sp_en = sp_en && sp_comp.getPropertyByName("enable_eye_afferents").getValue<bool>();
                        }
                    } catch (...) {}
                }
                ec.spindle_active.push_back(sp_en);
                ec.base_fs.push_back(0.0);
                ec.base_fc.push_back(0.0);
            }
        }

        // Probe 1st-order moment-arm slopes d(ma)/dq_k (captures active orbital pulley shifts!)
        const double h_ma = 0.02;
        for (int k = 0; k < 3; ++k) {
            Coordinate& ck = const_cast<Coordinate&>(*ec.coords[k]);
            ck.setValue(work_state, +h_ma, false);
            model.realizePosition(work_state);
            double ma_p[3][6] = {{0.0}};
            for (int m = 0; m < ec.num_muscles; ++m)
                for (int r = 0; r < 3; ++r)
                    ma_p[r][m] = ec.muscles[m]->computeMomentArm(work_state, *const_cast<Coordinate*>(ec.coords[r]));

            ck.setValue(work_state, -h_ma, false);
            model.realizePosition(work_state);
            for (int m = 0; m < ec.num_muscles; ++m) {
                for (int r = 0; r < 3; ++r) {
                    const double ma_m = ec.muscles[m]->computeMomentArm(work_state, *const_cast<Coordinate*>(ec.coords[r]));
                    ec.ma_d1[r][m][k] = (ma_p[r][m] - ma_m) / (2.0 * h_ma);
                }
            }
            ck.setValue(work_state, 0.0, false);
            model.realizePosition(work_state);
        }

        // Solve exact balanced tonic resting excitation u0_tonus around target u_ref so net active+passive torque at q=0 is 0!
        const double u_ref = std::clamp(get_eom_tonus_excitation(), 0.02, 0.20);
        ec.u0_tonus.assign(static_cast<size_t>(ec.num_muscles), u_ref);
        if (ec.num_muscles == 6) {
            double A0[3][6] = {{0.0}};
            SimTK::Vec3 tau_pass_q(0.0);
            for (int r = 0; r < 3; ++r) {
                for (int m = 0; m < 6; ++m) {
                    A0[r][m] = ec.ma_0[r][m] * ec.f_max[m];
                    tau_pass_q[r] += ec.ma_0[r][m] * ec.f_pass_0[m];
                }
            }
            // Iterative projected minimum-norm adjustment: A0 * u0 = -tau_pass_q
            SimTK::Mat33 G0(0.0);
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c)
                    for (int m = 0; m < 6; ++m)
                        G0(r, c) += A0[r][m] * A0[c][m];
            const SimTK::Mat33 G0_inv = invert3x3Safe(G0, 1e-10);
            for (int it = 0; it < 12; ++it) {
                SimTK::Vec3 res = tau_pass_q;
                for (int r = 0; r < 3; ++r)
                    for (int m = 0; m < 6; ++m)
                        res[r] += A0[r][m] * ec.u0_tonus[m];
                const SimTK::Vec3 lam = G0_inv * res;
                for (int m = 0; m < 6; ++m) {
                    double du = 0.0;
                    for (int r = 0; r < 3; ++r) du -= A0[r][m] * lam[r];
                    ec.u0_tonus[m] = std::clamp(ec.u0_tonus[m] + du, ec.u_min[m], 0.25);
                }
            }

            // Calibrate fusimotor-matched EOM spindle resting baselines at u0_tonus & q=0
            const double k_fusi_cal = get_enable_eom_fusimotor() ? std::clamp(get_K_eom_gamma(), 0.0, 1.0) : 0.0;
            bool any_spindle_active = false;
            for (int m = 0; m < ec.num_muscles; ++m) {
                const double u0_m = ec.u0_tonus[m];
                ec.muscles[m]->setActivation(work_state, u0_m);
                const double u_exc_m = std::max(0.0, u0_m - 0.02);
                const double gd_pps = 100.0 * k_fusi_cal * (0.25 + 0.75 * u_exc_m);
                const double gs_pps = 100.0 * k_fusi_cal * (0.15 + 0.85 * u_exc_m);
                const double fd_m = (gd_pps * gd_pps) / (gd_pps * gd_pps + 3600.0);
                const double fs_m = (gs_pps * gs_pps) / (gs_pps * gs_pps + 3600.0);
                const double fc_m = (gs_pps * gs_pps) / (gs_pps * gs_pps + 8100.0);
                ec.base_fs[m] = fs_m;
                ec.base_fc[m] = fc_m;
                if (!ec.spindle_active[m]) continue;
                any_spindle_active = true;
                try {
                    ec.muscles[m]->setStateVariableValue(work_state, "spindle/dynamic_activation", fd_m);
                    ec.muscles[m]->setStateVariableValue(work_state, "spindle/static_activation", fs_m);
                } catch (...) {}
            }
            if (any_spindle_active) {
                try {
                    const_cast<Model&>(model).equilibrateMuscles(work_state);
                    model.realizeDynamics(work_state);
                    for (int m = 0; m < ec.num_muscles; ++m) {
                        if (!ec.spindle_active[m]) continue;
                        if (ec.ia_outputs[m]) ec.base_ia_rate[m] = ec.ia_outputs[m]->getValue(work_state);
                        if (ec.ii_outputs[m]) ec.base_ii_rate[m] = ec.ii_outputs[m]->getValue(work_state);
                    }
                } catch (...) {}
            }

            // Build EOM spindle proprioceptive decoder D_prop = -(J_l * J_l^T + reg*I)^-1 * J_l
            // Recall dl_m/dq_r = -ma_0[r][m], so d(norm_len_m)/dq_r = -ma_0[r][m] / l_opt[m]
            double J_norm[3][6] = {{0.0}};
            SimTK::Mat33 JJt(0.0);
            for (int r = 0; r < 3; ++r) {
                for (int m = 0; m < 6; ++m) {
                    J_norm[r][m] = -ec.ma_0[r][m] / ec.l_opt[m];
                }
            }
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c)
                    for (int m = 0; m < 6; ++m)
                        JJt(r, c) += J_norm[r][m] * J_norm[c][m];
            const SimTK::Mat33 JJt_inv = invert3x3Safe(JJt, 1e-5);
            for (int r = 0; r < 3; ++r) {
                for (int m = 0; m < 6; ++m) {
                    double s = 0.0;
                    for (int c = 0; c < 3; ++c) s += JJt_inv(r, c) * J_norm[c][m];
                    ec.decoder_prop[r][m] = s;
                }
            }
        }

        // Measure exact total passive + tonic-muscle orbital stiffness tensor K_plant_H & cubic stiffening K_cubic_H!
        const auto evalRestoringGeneralizedTorque = [&](const SimTK::Vec3& q_test, const SimTK::Vec3& qd_test) -> SimTK::Vec3 {
            for (int k = 0; k < 3; ++k) {
                Coordinate& ck = const_cast<Coordinate&>(*ec.coords[k]);
                ck.setValue(work_state, q_test[k], false);
                ck.setSpeedValue(work_state, qd_test[k]);
            }
            model.realizeVelocity(work_state);
            for (int m = 0; m < ec.num_muscles; ++m) {
                ec.muscles[m]->setActivation(work_state, ec.u0_tonus[m]);
            }
            try {
                if (qd_test.normSqr() < 1e-12) const_cast<Model&>(model).equilibrateMuscles(work_state);
                model.realizeDynamics(work_state);
            } catch (...) {}

            // Sum muscle generalized moments + SpringGeneralizedForce moments on ec.coords
            SimTK::Vec3 tau_q(0.0);
            for (int m = 0; m < ec.num_muscles; ++m) {
                const double f_ten = ec.muscles[m]->getTendonForce(work_state);
                for (int r = 0; r < 3; ++r) {
                    tau_q[r] += ec.muscles[m]->computeMomentArm(work_state, *const_cast<Coordinate*>(ec.coords[r])) * f_ten;
                }
            }
            const auto& fset = model.getForceSet();
            for (int fi = 0; fi < fset.getSize(); ++fi) {
                const SpringGeneralizedForce* sp = dynamic_cast<const SpringGeneralizedForce*>(&fset.get(fi));
                if (!sp || !sp->appliesForce(work_state)) continue;
                const std::string cname = sp->get_coordinate();
                for (int r = 0; r < 3; ++r) {
                    if (ec.coords[r]->getName() == cname) {
                        tau_q[r] -= sp->get_stiffness() * (q_test[r] - sp->get_rest_length()) + sp->get_viscosity() * qd_test[r];
                    }
                }
            }
            return tau_q;
        };

        SimTK::Mat33 K_q_small(0.0), K_q_large(0.0), B_q(0.0);
        const double dq_s = 0.035;   // ~2 deg linear regime
        const double dq_l = 0.35;    // ~20 deg eccentric regime
        const double dqd  = 0.50;    // rad/s viscosity probe
        const SimTK::Vec3 tau_q0 = evalRestoringGeneralizedTorque(SimTK::Vec3(0.0), SimTK::Vec3(0.0));
        for (int k = 0; k < 3; ++k) {
            SimTK::Vec3 qp(0.0), qm(0.0), zv(0.0);
            qp[k] = +dq_s; qm[k] = -dq_s;
            const SimTK::Vec3 col_s = -(evalRestoringGeneralizedTorque(qp, zv) - evalRestoringGeneralizedTorque(qm, zv)) / (2.0 * dq_s);
            qp[k] = +dq_l; qm[k] = -dq_l;
            const SimTK::Vec3 tau_lp = evalRestoringGeneralizedTorque(qp, zv);
            const SimTK::Vec3 tau_lm = evalRestoringGeneralizedTorque(qm, zv);
            const SimTK::Vec3 col_l = -(tau_lp - tau_lm) / (2.0 * dq_l);
            // Asymmetric quadratic stiffness term captures MR vs. LR l_opt asymmetry during large gaze shifts
            ec.tau_quad_q_cols[k] = -(tau_lp + tau_lm - 2.0 * tau_q0) / (2.0 * dq_l * dq_l);
            SimTK::Vec3 vp(0.0), vm(0.0);
            vp[k] = +dqd; vm[k] = -dqd;
            const SimTK::Vec3 col_b = -(evalRestoringGeneralizedTorque(zv, vp) - evalRestoringGeneralizedTorque(zv, vm)) / (2.0 * dqd);
            for (int r = 0; r < 3; ++r) {
                K_q_small(r, k) = col_s[r];
                K_q_large(r, k) = col_l[r];
                B_q(r, k)       = col_b[r];
            }
        }
        // Push generalized stiffness/damping & residual resting bias forward to skull spatial frame H: K_H = J_w^-T * K_q * J_w^-1
        const SimTK::Mat33 Jinv = ec.J_omega_inv_0;
        const SimTK::Mat33 JinvT = ~Jinv;
        ec.tau_bias_H = -(JinvT * tau_q0);
        ec.K_plant_H = 0.5 * (JinvT * K_q_small * Jinv + ~(JinvT * K_q_small * Jinv));
        const SimTK::Mat33 K_H_large = 0.5 * (JinvT * K_q_large * Jinv + ~(JinvT * K_q_large * Jinv));
        ec.K_cubic_H = (1.0 / (dq_l * dq_l - dq_s * dq_s)) * (K_H_large - ec.K_plant_H);
        ec.B_plant_H = 0.5 * (JinvT * B_q * Jinv + ~(JinvT * B_q * Jinv));
        for (int i = 0; i < 3; ++i) {
            ec.K_plant_H(i, i) = std::max(0.0022, ec.K_plant_H(i, i));
            ec.K_cubic_H(i, i) = std::max(0.0, ec.K_cubic_H(i, i));
            ec.B_plant_H(i, i) = std::max(3.0e-4, ec.B_plant_H(i, i));
        }
    }

    // Measure average EOM activation time constant for plant-matched predictive lead & observer lags
    double tau_act_sum = 0.0;
    int tau_act_cnt = 0;
    for (int e = 0; e < 2; ++e) {
        for (const Muscle* mus : eye_cache[e].muscles) {
            if (!mus) continue;
            double ta = 0.006;
            try {
                if (mus->hasProperty("activation_time_constant")) {
                    ta = mus->getPropertyByName("activation_time_constant").getValue<double>();
                }
            } catch (...) {}
            tau_act_sum += ta;
            ++tau_act_cnt;
        }
    }
    cached_eom_tau_act = (tau_act_cnt > 0) ? std::clamp(tau_act_sum / static_cast<double>(tau_act_cnt), 0.003, 0.020) : 0.006;

    // Restore work_state cleanly
    for (int ci = 0; ci < coord_set.getSize(); ++ci) {
        Coordinate& mut_c = const_cast<Coordinate&>(coord_set.get(ci));
        mut_c.setValue(work_state, saved_q[static_cast<size_t>(ci)], false);
        mut_c.setLocked(work_state, saved_lock[static_cast<size_t>(ci)]);
    }

    is_initialized = true;
}

FixationController::OcularHistoryRecord FixationController::sampleHistory(double t_now, double delay_s) const {
    OcularHistoryRecord out;
    if (history.empty()) return out;
    const double t_target = t_now - std::max(0.0, delay_s);
    if (t_target <= history.front().first) return history.front().second;
    if (t_target >= history.back().first)  return history.back().second;

    int lo = 0;
    int hi = static_cast<int>(history.size()) - 1;
    while (lo + 1 < hi) {
        const int mid = (lo + hi) / 2;
        if (history[static_cast<size_t>(mid)].first <= t_target) lo = mid;
        else hi = mid;
    }
    const auto& A = history[static_cast<size_t>(lo)];
    const auto& B = history[static_cast<size_t>(hi)];
    const double dt = B.first - A.first;
    const double w = (dt > 1e-12) ? std::clamp((t_target - A.first) / dt, 0.0, 1.0) : 0.0;
    const double omw = 1.0 - w;

    out.valid = A.second.valid && B.second.valid;
    for (int e = 0; e < 2; ++e) {
        out.ret_err_E[e]      = omw * A.second.ret_err_E[e]      + w * B.second.ret_err_E[e];
        out.ret_slip_E[e]     = omw * A.second.ret_slip_E[e]     + w * B.second.ret_slip_E[e];
        out.vis_up_E[e]       = omw * A.second.vis_up_E[e]       + w * B.second.vis_up_E[e];
        out.est_omega_EH_H[e] = omw * A.second.est_omega_EH_H[e] + w * B.second.est_omega_EH_H[e];
        out.eom_prop_xi_H[e]  = omw * A.second.eom_prop_xi_H[e]  + w * B.second.eom_prop_xi_H[e];
        out.eom_prop_om_H[e]  = omw * A.second.eom_prop_om_H[e]  + w * B.second.eom_prop_om_H[e];
        out.eom_prop_valid[e] = A.second.eom_prop_valid[e] && B.second.eom_prop_valid[e];
        const SimTK::Vec3 dxi = logSO3(B.second.est_R_EH[e] * (~A.second.est_R_EH[e]));
        out.est_R_EH[e] = expSO3(w * dxi) * A.second.est_R_EH[e];
        for (int m = 0; m < 6; ++m) {
            out.eom_motor_comp[e][m] = omw * A.second.eom_motor_comp[e][m] + w * B.second.eom_motor_comp[e][m];
            out.eom_gdyn_pps[e][m]   = omw * A.second.eom_gdyn_pps[e][m]   + w * B.second.eom_gdyn_pps[e][m];
            out.eom_gstat_pps[e][m]  = omw * A.second.eom_gstat_pps[e][m]  + w * B.second.eom_gstat_pps[e][m];
        }
    }
    const SimTK::Vec3 dxi_hw = logSO3(B.second.est_R_HW * (~A.second.est_R_HW));
    out.est_R_HW         = expSO3(w * dxi_hw) * A.second.est_R_HW;
    const SimTK::Vec3 dxi_hw_ret = logSO3(B.second.est_R_HW_ret * (~A.second.est_R_HW_ret));
    out.est_R_HW_ret     = expSO3(w * dxi_hw_ret) * A.second.est_R_HW_ret;
    out.est_pos_W        = omw * A.second.est_pos_W        + w * B.second.est_pos_W;
    out.vest_omega_H     = omw * A.second.vest_omega_H     + w * B.second.vest_omega_H;
    out.vest_omega_ret_H = omw * A.second.vest_omega_ret_H + w * B.second.vest_omega_ret_H;
    out.neck_omega_H     = omw * A.second.neck_omega_H     + w * B.second.neck_omega_H;
    out.head_vel_H       = omw * A.second.head_vel_H       + w * B.second.head_vel_H;
    out.head_vel_ret_H   = omw * A.second.head_vel_ret_H   + w * B.second.head_vel_ret_H;
    out.eyes_open_env = omw * A.second.eyes_open_env + w * B.second.eyes_open_env;
    out.sacc_blank    = omw * A.second.sacc_blank    + w * B.second.sacc_blank;
    return out;
}

void FixationController::allocateEyeMuscles(
    int eye_idx,
    const SimTK::Vec3& est_xi_H,
    const SimTK::Vec3& est_om_H,
    const SimTK::Vec3& tau_des_H,
    double burst_gate,
    double out_u[6]) const
{
    const EyePlantCache& ec = eye_cache[eye_idx];
    for (int m = 0; m < 6; ++m) {
        out_u[m] = (m < static_cast<int>(ec.u0_tonus.size())) ? ec.u0_tonus[m] : 0.06;
    }
    if (ec.num_muscles < 6 || ec.coords.size() < 3) return;

    // Convert internal eye rotation vector est_xi_H -> estimated generalized coords q_hat = J_omega_0^-1 * est_xi_H
    // (pure internal corollary+spindle state — zero ground-truth coordinate readout!)
    const SimTK::Vec3 q_hat = ec.J_omega_inv_0 * est_xi_H;
    const SimTK::Vec3 qd_hat = ec.J_omega_inv_0 * est_om_H;

    // Map spatial desired torque tau_des_H in skull frame H -> generalized torque tau_des_q = J_omega^T * tau_des_H
    const SimTK::Vec3 tau_des_q = (~ec.J_omega_0) * tau_des_H;

    // Evaluate pose-dependent active pulley moment arms & internal Hill length-tension + force-velocity capacity
    double A[3][6] = {{0.0}};
    for (int m = 0; m < 6; ++m) {
        double dl_m = 0.0;
        double dl_dot = 0.0;
        for (int r = 0; r < 3; ++r) {
            double ma_rm = ec.ma_0[r][m];
            for (int k = 0; k < 3; ++k) ma_rm += ec.ma_d1[r][m][k] * q_hat[k];
            dl_m   -= (ec.ma_0[r][m] + 0.5 * (ma_rm - ec.ma_0[r][m])) * q_hat[r];
            dl_dot -= ma_rm * qd_hat[r];
            A[r][m] = ma_rm;
        }
        const double dl_norm = std::clamp(dl_m / std::max(1e-3, ec.l_opt[m]), -0.35, 0.35);
        const double fl_slp = (m < static_cast<int>(ec.fl_slope.size())) ? ec.fl_slope[m] : 0.0;
        const double fl_est = std::clamp(std::exp(fl_slp * dl_norm - 2.2 * dl_norm * dl_norm), 0.50, 1.35);
        const double v_norm = std::clamp(dl_dot / std::max(0.05, 4.0 * ec.l_opt[m]), -0.65, 0.65);
        const double fv_est = (v_norm < 0.0)
            ? std::max(0.28, (1.0 + v_norm) / (1.0 - 2.5 * v_norm))
            : (1.0 + 1.1 * v_norm) / (1.0 + 0.8 * v_norm);
        const double f_cap = ec.f_max[m] * fl_est * fv_est;
        for (int r = 0; r < 3; ++r) A[r][m] *= f_cap;
    }

    // QP-Free Continuous Sherrington Reciprocal-Innervation Motor Pool Recruitment (Nuclei III, IV, VI):
    // Around balanced resting tonus u0_tonus, agonist recruits smoothly above u0 while antagonist
    // inhibits smoothly toward u_min via softplus, with 2-pass exact 3x3 Gramian closure on stack!
    double u_work[6];
    for (int m = 0; m < 6; ++m) u_work[m] = ec.u0_tonus[m];

    // Saccadic burst transiently increases bilateral active-pool responsiveness
    const double beta_sherr = 180.0 + 60.0 * burst_gate;
    for (int pass = 0; pass < 4; ++pass) {
        SimTK::Vec3 tau_curr(0.0);
        SimTK::Mat33 G_act(0.0);
        double w_act[6] = {1.0, 1.0, 1.0, 1.0, 1.0, 1.0};
        for (int m = 0; m < 6; ++m) {
            const double u_m = u_work[m];
            const double u_lo = ec.u_min[m];
            for (int r = 0; r < 3; ++r) {
                tau_curr[r] += A[r][m] * (u_m - ec.u0_tonus[m]);
            }
            // Smooth active-headroom weight: vanishes cleanly when antagonist reaches u_min so agonists carry full torque!
            const double head_lo = smoothstep01((u_m - u_lo) / 0.012);
            const double head_hi = smoothstep01((1.0 - u_m) / 0.040);
            w_act[m] = 0.002 + 0.998 * head_lo * head_hi;
        }
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c)
                for (int m = 0; m < 6; ++m)
                    G_act(r, c) += w_act[m] * A[r][m] * A[c][m];

        const SimTK::Mat33 P_act = invert3x3Safe(G_act, 1e-8);
        const SimTK::Vec3 dtau = tau_des_q - tau_curr;
        const SimTK::Vec3 lam = P_act * dtau;
        for (int m = 0; m < 6; ++m) {
            double drive = 0.0;
            for (int r = 0; r < 3; ++r) drive += w_act[m] * A[r][m] * lam[r];
            const double u_raw = u_work[m] + drive;
            const double u_lo = ec.u_min[m];
            // Smooth C^infinity Sherrington floor at u_min and smooth ceiling at 1.0
            const double u_pos = u_lo + softplusPos(u_raw - u_lo, beta_sherr);
            u_work[m] = 1.0 - softplusPos(1.0 - u_pos, beta_sherr);
        }
    }

    for (int m = 0; m < 6; ++m) {
        out_u[m] = std::clamp(u_work[m], ec.u_min[m], 1.0);
    }
}

// ============================================================================
// 9 Human Oculomotor Neuroanatomical Compartments
// Peripheral Organs (1-2) transduce physical optical rays & spindle spikes.
// Central Brain Compartments (3-9) take ZERO SimTK::State (zero ground truth, zero oracle).
// ============================================================================

void FixationController::transduceRetinaCnIiOrgan(
    const SimTK::State& state,
    double t_now,
    bool use_noise,
    double n_scale,
    OculomotorNuclei::RetinaOpticNerveCnIiPort& out_cn2) const
{
    // [Compartment 1: Retinal Photoreceptor/Ganglion Sheet & Optic Nerve CN II]
    // Transduces physical incoming optical rays striking r_eye / l_eye retinas into 2D angular
    // foveal deflection & 2D optic-flow image slip on T_f S^2. Target distance, target world
    // coordinates, and eyeball world pose NEVER exit this peripheral sensory organ.
    out_cn2.eyes_open_gate = std::clamp(sv_eyes_gate->getValue(state), 0.0, 1.0);
    const double target_eyes_gate = get_eyes_open() ? 1.0 : 0.0;
    out_cn2.d_eyes_open_gate_dt = (target_eyes_gate - out_cn2.eyes_open_gate) / 0.015;

    for (int e = 0; e < 2; ++e) {
        for (int i = 0; i < 3; ++i) {
            out_cn2.filt_foveal_err_E[e][i] = sv_ret_err_E[e][i]->getValue(state);
            out_cn2.filt_optic_slip_E[e][i] = sv_ret_slip_E[e][i]->getValue(state);
        }
        out_cn2.raw_foveal_err_E[e] = SimTK::Vec3(0.0);
        out_cn2.raw_optic_slip_E[e] = SimTK::Vec3(0.0);
        out_cn2.raw_horizon_up_E[e] = SimTK::Vec3(0.0, 1.0, 0.0);
    }

    if (get_eyes_open()) {
        const SimTK::Vec3 tgt_world = get_target_location()
            + (get_target_is_head_relative_offset() ? baseline_cyclopean_world : SimTK::Vec3(0.0));
        const SimTK::Vec3 v_tgt_world = get_target_velocity_world();
        const SimTK::Vec3 om_scene_W  = get_visual_scene_omega_world();
        const SimTK::Vec3 v_scene_W   = get_visual_scene_vel_world();

        for (int e = 0; e < 2; ++e) {
            const Body& eb = *eye_cache[e].body;
            const SimTK::Transform X_EW = eb.getTransformInGround(state);
            const SimTK::Mat33 R_WE = ~X_EW.R().asMat33();
            const SimTK::Vec3 v_EW = eb.getMobilizedBody().getBodyOriginVelocity(state);
            const SimTK::Vec3 om_EW = eb.getMobilizedBody().getBodyAngularVelocity(state);
            const SimTK::Vec3 om_EE = R_WE * om_EW;

            const SimTK::Vec3 r_tgt_W = tgt_world - X_EW.p();
            const double dist_ray = std::max(0.05, r_tgt_W.norm());
            const SimTK::Vec3 u_tgt_W = r_tgt_W / dist_ray;
            const SimTK::Vec3 u_tgt_E = R_WE * u_tgt_W;

            out_cn2.raw_foveal_err_E[e] = geodesicRayRotation(eye_cache[e].fovea_dir_E, u_tgt_E);

            const SimTK::Vec3 v_rel_W = (v_tgt_world + v_scene_W + (om_scene_W % r_tgt_W)) - v_EW;
            const SimTK::Vec3 om_trans_E = R_WE * ((u_tgt_W % v_rel_W) / dist_ray);
            const SimTK::Vec3 om_EE_perp = om_EE - (~u_tgt_E * om_EE) * u_tgt_E;
            out_cn2.raw_optic_slip_E[e] = om_trans_E - om_EE_perp;
            out_cn2.raw_horizon_up_E[e] = R_WE * SimTK::Vec3(0.0, 1.0, 0.0);

            if (use_noise) {
                for (int i = 0; i < 3; ++i) {
                    const double pos_sig = n_scale * std::hypot(0.0006, 0.015 * out_cn2.raw_foveal_err_E[e].norm());
                    const double slp_sig = n_scale * std::hypot(0.0040, 0.030 * out_cn2.raw_optic_slip_E[e].norm());
                    out_cn2.raw_foveal_err_E[e][i] += pos_sig * noise_bank.eval(t_now, 6 * e + i);
                    out_cn2.raw_optic_slip_E[e][i] += slp_sig * noise_bank.eval(t_now, 6 * e + 3 + i);
                }
                out_cn2.raw_foveal_err_E[e] -= (~eye_cache[e].fovea_dir_E * out_cn2.raw_foveal_err_E[e]) * eye_cache[e].fovea_dir_E;
                out_cn2.raw_optic_slip_E[e] -= (~u_tgt_E * out_cn2.raw_optic_slip_E[e]) * u_tgt_E;
            }
        }
    }

    const double tau_ret = std::max(0.002, get_tau_retinal_filter());
    for (int e = 0; e < 2; ++e) {
        out_cn2.d_filt_err_dt_E[e]  = (out_cn2.eyes_open_gate * out_cn2.raw_foveal_err_E[e]  - out_cn2.filt_foveal_err_E[e])  / tau_ret;
        out_cn2.d_filt_slip_dt_E[e] = (out_cn2.eyes_open_gate * out_cn2.raw_optic_slip_E[e] - out_cn2.filt_optic_slip_E[e]) / tau_ret;
    }
}

void FixationController::transduceTrigeminalV1SpindleOrgan(
    const SimTK::State& state,
    double k_fusi,
    const double gstat_sv[2][6],
    const SimTK::Vec3 fallback_xi_H[2],
    const SimTK::Vec3 fallback_om_H[2],
    OculomotorNuclei::TrigeminalV1EomProprioceptionPort& out_cnv1) const
{
    // [Compartment 2: Extraocular Muscle Spindles & Ophthalmic Trigeminal Nerve CN V1]
    // Reads ONLY Mileusnic06Spindle Group Ia & Group II firing rates (imp/s); zero joint coordinate reads.
    for (int e = 0; e < 2; ++e) {
        out_cnv1.spindle_valid[e] = false;
        out_cnv1.decoded_xi_H[e] = fallback_xi_H[e];
        out_cnv1.decoded_omega_H[e] = fallback_om_H[e];
    }
    if (state.getSystemStage() < SimTK::Stage::Dynamics) return;

    for (int e = 0; e < 2; ++e) {
        const EyePlantCache& ec = eye_cache[e];
        if (ec.num_muscles < 6 || ec.spindle_active.size() < 6) continue;
        int n_active = 0;
        double dlen_est[6] = {0.0};
        double dvel_est[6] = {0.0};
        for (int m = 0; m < 6; ++m) {
            if (ec.spindle_active[m] && ec.ia_outputs[m] && ec.ii_outputs[m]) {
                ++n_active;
                const double gs_pps = std::clamp(100.0 * k_fusi * gstat_sv[e][m], 0.0, 100.0);
                const double fs_now = (gs_pps * gs_pps) / (gs_pps * gs_pps + 3600.0);
                const double fc_now = (gs_pps * gs_pps) / (gs_pps * gs_pps + 8100.0);
                const double ii_fus_bias = 29.721 * (fs_now - ec.base_fs[m]) + 44.582 * (fc_now - ec.base_fc[m]);
                const double ia = ec.ia_outputs[m]->getValue(state) - ec.base_ia_rate[m];
                const double ii = (ec.ii_outputs[m]->getValue(state) - ec.base_ii_rate[m]) - ii_fus_bias;
                dlen_est[m] = ii / 369.14;
                dvel_est[m] = (ia - 1.055 * ii) / 180.0;
            }
        }
        if (n_active == 6) {
            SimTK::Vec3 q_sp(0.0), qd_sp(0.0);
            for (int r = 0; r < 3; ++r) {
                for (int m = 0; m < 6; ++m) {
                    q_sp[r]  += ec.decoder_prop[r][m] * dlen_est[m];
                    qd_sp[r] += ec.decoder_prop[r][m] * dvel_est[m];
                }
            }
            out_cnv1.spindle_valid[e]   = true;
            out_cnv1.decoded_xi_H[e]    = ec.J_omega_0 * q_sp;
            out_cnv1.decoded_omega_H[e] = ec.J_omega_0 * qd_sp;
        }
    }
}

void FixationController::evaluateSoaDepthAndVergenceCompartment(
    double eyes_gate,
    double burst_env,
    const SimTK::Vec3 est_gaze_H[2],
    const OcularHistoryRecord& del_vis,
    OculomotorNuclei::SupraoculomotorVergenceDepthPort& io_soa) const
{
    // [Compartment 4: Midbrain Supraoculomotor Area (SOA) & Pretectal Parallax Depth Circuit]
    // Infers scalar inverse fixation depth 1/D_hat exclusively from internal binocular gaze-ray
    // triangulation, delayed CN II optic-flow/otolith motion parallax, and dark context prior.
    const SimTK::Vec3 g_R = est_gaze_H[0];
    const SimTK::Vec3 g_L = est_gaze_H[1];
    io_soa.vergence_angle_rad = std::acos(std::clamp(~g_R * g_L, -1.0, 1.0));

    const SimTK::Vec3 g_cyc = (g_R + g_L).normSqr() > 1e-8 ? SimTK::Vec3((g_R + g_L).normalize()) : primary_gaze_H;
    const SimTK::Vec3 b_perp_g = interocular_axis_H - (~interocular_axis_H * g_cyc) * g_cyc;
    const double b_eff = std::max(0.015, interpupillary_distance_m * b_perp_g.norm());
    const double verg_sin = std::max(0.0, ~(g_L - g_R) * (b_perp_g.normSqr() > 1e-8 ? b_perp_g.normalize() : interocular_axis_H));
    io_soa.mu_vergence = std::clamp(verg_sin / b_eff, 0.0, 6.5);

    const double mu_prior = 1.0 / std::max(0.15, get_prior_fixation_distance());
    io_soa.parallax_drive = 0.0;
    const bool vis_par_ok = (del_vis.valid && del_vis.eyes_open_env > 0.2 && (1.0 - burst_env) > 0.4 && (1.0 - del_vis.sacc_blank) > 0.5);
    SimTK::Vec3 raw_slip_H_avg(0.0), raw_parallax_basis_H(0.0);
    if (vis_par_ok) {
        for (int e = 0; e < 2; ++e) {
            const SimTK::Vec3 g_del = del_vis.est_R_EH[e] * eye_cache[e].fovea_dir_E;
            const SimTK::Vec3 v_eye_del = del_vis.head_vel_ret_H + (del_vis.vest_omega_ret_H % eye_cache[e].orbit_pos_H);
            const SimTK::Vec3 om_tot_del = del_vis.vest_omega_ret_H + del_vis.est_omega_EH_H[e];
            const SimTK::Vec3 om_perp_del = om_tot_del - (~g_del * om_tot_del) * g_del;
            const SimTK::Vec3 slip_H = del_vis.est_R_EH[e] * del_vis.ret_slip_E[e];
            const SimTK::Vec3 trans_slip_obs = slip_H + om_perp_del;
            const SimTK::Vec3 basis_e = v_eye_del % g_del;
            raw_slip_H_avg += 0.5 * trans_slip_obs;
            raw_parallax_basis_H += 0.5 * basis_e;
        }
    }
    constexpr double tau_par_lpf = 0.080;
    io_soa.d_par_slip_dt  = (raw_slip_H_avg - io_soa.par_slip_H) / tau_par_lpf;
    io_soa.d_par_basis_dt = (raw_parallax_basis_H - io_soa.par_basis_H) / tau_par_lpf;
    if (vis_par_ok) {
        const double b2 = io_soa.par_basis_H.normSqr();
        if (b2 > 1e-4) {
            const double pred_err = ~(io_soa.par_slip_H - io_soa.inv_depth_hat * io_soa.par_basis_H) * io_soa.par_basis_H;
            io_soa.parallax_drive = std::clamp(std::max(0.0, get_w_parallax_depth()) * (pred_err / (b2 + 0.02)), -1.5, 1.5);
        }
    }
    const double tau_d = std::max(0.020, get_tau_depth_est());
    const double mu_target = eyes_gate * io_soa.mu_vergence + (1.0 - eyes_gate) * mu_prior;
    io_soa.d_inv_depth_dt = (mu_target - io_soa.inv_depth_hat) / tau_d + eyes_gate * io_soa.parallax_drive;
    if ((io_soa.inv_depth_hat <= 0.0 && io_soa.d_inv_depth_dt < 0.0) ||
        (io_soa.inv_depth_hat >= 6.5 && io_soa.d_inv_depth_dt > 0.0)) {
        io_soa.d_inv_depth_dt = 0.0;
    }
}

void FixationController::evaluateSuperiorColliculusOpnCompartment(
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
    OculomotorNuclei::SuperiorColliculusOpnPort& io_sc) const
{
    // [Compartment 5: Parietal LIP / Superior Colliculus (SC) Spatial Memory & Raphe Interpositus OPNs]
    // Transports delayed retinal error across tau_visual_delay & tau_saccade_extra_delay using ONLY
    // internal Mahony SO(3) head-attitude observer history & internal 1/D_hat (Duhamel et al. 1992).
    const SimTK::Vec3 sag_up_H = (interocular_axis_H % primary_gaze_H).normalize();

    const auto transportDelayedSightlineToNow = [&](
        const OcularHistoryRecord& del_rec,
        double tau_del_s,
        int e_idx) -> SimTK::Vec3
    {
        const SimTK::Vec3 u_tgt_del_E = expSO3(del_rec.ret_err_E[e_idx]) * eye_cache[e_idx].fovea_dir_E;
        const SimTK::Vec3 g_tgt_del_H = del_rec.est_R_EH[e_idx] * u_tgt_del_E;
        const SimTK::Mat33 dR_H = (~est_R_HW) * del_rec.est_R_HW_ret;
        const SimTK::Vec3 g_rot_H = dR_H * g_tgt_del_H;
        const SimTK::Vec3 p_orb_now_W = est_pos_W + est_R_HW * eye_cache[e_idx].orbit_pos_H;
        const SimTK::Vec3 p_orb_del_W = del_rec.est_pos_W + del_rec.est_R_HW_ret * eye_cache[e_idx].orbit_pos_H;
        const SimTK::Vec3 dp_orb_H = (~est_R_HW) * (p_orb_now_W - p_orb_del_W);
        SimTK::Vec3 g_now_H = expSO3(tau_del_s * pursuit_vel_H[e_idx]) * (g_rot_H - inv_depth_hat * dp_orb_H);
        if (g_now_H.normSqr() > 1e-12) g_now_H = g_now_H.normalize();
        else g_now_H = primary_gaze_H;
        return g_now_H;
    };

    for (int e = 0; e < 2; ++e) {
        io_sc.des_xi_L2_H[e]  = ni_xi_H[e];
        io_sc.mot_err_L2_H[e] = SimTK::Vec3(0.0);
        io_sc.sacc_err_L2_H[e] = SimTK::Vec3(0.0);

        const double temporal_sign = (e == 0) ? -1.0 : +1.0;
        const double l2_tilt = temporal_sign * get_listing_L2_vergence_tilt() * verg_angle_now;
        const SimTK::Vec3 p0_L2_H = expSO3(l2_tilt * sag_up_H) * primary_gaze_H;
        const SimTK::Mat33 R_L2_base = expSO3(geodesicRayRotation(primary_gaze_H, p0_L2_H));

        if (del_vis.valid && del_vis.eyes_open_env > 0.05) {
            const SimTK::Vec3 g_tgt_now_H = transportDelayedSightlineToNow(del_vis, tau_vis_s, e);
            const SimTK::Mat33 R_des_H = expSO3(geodesicRayRotation(p0_L2_H, g_tgt_now_H)) * R_L2_base;
            io_sc.des_xi_L2_H[e] = logSO3(R_des_H);
            const double vis_sacc_clean = 1.0 - 0.85 * del_vis.sacc_blank;
            io_sc.mot_err_L2_H[e] = del_vis.eyes_open_env * vis_sacc_clean * (io_sc.des_xi_L2_H[e] - ni_xi_H[e]);
        }

        if (del_sacc.valid && del_sacc.eyes_open_env > 0.05) {
            const SimTK::Vec3 g_sacc_now_H = transportDelayedSightlineToNow(del_sacc, tau_sacc_s, e);
            const SimTK::Mat33 R_sacc_H = expSO3(geodesicRayRotation(p0_L2_H, g_sacc_now_H)) * R_L2_base;
            const double sacc_frame_clean = 1.0 - smoothstep01((del_sacc.sacc_blank - 0.05) / 0.18);
            io_sc.sacc_err_L2_H[e] = del_sacc.eyes_open_env * sacc_frame_clean * (logSO3(R_sacc_H) - ni_xi_H[e]);
        }
    }

    // Hering's Law Conjugate-Disconjugate Split & Raphe Interpositus OPN Gate
    io_sc.e_conj_H      = 0.5 * (io_sc.mot_err_L2_H[0] + io_sc.mot_err_L2_H[1]);
    io_sc.e_verg_H      = io_sc.mot_err_L2_H[0] - io_sc.mot_err_L2_H[1];
    io_sc.e_sacc_conj_H = 0.5 * (io_sc.sacc_err_L2_H[0] + io_sc.sacc_err_L2_H[1]);
    const double sacc_mag = io_sc.e_sacc_conj_H.norm();
    const double dz = std::max(0.002, get_saccade_deadzone_rad());
    io_sc.opn_release = get_enable_saccades() ? smoothstep01((sacc_mag - dz) / std::max(0.004, 1.5 * dz)) : 0.0;
    const double tau_burst_gate = (io_sc.opn_release >= io_sc.burst_env) ? 0.004 : 0.045;
    io_sc.d_burst_env_dt = (io_sc.opn_release - io_sc.burst_env) / tau_burst_gate;
}

void FixationController::evaluateFlocculusPursuitAndObserverCompartment(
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
    const OculomotorNuclei::SuperiorColliculusOpnPort& sc_port) const
{
    // [Compartment 3: Cerebellar Flocculus / Ventral Paraflocculus & Cortical MT/MSTd Pursuit Loop]
    // 1) Reconstructs smooth-pursuit target velocity in space via corollary discharge (Yasui & Young 1975)
    //    with Burr, Morrone & Ross (1994) retinal-capture-time saccadic suppression.
    // 2) Runs internal eye-in-orbit forward plant observer calibrated by delayed CN V1 EOM spindles.
    const double k_verg = std::max(0.0, get_K_vergence()) * (1.0 + 2.2 * sc_port.opn_release);
    io_soa.omega_verg_half_H = 0.5 * k_verg * sc_port.e_verg_H;

    const double w_sp = std::max(0.0, get_w_eom_spindle_obs());
    const double tau_mn_eff = std::max(0.001, get_tau_motoneuron_ode());
    const double tau_cd_plant = std::clamp(tau_mn_eff + tau_eff_tot + (1.0 - 0.70 * alpha_mot) * (1.2 * cached_eom_tau_act), 0.008, 0.030);

    for (int e = 0; e < 2; ++e) {
        if (del_vis.valid && del_vis.eyes_open_env > 0.05) {
            const SimTK::Vec3 g_del_H = del_vis.est_R_EH[e] * eye_cache[e].fovea_dir_E;
            const SimTK::Vec3 v_eye_del_H = del_vis.head_vel_ret_H + (del_vis.vest_omega_ret_H % eye_cache[e].orbit_pos_H);
            const SimTK::Vec3 om_tvor_del_H = inv_depth_hat * (v_eye_del_H % g_del_H);
            const SimTK::Vec3 slip_del_H = del_vis.est_R_EH[e] * del_vis.ret_slip_E[e];
            const SimTK::Vec3 om_eye_space_perp = (del_vis.vest_omega_ret_H + del_vis.est_omega_EH_H[e])
                - (~g_del_H * (del_vis.vest_omega_ret_H + del_vis.est_omega_EH_H[e])) * g_del_H;
            const SimTK::Vec3 tgt_vel_space_H = slip_del_H + om_eye_space_perp - om_tvor_del_H;
            const double sacc_supp = (1.0 - 0.96 * del_vis.sacc_blank) * (1.0 - 0.90 * burst_env);
            io_floc.d_pursuit_vel_dt[e] = (sacc_supp * get_K_pursuit() * tgt_vel_space_H - io_floc.pursuit_vel_H[e]) / 0.025;
        } else {
            io_floc.d_pursuit_vel_dt[e] = -io_floc.pursuit_vel_H[e] / 0.15;
        }

        const SimTK::Vec3 prop_xi_err = (del_prop.valid && del_prop.eom_prop_valid[e])
            ? (del_prop.eom_prop_xi_H[e] - io_floc.est_xi_H[e])
            : SimTK::Vec3(0.0);
        const SimTK::Vec3 xi_rate_obs = (ni_xi_H[e] - io_floc.est_xi_H[e]) / tau_cd_plant + w_sp * prop_xi_err;
        io_floc.d_est_xi_dt[e]    = xi_rate_obs;
        const SimTK::Vec3 om_inst_H = dexpSO3(io_floc.est_xi_H[e], xi_rate_obs);
        io_floc.d_est_omega_dt[e] = (om_inst_H - io_floc.est_omega_H[e]) / tau_ret;
    }
}

void FixationController::evaluatePprfRimlfBurstCompartment(
    const OculomotorNuclei::SuperiorColliculusOpnPort& sc_port,
    OculomotorNuclei::PprfRimlfBurstGeneratorPort& out_burst) const
{
    // [Compartment 6: Pontine PPRF (Horizontal) & Mesencephalic riMLF (Vertical/Torsional) Burst Nuclei]
    out_burst.omega_burst_conj_H = SimTK::Vec3(0.0);
    const double sacc_mag = sc_port.e_sacc_conj_H.norm();
    if (sacc_mag > 1e-8 && sc_port.opn_release > 1e-6) {
        const double vmax = std::max(0.5, get_saccade_vmax());
        const double th0  = std::max(0.02, get_saccade_theta0());
        const double speed = sc_port.opn_release * vmax * (1.0 - std::exp(-sacc_mag / th0));
        out_burst.omega_burst_conj_H = (speed / sacc_mag) * sc_port.e_sacc_conj_H;
    }
    const double k_fov = std::max(0.0, get_K_foveal_pos()) * (1.0 - 0.65 * sc_port.opn_release);
    out_burst.omega_foveal_conj_H = k_fov * sc_port.e_conj_H;
}

namespace {
inline void clampMatrixFrobenius(double M[3][3], double max_norm) {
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

inline void projectMatrixFrobeniusBound(const double W[3][3], double dW[3][3], double w_lim) {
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

void FixationController::evaluateFloccularAdaptiveCircuit(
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
    OculomotorNuclei::FloccularAdaptiveCircuitPort& out_cb) const
{
    out_cb = OculomotorNuclei::FloccularAdaptiveCircuitPort{};
    if (!get_enable_cerebellar_adaptation() || !cb_adapt_states_allocated) return;

    const SimTK::Vec3 g_cyc_sum = est_gaze_H[0] + est_gaze_H[1];
    const SimTK::Vec3 g_cyc_H = (g_cyc_sum.normSqr() > 1e-8) ? SimTK::Vec3(g_cyc_sum.normalize()) : primary_gaze_H;
    const SimTK::Vec3 u_in[2] = {
        -vest_avor_H,
        inv_depth_hat * (hvel_tvor_H % g_cyc_H)
    };

    static constexpr double kTauGrc[3] = {0.015, 0.055, 0.150};
    const double tau_p    = std::max(0.008, 0.5 * std::max(0.0, get_tau_adapt_eligibility()));
    const double tau_c    = std::max(0.5, get_tau_adapt_cortex());
    const double tau_cons = std::max(1.0, get_tau_adapt_consolidation());
    const double w_lim    = std::max(0.05, get_adapt_weight_limit());
    const double k_teach  = std::max(0.0, get_adapt_teaching_gain());
    const double plast    = get_enable_cerebellar_plasticity() ? 1.0 : 0.0;
    const double cons     = get_enable_brainstem_consolidation() ? 1.0 : 0.0;
    const double out_g    = get_enable_cerebellar_output() ? 1.0 : 0.0;

    const bool vis_cf_ok = del_vis.valid && (del_vis.eyes_open_env > 0.2)
        && ((1.0 - burst_env) > 0.5) && ((1.0 - del_vis.sacc_blank) > 0.5);
    out_cb.cf_slip_H = vis_cf_ok
        ? 0.5 * (del_vis.est_R_EH[0] * del_vis.ret_slip_E[0] + del_vis.est_R_EH[1] * del_vis.ret_slip_E[1])
        : SimTK::Vec3(0.0);

    double w_pc_sq = 0.0, w_bs_sq = 0.0;
    for (int s = 0; s < 2; ++s) {
        double b[3][3] = {{0.0}};
        double el2_sq_s = 0.0;
        for (int j = 0; j < 3; ++j) {
            b[0][j] = grc_sv[s][0][j];
            b[1][j] = grc_sv[s][0][j] - grc_sv[s][1][j];
            b[2][j] = grc_sv[s][1][j] - grc_sv[s][2][j];
            for (int k = 0; k < 3; ++k) {
                el2_sq_s += el2_sv[s][k][j] * el2_sv[s][k][j];
                out_cb.d_grc[s][k][j] = (u_in[s][j] - grc_sv[s][k][j]) / kTauGrc[k];
                out_cb.d_el1[s][k][j] = (b[k][j] - el1_sv[s][k][j]) / tau_p;
                out_cb.d_el2[s][k][j] = (el1_sv[s][k][j] - el2_sv[s][k][j]) / tau_p;
            }
        }
        const double denom = 0.04 + el2_sq_s;
        SimTK::Vec3 pc_s(0.0), bs_s(0.0);
        for (int k = 0; k < 3; ++k) {
            double R[3][3] = {{0.0}};
            if (vis_cf_ok) {
                for (int i = 0; i < 3; ++i)
                    for (int j = 0; j < 3; ++j)
                        R[i][j] = k_teach * (out_cb.cf_slip_H[i] * el2_sv[s][k][j]) / denom;
                clampMatrixFrobenius(R, 6.0);
            }
            double dW_pc[3][3] = {{0.0}}, dW_bs[3][3] = {{0.0}};
            for (int i = 0; i < 3; ++i) {
                for (int j = 0; j < 3; ++j) {
                    const double wp = w_pc_sv[s][k][i][j];
                    const double wb = w_bs_sv[s][k][i][j];
                    dW_pc[i][j] = (plast / tau_c) * R[i][j] - (cons / tau_cons) * wp;
                    dW_bs[i][j] = (cons / tau_cons) * wp;
                }
            }
            projectMatrixFrobeniusBound(w_pc_sv[s][k], dW_pc, w_lim);
            projectMatrixFrobeniusBound(w_bs_sv[s][k], dW_bs, w_lim);
            for (int i = 0; i < 3; ++i) {
                for (int j = 0; j < 3; ++j) {
                    const double wp = w_pc_sv[s][k][i][j];
                    const double wb = w_bs_sv[s][k][i][j];
                    out_cb.d_w_pc[s][k][i][j] = dW_pc[i][j];
                    out_cb.d_w_bs[s][k][i][j] = dW_bs[i][j];
                    w_pc_sq += wp * wp;
                    w_bs_sq += wb * wb;
                    pc_s[i] += out_g * wp * b[k][j];
                    bs_s[i] += wb * b[k][j];
                }
            }
        }
        if (s == 0) {
            out_cb.pc_avor_delta_H = pc_s;
            out_cb.bs_avor_delta_H = bs_s;
        } else {
            out_cb.pc_tvor_delta_H = pc_s;
            out_cb.bs_tvor_delta_H = bs_s;
        }
    }
    out_cb.w_pc_norm      = std::sqrt(w_pc_sq);
    out_cb.w_bs_norm      = std::sqrt(w_bs_sq);
    out_cb.pc_total_out_H = out_cb.pc_avor_delta_H + out_cb.pc_tvor_delta_H;
    out_cb.bs_total_out_H = out_cb.bs_avor_delta_H + out_cb.bs_tvor_delta_H;
    out_cb.total_out_H    = out_cb.pc_total_out_H  + out_cb.bs_total_out_H;
}

void FixationController::evaluateVestibularNucleiVorCorCompartment(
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
    OculomotorNuclei::VestibularNucleiVorCorPort& out_vn) const
{
    // [Compartment 7: Medial & Superior Vestibular Nuclei (MVN/SVN) + MLF + Ascending Cervical COR]
    out_vn.pvp_gate = get_enable_avor_pvp_gating()
        ? (1.0 / (1.0 + std::pow(burst_port.omega_burst_conj_H.norm() / 2.5, 2)))
        : 1.0;

    const double td_avor = std::max(0.0, get_tau_avor_delay()) + tau_eff_tot + cached_eom_tau_act;
    const double td_tvor = std::max(0.0, get_tau_tvor_delay()) + tau_eff_tot + cached_eom_tau_act;
    const double al_avor = std::clamp(get_alpha_lead_avor(), 0.0, 0.50);
    const double al_tvor = std::clamp(get_alpha_lead_tvor(), 0.0, 0.50);
    for (int i = 0; i < 3; ++i) {
        double tp_a = tau_pole_base, tp_t = tau_pole_base;
        out_vn.vest_avor_lead_H[i] = evalFractionalLeadScalar(
            vest_avor_H[i], 0.0, avor_lead_sv[i], td_avor, tau_pole_base, al_avor, tp_a);
        out_vn.hvel_tvor_lead_H[i] = evalFractionalLeadScalar(
            hvel_tvor_H[i], 0.0, tvor_lead_sv[i], td_tvor, tau_pole_base, al_tvor, tp_t);
    }

    const double cor_canal_cancel = std::clamp(get_K_avor(), 0.0, 1.0);
    out_vn.om_cor_H = -get_K_cor() * (neck_cor_H - cor_canal_cancel * vest_cor_H);

    const double k_vor     = get_K_avor() * out_vn.pvp_gate;
    const double k_vor_tor = std::clamp(get_avor_torsion_gain(), 0.0, 1.0);
    const double k_tvor    = get_K_tvor() * out_vn.pvp_gate;

    out_vn.avor_conj_H = SimTK::Vec3(0.0);
    out_vn.tvor_conj_H = SimTK::Vec3(0.0);
    for (int e = 0; e < 2; ++e) {
        const EyePlantCache& ec = eye_cache[e];
        const SimTK::Vec3 g_e = est_gaze_H[e];

        const SimTK::Vec3 om_vor_full  = -k_vor * out_vn.vest_avor_lead_H
            + out_vn.pvp_gate * (cb_adapt.pc_avor_delta_H + cb_adapt.bs_avor_delta_H);
        const SimTK::Vec3 om_vor_axial = (~g_e * om_vor_full) * g_e;
        out_vn.om_avor_H[e] = (om_vor_full - om_vor_axial) + k_vor_tor * om_vor_axial;

        const SimTK::Vec3 v_orbit_H = out_vn.hvel_tvor_lead_H + (vest_tvor_H % ec.orbit_pos_H);
        out_vn.om_tvor_H[e] = k_tvor * inv_depth_hat * (v_orbit_H % g_e)
            + out_vn.pvp_gate * (cb_adapt.pc_tvor_delta_H + cb_adapt.bs_tvor_delta_H);

        out_vn.avor_conj_H += 0.5 * out_vn.om_avor_H[e];
        out_vn.tvor_conj_H += 0.5 * out_vn.om_tvor_H[e];
    }
}

void FixationController::evaluateNphIncIntegratorCompartment(
    double eyes_gate,
    double verg_angle_now,
    const OculomotorNuclei::CerebellarFlocculusObserverPort& floc_port,
    const OculomotorNuclei::SupraoculomotorVergenceDepthPort& soa_port,
    const OculomotorNuclei::PprfRimlfBurstGeneratorPort& burst_port,
    const OculomotorNuclei::VestibularNucleiVorCorPort& vn_port,
    OculomotorNuclei::NphIncNeuralIntegratorPort& io_ni) const
{
    // [Compartment 8: Nucleus Prepositus Hypoglossi (NPH) & Interstitial Nucleus of Cajal (INC)]
    // Integrates spatial reflex/pursuit velocities on SO(3), enforces Donders/Listing L2 plane
    // torsional constraint, and synthesizes Robinson's Pulse + Antagonist-Braking-Slide + Step torque.
    const double tau_ni = std::max(0.5, get_tau_neural_integrator());
    const double tau_sl = std::max(0.008, get_tau_slide());
    const double k_list = std::max(0.0, get_K_listing_plane());
    const SimTK::Vec3 sag_up_H = (interocular_axis_H % primary_gaze_H).normalize();

    for (int e = 0; e < 2; ++e) {
        const EyePlantCache& ec = eye_cache[e];
        const double verg_sign = (e == 0) ? +1.0 : -1.0;
        const SimTK::Vec3 om_pursuit_e = eyes_gate * floc_port.pursuit_vel_H[e];
        const SimTK::Vec3 xi_visual_e  = eyes_gate * (
            burst_port.omega_burst_conj_H + burst_port.omega_foveal_conj_H + verg_sign * soa_port.omega_verg_half_H);

        const double temporal_sign = (e == 0) ? -1.0 : +1.0;
        const double l2_tilt = temporal_sign * get_listing_L2_vergence_tilt() * verg_angle_now;
        const SimTK::Vec3 n_L2_H = expSO3(l2_tilt * sag_up_H) * primary_gaze_H;
        const double listing_viol = ~io_ni.ni_xi_H[e] * n_L2_H;
        const SimTK::Vec3 xi_listing_restore = -k_list * listing_viol * n_L2_H;

        const SimTK::Vec3 om_spatial_e = vn_port.om_avor_H[e] + vn_port.om_tvor_H[e] + vn_port.om_cor_H + om_pursuit_e;
        const SimTK::Vec3 xi_dot_cmd = dexpInvSO3(io_ni.ni_xi_H[e], om_spatial_e) + xi_visual_e + xi_listing_restore;

        const double xi_norm = io_ni.ni_xi_H[e].norm();
        SimTK::Vec3 rom_bleed(0.0);
        if (xi_norm > 0.68) {
            rom_bleed = -25.0 * ((xi_norm - 0.68) / xi_norm) * io_ni.ni_xi_H[e];
        }

        io_ni.d_ni_xi_dt[e]  = xi_dot_cmd - (1.0 / tau_ni) * io_ni.ni_xi_H[e] + rom_bleed;
        io_ni.omega_cmd_H[e] = dexpSO3(io_ni.ni_xi_H[e], xi_dot_cmd);
        io_ni.d_slide_dt[e]  = (io_ni.omega_cmd_H[e] - io_ni.slide_H[e]) / tau_sl;

        const double xi2 = io_ni.ni_xi_H[e].normSqr();
        const SimTK::Vec3 q_ni = ec.J_omega_inv_0 * io_ni.ni_xi_H[e];
        SimTK::Vec3 tau_quad_q(0.0);
        for (int k = 0; k < 3; ++k) tau_quad_q += (q_ni[k] * q_ni[k]) * ec.tau_quad_q_cols[k];
        const SimTK::Vec3 tau_asym_H = (~ec.J_omega_inv_0) * tau_quad_q;
        const SimTK::Vec3 tau_step = ec.tau_bias_H + 1.00 * ((ec.K_plant_H * io_ni.ni_xi_H[e]) + xi2 * (ec.K_cubic_H * io_ni.ni_xi_H[e]) + tau_asym_H);
        const SimTK::Vec3 tau_pulse = std::clamp(get_K_ocular_pulse(), 0.40, 1.80) * (ec.B_plant_H * io_ni.omega_cmd_H[e]);
        const SimTK::Vec3 tau_slide = std::clamp(get_K_ocular_slide(), 0.10, 1.50) * (ec.B_plant_H * (io_ni.omega_cmd_H[e] - io_ni.slide_H[e]));
        const SimTK::Vec3 tau_damp  = 0.22 * (ec.B_plant_H * (io_ni.omega_cmd_H[e] - floc_port.est_omega_H[e]));
        io_ni.tau_des_H[e] = tau_step + tau_pulse + tau_slide + tau_damp;
    }
}

void FixationController::evaluateOculomotorNuclei346PoolCompartment(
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
    OculomotorNuclei::OculomotorNuclei346PoolPort& out_pool) const
{
    // [Compartment 9: Cranial Oculomotor, Trochlear & Abducens Nuclei (CN III, IV, VI)]
    // Recruits agonist/antagonist EOM pools via QP-free Sherrington reciprocal innervation and
    // applies fractional burst-tonic motoneuron phase lead before efferent axonal + EMD delay.
    const double tau_mot_lag = tau_eff_tot + cached_eom_tau_act;
    for (int e = 0; e < 2; ++e) {
        const EyePlantCache& ec = eye_cache[e];
        double u_alloc[6] = {0.0};
        allocateEyeMuscles(e, floc_port.est_xi_H[e], floc_port.est_omega_H[e], ni_port.tau_des_H[e], opn_release, u_alloc);
        for (int m = 0; m < 6; ++m) {
            out_pool.u_mn_target[e][m] = u_alloc[m];
            const double u0_m = (m < static_cast<int>(ec.u0_tonus.size())) ? ec.u0_tonus[m] : 0.06;
            const double u_lo = (m < static_cast<int>(ec.u_min.size())) ? ec.u_min[m] : 0.01;
            double tp_unused = tau_pole_base;
            const double u_ld = evalFractionalLeadScalar(
                mn_u_sv[e][m], u0_m, eom_lead_sv[e][m], tau_mot_lag, tau_pole_base, alpha_mot, tp_unused);
            out_pool.u_efferent_lead[e][m] = std::clamp(u_ld, u_lo, 1.0);
            out_pool.gamma_dyn_pps[e][m]   = std::clamp(100.0 * k_fusi * gdyn_sv[e][m], 0.0, 100.0);
            out_pool.gamma_stat_pps[e][m]  = std::clamp(100.0 * k_fusi * gstat_sv[e][m], 0.0, 100.0);
        }
    }
}

void FixationController::evaluateOcularCore(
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
    double out_u_target[2][6]) const
{
    initializeEyeGeometry(state);
    for (int e = 0; e < 2; ++e) {
        out_tau_des_H[e] = SimTK::Vec3(0.0);
        out_ni_dot_H[e] = SimTK::Vec3(0.0);
        out_slide_dot_H[e] = SimTK::Vec3(0.0);
        out_obs_xi_dot_H[e] = SimTK::Vec3(0.0);
        out_obs_om_dot_H[e] = SimTK::Vec3(0.0);
        out_ret_err_filt_dot_E[e] = SimTK::Vec3(0.0);
        out_ret_slip_filt_dot_E[e] = SimTK::Vec3(0.0);
        out_pursuit_vel_dot_H[e] = SimTK::Vec3(0.0);
        for (int m = 0; m < 6; ++m) {
            out_u_target[e][m] = (m < static_cast<int>(eye_cache[e].u0_tonus.size())) ? eye_cache[e].u0_tonus[m] : 0.06;
        }
    }
    out_inv_depth_dot = 0.0;
    out_eyes_gate_dot = 0.0;
    out_burst_gate_dot = 0.0;

    if (!cached_skull || !eye_cache[0].body || !eye_cache[1].body || !sv_inv_depth) return;

    const double t_now = state.getTime();
    const bool use_noise = get_enable_sensor_noise() && (get_noise_scale() > 1e-9);
    const double n_scale = use_noise ? std::max(0.0, get_noise_scale()) : 0.0;
    if (use_noise) {
        noise_bank.ensureCapacity(t_now, get_noise_seed());
    }

    // Load internal neural state variables into compartment port buffers (strictly zero plant ground truth)
    OculomotorNuclei::RetinaOpticNerveCnIiPort          cn2_port;
    OculomotorNuclei::TrigeminalV1EomProprioceptionPort cnv1_port;
    OculomotorNuclei::CerebellarFlocculusObserverPort   floc_port;
    OculomotorNuclei::SupraoculomotorVergenceDepthPort  soa_port;
    OculomotorNuclei::SuperiorColliculusOpnPort         sc_port;
    OculomotorNuclei::PprfRimlfBurstGeneratorPort       burst_port;
    OculomotorNuclei::VestibularNucleiVorCorPort        vn_port;
    OculomotorNuclei::NphIncNeuralIntegratorPort        ni_port;
    OculomotorNuclei::OculomotorNuclei346PoolPort       pool_port;
    OculomotorNuclei::FloccularAdaptiveCircuitPort      cb_adapt_port;

    double cb_grc_sv[2][3][3]     = {{{0.0}}};
    double cb_el1_sv[2][3][3]     = {{{0.0}}};
    double cb_el2_sv[2][3][3]     = {{{0.0}}};
    double cb_w_pc_sv[2][3][3][3] = {{{{0.0}}}};
    double cb_w_bs_sv[2][3][3][3] = {{{{0.0}}}};
    if (get_enable_cerebellar_adaptation() && cb_adapt_states_allocated && sv_cb_grc[0][0][0] && sv_cb_w_pc[0][0][0][0]) {
        for (int s = 0; s < 2; ++s) {
            for (int k = 0; k < 3; ++k) {
                for (int i = 0; i < 3; ++i) {
                    cb_grc_sv[s][k][i] = sv_cb_grc[s][k][i]->getValue(state);
                    cb_el1_sv[s][k][i] = sv_cb_el1[s][k][i]->getValue(state);
                    cb_el2_sv[s][k][i] = sv_cb_el2[s][k][i]->getValue(state);
                    for (int j = 0; j < 3; ++j) {
                        cb_w_pc_sv[s][k][i][j] = sv_cb_w_pc[s][k][i][j]->getValue(state);
                        cb_w_bs_sv[s][k][i][j] = sv_cb_w_bs[s][k][i][j]->getValue(state);
                    }
                }
            }
        }
    }

    double mn_u_sv[2][6]     = {{0.0}};
    double eom_lead_sv[2][6] = {{0.0}};
    double gdyn_sv[2][6]     = {{0.0}};
    double gstat_sv[2][6]    = {{0.0}};
    for (int e = 0; e < 2; ++e) {
        for (int i = 0; i < 3; ++i) {
            ni_port.ni_xi_H[e][i]        = sv_ni_xi[e][i]->getValue(state);
            ni_port.slide_H[e][i]        = sv_slide[e][i]->getValue(state);
            floc_port.est_xi_H[e][i]     = sv_obs_xi[e][i]->getValue(state);
            floc_port.est_xi_ret_H[e][i] = sv_obs_xi_ret[e][i]->getValue(state);
            floc_port.est_omega_H[e][i]  = sv_obs_om[e][i]->getValue(state);
            floc_port.pursuit_vel_H[e][i] = sv_pursuit_vel_H[e][i]->getValue(state);
        }
        floc_port.est_R_EH[e]     = expSO3(floc_port.est_xi_H[e])     * eye_cache[e].R_E0_H;
        floc_port.est_ret_R_EH[e] = expSO3(floc_port.est_xi_ret_H[e]) * eye_cache[e].R_E0_H;
        floc_port.est_gaze_H[e]   = floc_port.est_R_EH[e] * eye_cache[e].fovea_dir_E;
        if (floc_port.est_gaze_H[e].normSqr() > 1e-12) floc_port.est_gaze_H[e] = floc_port.est_gaze_H[e].normalize();

        for (int m = 0; m < 6; ++m) {
            mn_u_sv[e][m]     = sv_mn_u[e][m]->getValue(state);
            eom_lead_sv[e][m] = sv_eom_lead[e][m]->getValue(state);
            gdyn_sv[e][m]     = eye_cache[e].sv_gamma_dyn[m]->getValue(state);
            gstat_sv[e][m]    = eye_cache[e].sv_gamma_stat[m]->getValue(state);
        }
    }
    double avor_lead_sv[3] = {0.0}, tvor_lead_sv[3] = {0.0};
    for (int i = 0; i < 3; ++i) {
        avor_lead_sv[i] = sv_avor_lead[i]->getValue(state);
        tvor_lead_sv[i] = sv_tvor_lead[i]->getValue(state);
        soa_port.par_slip_H[i]  = sv_par_slip[i]->getValue(state);
        soa_port.par_basis_H[i] = sv_par_basis[i]->getValue(state);
    }
    soa_port.inv_depth_hat = std::clamp(sv_inv_depth->getValue(state), 0.0, 8.0);
    sc_port.burst_env      = std::clamp(sv_burst_gate->getValue(state), 0.0, 1.0);

    const double k_fusi = get_enable_eom_fusimotor() ? std::clamp(get_K_eom_gamma(), 0.0, 1.0) : 0.0;

    // 1. Peripheral Sensory Organs: Retina (CN II) & Trigeminal EOM Spindles (CN V1)
    transduceRetinaCnIiOrgan(state, t_now, use_noise, n_scale, cn2_port);
    transduceTrigeminalV1SpindleOrgan(state, k_fusi, gstat_sv, floc_port.est_xi_H, floc_port.est_omega_H, cnv1_port);

    // 2. Ascending Vestibular (CN VIII), Cerebellar Observer, & Cervical Spindle Streams from Neck Controller
    SimTK::Vec3 vest_omega_H(0.0), neck_omega_H(0.0), head_vel_H(0.0), est_pos_W(0.0), mahony_rot_vec(0.0);
    SimTK::Mat33 est_R_HW = baseline_R_HW;
    if (hn_mahony_rot_out) {
        try {
            mahony_rot_vec = hn_mahony_rot_out->getValue(state);
            est_R_HW = expSO3(mahony_rot_vec) * baseline_R_HW;
        } catch (...) {}
    }
    if (hn_obs_pos_out) {
        try { est_pos_W = hn_obs_pos_out->getValue(state); } catch (...) {}
    }
    if (hn_vest_omega_out) {
        try { vest_omega_H = hn_vest_omega_out->getValue(state); } catch (...) {}
    }
    if (hn_neck_omega_out) {
        try { neck_omega_H = (~baseline_R_TH) * hn_neck_omega_out->getValue(state); } catch (...) {}
    }
    if (hn_obs_vel_out) {
        try { head_vel_H = (~est_R_HW) * hn_obs_vel_out->getValue(state); } catch (...) {}
    }
    last_vest_omega_H = vest_omega_H;
    last_head_vel_H = head_vel_H;
    last_mahony_rot_vec = mahony_rot_vec;

    SimTK::Vec3 vest_omega_ret_H(0.0), head_vel_ret_H(0.0), head_rot_ret(0.0);
    for (int i = 0; i < 3; ++i) {
        vest_omega_ret_H[i] = sv_vest_ret[i]->getValue(state);
        head_vel_ret_H[i]   = sv_hvel_ret[i]->getValue(state);
        head_rot_ret[i]     = sv_head_rot_ret[i]->getValue(state);
    }
    const SimTK::Mat33 est_R_HW_ret = expSO3(head_rot_ret) * baseline_R_HW;

    const double tau_ret       = std::max(0.002, get_tau_retinal_filter());
    const double tau_eff_tot   = std::max(0.0, get_tau_eom_motor_delay()) + std::max(0.0, get_tau_eom_emd());
    const double tau_pole_base = std::clamp(get_tau_ocular_lead_pole(), 0.0020, 0.0500);
    const double alpha_mot     = std::clamp(get_alpha_lead_eom_motor(), 0.0, 0.50);

    // Pre-compute outgoing CN III/IV/VI efferent lead & fusimotor streams for axonal delay buffer
    const double tau_mot_lag = tau_eff_tot + cached_eom_tau_act;
    double cur_motor_comp[2][6] = {{0.0}};
    double cur_gdyn_pps[2][6]   = {{0.0}};
    double cur_gstat_pps[2][6]  = {{0.0}};
    for (int e = 0; e < 2; ++e) {
        const EyePlantCache& ec = eye_cache[e];
        for (int m = 0; m < 6; ++m) {
            const double u0_m = (m < static_cast<int>(ec.u0_tonus.size())) ? ec.u0_tonus[m] : 0.06;
            const double u_lo = (m < static_cast<int>(ec.u_min.size())) ? ec.u_min[m] : 0.01;
            double tp_unused = tau_pole_base;
            const double u_ld = evalFractionalLeadScalar(
                mn_u_sv[e][m], u0_m, eom_lead_sv[e][m], tau_mot_lag, tau_pole_base, alpha_mot, tp_unused);
            cur_motor_comp[e][m] = std::clamp(u_ld, u_lo, 1.0);
            cur_gdyn_pps[e][m]   = std::clamp(100.0 * k_fusi * gdyn_sv[e][m], 0.0, 100.0);
            cur_gstat_pps[e][m]  = std::clamp(100.0 * k_fusi * gstat_sv[e][m], 0.0, 100.0);
        }
    }

    // 3. Push Monotonic Axonal Delay Ring Buffer & Sample Anatomical Tract Delays
    while (!history.empty() && history.back().first > t_now + 1e-9) {
        history.pop_back();
    }
    if (history.empty() || t_now > history.back().first + 3.5e-4) {
        OcularHistoryRecord rec;
        rec.valid = true;
        for (int e = 0; e < 2; ++e) {
            rec.ret_err_E[e]      = cn2_port.filt_foveal_err_E[e];
            rec.ret_slip_E[e]     = cn2_port.filt_optic_slip_E[e];
            rec.vis_up_E[e]       = cn2_port.raw_horizon_up_E[e];
            rec.est_R_EH[e]       = floc_port.est_ret_R_EH[e];
            rec.est_omega_EH_H[e] = floc_port.est_omega_H[e];
            rec.eom_prop_xi_H[e]  = cnv1_port.decoded_xi_H[e];
            rec.eom_prop_om_H[e]  = cnv1_port.decoded_omega_H[e];
            rec.eom_prop_valid[e] = cnv1_port.spindle_valid[e];
            for (int m = 0; m < 6; ++m) {
                rec.eom_motor_comp[e][m] = cur_motor_comp[e][m];
                rec.eom_gdyn_pps[e][m]   = cur_gdyn_pps[e][m];
                rec.eom_gstat_pps[e][m]  = cur_gstat_pps[e][m];
            }
        }
        rec.est_R_HW         = est_R_HW;
        rec.est_R_HW_ret     = est_R_HW_ret;
        rec.est_pos_W        = est_pos_W;
        rec.vest_omega_H     = vest_omega_H;
        rec.vest_omega_ret_H = vest_omega_ret_H;
        rec.neck_omega_H     = neck_omega_H;
        rec.head_vel_H       = head_vel_H;
        rec.head_vel_ret_H   = head_vel_ret_H;
        rec.eyes_open_env = cn2_port.eyes_open_gate;
        rec.sacc_blank    = sc_port.burst_env;
        history.emplace_back(t_now, rec);
        while (history.size() > 1400 && (t_now - history.front().first) > 0.45) {
            history.pop_front();
        }
    }

    const double tau_vis_s  = std::max(0.0, get_tau_visual_delay());
    const double tau_sacc_s = tau_vis_s + std::max(0.0, get_tau_saccade_extra_delay());
    const OcularHistoryRecord del_vis  = sampleHistory(t_now, tau_vis_s);
    const OcularHistoryRecord del_sacc = sampleHistory(t_now, tau_sacc_s);
    const OcularHistoryRecord del_avor = sampleHistory(t_now, get_tau_avor_delay());
    const OcularHistoryRecord del_tvor = sampleHistory(t_now, get_tau_tvor_delay());
    const OcularHistoryRecord del_cor  = sampleHistory(t_now, get_tau_cor_delay());
    const OcularHistoryRecord del_prop = sampleHistory(t_now, get_tau_eom_prop_delay());

    const SimTK::Vec3 vest_avor_H = del_avor.valid ? del_avor.vest_omega_H : vest_omega_H;
    const SimTK::Vec3 vest_tvor_H = del_tvor.valid ? del_tvor.vest_omega_H : vest_omega_H;
    const SimTK::Vec3 hvel_tvor_H = del_tvor.valid ? del_tvor.head_vel_H   : head_vel_H;
    const SimTK::Vec3 neck_cor_H  = del_cor.valid  ? del_cor.neck_omega_H  : neck_omega_H;
    const SimTK::Vec3 vest_cor_H  = del_cor.valid  ? del_cor.vest_omega_H  : vest_omega_H;

    // 4. Execute Central Brain Compartments (3..9) — Strictly Sensor-Driven, Zero SimTK::State!
    evaluateSoaDepthAndVergenceCompartment(
        cn2_port.eyes_open_gate, sc_port.burst_env, floc_port.est_gaze_H, del_vis, soa_port);

    evaluateSuperiorColliculusOpnCompartment(
        tau_vis_s, tau_sacc_s, soa_port.vergence_angle_rad, est_R_HW, est_pos_W,
        soa_port.inv_depth_hat, ni_port.ni_xi_H, floc_port.pursuit_vel_H, del_vis, del_sacc, sc_port);

    evaluateFlocculusPursuitAndObserverCompartment(
        sc_port.burst_env, soa_port.inv_depth_hat, tau_eff_tot, alpha_mot, tau_ret,
        ni_port.ni_xi_H, del_vis, del_prop, floc_port, soa_port, sc_port);

    evaluatePprfRimlfBurstCompartment(sc_port, burst_port);

    evaluateFloccularAdaptiveCircuit(
        sc_port.burst_env, soa_port.inv_depth_hat, vest_avor_H, hvel_tvor_H,
        floc_port.est_gaze_H, del_vis, cb_grc_sv, cb_el1_sv, cb_el2_sv, cb_w_pc_sv, cb_w_bs_sv, cb_adapt_port);

    evaluateVestibularNucleiVorCorCompartment(
        tau_eff_tot, tau_pole_base, soa_port.inv_depth_hat,
        vest_avor_H, vest_tvor_H, hvel_tvor_H, neck_cor_H, vest_cor_H,
        avor_lead_sv, tvor_lead_sv, floc_port.est_gaze_H, burst_port, cb_adapt_port, vn_port);

    evaluateNphIncIntegratorCompartment(
        cn2_port.eyes_open_gate, soa_port.vergence_angle_rad,
        floc_port, soa_port, burst_port, vn_port, ni_port);

    evaluateOculomotorNuclei346PoolCompartment(
        sc_port.opn_release, tau_eff_tot, tau_pole_base, alpha_mot, k_fusi,
        mn_u_sv, eom_lead_sv, gdyn_sv, gstat_sv, floc_port, ni_port, pool_port);

    // 5. Snapshot All 9 Neuroanatomical Compartment Ports & Export State Derivatives
    port_cn2_retina_state      = cn2_port;
    port_cnv1_trigeminal_state = cnv1_port;
    port_cb_flocculus_state    = floc_port;
    port_soa_vergence_state    = soa_port;
    port_sc_opn_state          = sc_port;
    port_pprf_rimlf_state      = burst_port;
    port_mvn_svn_state         = vn_port;
    port_nph_inc_state         = ni_port;
    port_cn346_pool_state      = pool_port;
    port_cb_adapt_state        = cb_adapt_port;

    for (int e = 0; e < 2; ++e) {
        out_tau_des_H[e]          = ni_port.tau_des_H[e];
        out_ni_dot_H[e]           = ni_port.d_ni_xi_dt[e];
        out_slide_dot_H[e]        = ni_port.d_slide_dt[e];
        out_obs_xi_dot_H[e]       = floc_port.d_est_xi_dt[e];
        out_obs_om_dot_H[e]       = floc_port.d_est_omega_dt[e];
        out_ret_err_filt_dot_E[e] = cn2_port.d_filt_err_dt_E[e];
        out_ret_slip_filt_dot_E[e] = cn2_port.d_filt_slip_dt_E[e];
        out_pursuit_vel_dot_H[e]  = floc_port.d_pursuit_vel_dt[e];
        for (int m = 0; m < 6; ++m) {
            out_u_target[e][m] = pool_port.u_mn_target[e][m];
        }
    }
    out_inv_depth_dot  = soa_port.d_inv_depth_dt;
    out_eyes_gate_dot  = cn2_port.d_eyes_open_gate_dt;
    out_burst_gate_dot = sc_port.d_burst_env_dt;

    dbg_last_avor_omega_H = vn_port.avor_conj_H;
    dbg_last_tvor_omega_H = vn_port.tvor_conj_H;
    dbg_last_cor_omega_H  = vn_port.om_cor_H;
}

void FixationController::computeStateVariableDerivatives(const SimTK::State& state) const {
    if (!isEnabled()) {
        // Zero all local state variable derivatives cleanly in O(1) when controller is disabled
        if (!sv_inv_depth) {
            static const char* kEyeTag[2] = {"R", "L"};
            static const char* kAx[3] = {"x", "y", "z"};
            for (int e = 0; e < 2; ++e) {
                const std::string et(kEyeTag[e]);
                for (int i = 0; i < 3; ++i) {
                    const std::string ax(kAx[i]);
                    sv_ni_xi[e][i]         = traverseToStateVariable("ni_xi_" + et + "_" + ax);
                    sv_slide[e][i]         = traverseToStateVariable("slide_" + et + "_" + ax);
                    sv_obs_xi[e][i]        = traverseToStateVariable("obs_xi_" + et + "_" + ax);
                    sv_obs_xi_ret[e][i]    = traverseToStateVariable("obs_xi_ret_" + et + "_" + ax);
                    sv_obs_om[e][i]        = traverseToStateVariable("obs_om_" + et + "_" + ax);
                    sv_ret_err_E[e][i]     = traverseToStateVariable("ret_err_" + et + "_" + ax);
                    sv_ret_slip_E[e][i]    = traverseToStateVariable("ret_slip_" + et + "_" + ax);
                    sv_pursuit_vel_H[e][i] = traverseToStateVariable("pursuit_vel_" + et + "_" + ax);
                }
                eye_cache[e].sv_gamma_dyn.assign(6, nullptr);
                eye_cache[e].sv_gamma_stat.assign(6, nullptr);
                for (int m = 0; m < 6; ++m) {
                    sv_mn_u[e][m] = traverseToStateVariable("mn_u_" + et + "_" + std::to_string(m));
                    sv_eom_lead[e][m] = traverseToStateVariable("eom_lead_" + et + "_" + std::to_string(m));
                    eye_cache[e].sv_gamma_dyn[m]  = traverseToStateVariable("eom_gdyn_" + et + "_" + std::to_string(m));
                    eye_cache[e].sv_gamma_stat[m] = traverseToStateVariable("eom_gstat_" + et + "_" + std::to_string(m));
                }
            }
            for (int i = 0; i < 3; ++i) {
                sv_avor_lead[i] = traverseToStateVariable(std::string("avor_lead_") + kAx[i]);
                sv_tvor_lead[i] = traverseToStateVariable(std::string("tvor_lead_") + kAx[i]);
                sv_vest_ret[i] = traverseToStateVariable(std::string("vest_ret_") + kAx[i]);
                sv_hvel_ret[i] = traverseToStateVariable(std::string("hvel_ret_") + kAx[i]);
                sv_head_rot_ret[i] = traverseToStateVariable(std::string("head_rot_ret_") + kAx[i]);
                sv_par_slip[i] = traverseToStateVariable(std::string("par_slip_") + kAx[i]);
                sv_par_basis[i] = traverseToStateVariable(std::string("par_basis_") + kAx[i]);
            }
            sv_inv_depth  = traverseToStateVariable("est_inv_depth");
            sv_eyes_gate  = traverseToStateVariable("eyes_open_env");
            sv_burst_gate = traverseToStateVariable("saccade_burst_env");
        }
        for (int e = 0; e < 2; ++e) {
            for (int i = 0; i < 3; ++i) {
                sv_ni_xi[e][i]->setDerivative(state, 0.0);
                sv_slide[e][i]->setDerivative(state, 0.0);
                sv_obs_xi[e][i]->setDerivative(state, 0.0);
                sv_obs_xi_ret[e][i]->setDerivative(state, 0.0);
                sv_obs_om[e][i]->setDerivative(state, 0.0);
                sv_ret_err_E[e][i]->setDerivative(state, 0.0);
                sv_ret_slip_E[e][i]->setDerivative(state, 0.0);
                sv_pursuit_vel_H[e][i]->setDerivative(state, 0.0);
            }
            for (int m = 0; m < 6; ++m) {
                sv_mn_u[e][m]->setDerivative(state, 0.0);
                sv_eom_lead[e][m]->setDerivative(state, 0.0);
                eye_cache[e].sv_gamma_dyn[m]->setDerivative(state, 0.0);
                eye_cache[e].sv_gamma_stat[m]->setDerivative(state, 0.0);
            }
        }
        for (int i = 0; i < 3; ++i) {
            sv_avor_lead[i]->setDerivative(state, 0.0);
            sv_tvor_lead[i]->setDerivative(state, 0.0);
            sv_vest_ret[i]->setDerivative(state, 0.0);
            sv_hvel_ret[i]->setDerivative(state, 0.0);
            sv_head_rot_ret[i]->setDerivative(state, 0.0);
            sv_par_slip[i]->setDerivative(state, 0.0);
            sv_par_basis[i]->setDerivative(state, 0.0);
        }
        sv_inv_depth->setDerivative(state, 0.0);
        sv_eyes_gate->setDerivative(state, 0.0);
        sv_burst_gate->setDerivative(state, 0.0);
        if (cb_adapt_states_allocated) {
            static const char* kCbAx[3] = {"x", "y", "z"};
            for (int s = 0; s < 2; ++s) {
                const std::string st_tag = std::to_string(s);
                for (int k = 0; k < 3; ++k) {
                    const std::string sk = st_tag + "_" + std::to_string(k) + "_";
                    for (int i = 0; i < 3; ++i) {
                        const std::string ax(kCbAx[i]);
                        if (!sv_cb_grc[s][k][i]) {
                            sv_cb_grc[s][k][i] = traverseToStateVariable("cb_grc_" + sk + ax);
                            sv_cb_el1[s][k][i] = traverseToStateVariable("cb_el1_" + sk + ax);
                            sv_cb_el2[s][k][i] = traverseToStateVariable("cb_el2_" + sk + ax);
                        }
                        if (sv_cb_grc[s][k][i]) sv_cb_grc[s][k][i]->setDerivative(state, 0.0);
                        if (sv_cb_el1[s][k][i]) sv_cb_el1[s][k][i]->setDerivative(state, 0.0);
                        if (sv_cb_el2[s][k][i]) sv_cb_el2[s][k][i]->setDerivative(state, 0.0);
                        for (int j = 0; j < 3; ++j) {
                            const std::string ij = ax + kCbAx[j];
                            if (!sv_cb_w_pc[s][k][i][j]) {
                                sv_cb_w_pc[s][k][i][j] = traverseToStateVariable("cb_w_pc_" + sk + ij);
                                sv_cb_w_bs[s][k][i][j] = traverseToStateVariable("cb_w_bs_" + sk + ij);
                            }
                            if (sv_cb_w_pc[s][k][i][j]) sv_cb_w_pc[s][k][i][j]->setDerivative(state, 0.0);
                            if (sv_cb_w_bs[s][k][i][j]) sv_cb_w_bs[s][k][i][j]->setDerivative(state, 0.0);
                        }
                    }
                }
            }
        }
        return;
    }

    SimTK::Vec3 tau_des_H[2], ni_dot_H[2], slide_dot_H[2], obs_xi_dot_H[2], obs_om_dot_H[2];
    SimTK::Vec3 ret_err_dot_E[2], ret_slip_dot_E[2], pursuit_dot_H[2];
    double inv_depth_dot = 0.0, eyes_gate_dot = 0.0, burst_gate_dot = 0.0;
    double u_target[2][6] = {{0.0}};

    evaluateOcularCore(
        state,
        tau_des_H,
        ni_dot_H,
        slide_dot_H,
        obs_xi_dot_H,
        obs_om_dot_H,
        ret_err_dot_E,
        ret_slip_dot_E,
        pursuit_dot_H,
        inv_depth_dot,
        eyes_gate_dot,
        burst_gate_dot,
        u_target);

    if (!sv_inv_depth) return;

    const double tau_mn = std::max(0.001, get_tau_motoneuron_ode());
    const bool use_fusi = get_enable_eom_fusimotor();
    const double tau_eff_tot = std::max(0.0, get_tau_eom_motor_delay()) + std::max(0.0, get_tau_eom_emd());
    const double tau_pole_base = std::clamp(get_tau_ocular_lead_pole(), 0.0020, 0.0500);
    const double tp_mot = std::clamp(std::max(tau_pole_base, 0.50 * (tau_eff_tot + cached_eom_tau_act)), 0.0020, 0.1000);
    const double tau_ret_ode = std::max(0.002, get_tau_retinal_filter());
    for (int e = 0; e < 2; ++e) {
        const EyePlantCache& ec = eye_cache[e];
        for (int i = 0; i < 3; ++i) {
            sv_ni_xi[e][i]->setDerivative(state, ni_dot_H[e][i]);
            sv_slide[e][i]->setDerivative(state, slide_dot_H[e][i]);
            sv_obs_xi[e][i]->setDerivative(state, obs_xi_dot_H[e][i]);
            const double xi_cur = sv_obs_xi[e][i]->getValue(state);
            const double xi_ret = sv_obs_xi_ret[e][i]->getValue(state);
            sv_obs_xi_ret[e][i]->setDerivative(state, (xi_cur - xi_ret) / tau_ret_ode);
            sv_obs_om[e][i]->setDerivative(state, obs_om_dot_H[e][i]);
            sv_ret_err_E[e][i]->setDerivative(state, ret_err_dot_E[e][i]);
            sv_ret_slip_E[e][i]->setDerivative(state, ret_slip_dot_E[e][i]);
            sv_pursuit_vel_H[e][i]->setDerivative(state, pursuit_dot_H[e][i]);
        }
        for (int m = 0; m < 6; ++m) {
            const double u0_m = (m < static_cast<int>(ec.u0_tonus.size())) ? ec.u0_tonus[m] : 0.06;
            const double u_curr = sv_mn_u[e][m]->getValue(state);
            sv_mn_u[e][m]->setDerivative(state, (u_target[e][m] - u_curr) / tau_mn);

            const double x_ld = sv_eom_lead[e][m]->getValue(state);
            sv_eom_lead[e][m]->setDerivative(state, ((u_curr - u0_m) - x_ld) / tp_mot);

            const double gd = ec.sv_gamma_dyn[m]->getValue(state);
            const double gs = ec.sv_gamma_stat[m]->getValue(state);
            const double u_exc = std::max(0.0, u_target[e][m] - 0.02);
            ec.sv_gamma_dyn[m]->setDerivative(state, ((use_fusi ? (0.25 + 0.75 * u_exc) : 0.0) - gd) / 0.025);
            ec.sv_gamma_stat[m]->setDerivative(state, ((use_fusi ? (0.15 + 0.85 * u_exc) : 0.0) - gs) / 0.035);
        }
    }

    const OcularHistoryRecord del_avor = sampleHistory(state.getTime(), get_tau_avor_delay());
    const OcularHistoryRecord del_tvor = sampleHistory(state.getTime(), get_tau_tvor_delay());
    const SimTK::Vec3 vest_avor_H = del_avor.valid ? del_avor.vest_omega_H : SimTK::Vec3(0.0);
    const SimTK::Vec3 hvel_tvor_H = del_tvor.valid ? del_tvor.head_vel_H   : SimTK::Vec3(0.0);
    const double tp_avor = std::clamp(std::max(tau_pole_base, 0.50 * (std::max(0.0, get_tau_avor_delay()) + tau_eff_tot + cached_eom_tau_act)), 0.0020, 0.1000);
    const double tp_tvor = std::clamp(std::max(tau_pole_base, 0.50 * (std::max(0.0, get_tau_tvor_delay()) + tau_eff_tot + cached_eom_tau_act)), 0.0020, 0.1000);
    for (int i = 0; i < 3; ++i) {
        const double xl_a = sv_avor_lead[i]->getValue(state);
        sv_avor_lead[i]->setDerivative(state, (vest_avor_H[i] - xl_a) / tp_avor);
        const double xl_t = sv_tvor_lead[i]->getValue(state);
        sv_tvor_lead[i]->setDerivative(state, (hvel_tvor_H[i] - xl_t) / tp_tvor);

        sv_vest_ret[i]->setDerivative(state, (last_vest_omega_H[i] - sv_vest_ret[i]->getValue(state)) / tau_ret_ode);
        sv_hvel_ret[i]->setDerivative(state, (last_head_vel_H[i] - sv_hvel_ret[i]->getValue(state)) / tau_ret_ode);
        sv_head_rot_ret[i]->setDerivative(state, (last_mahony_rot_vec[i] - sv_head_rot_ret[i]->getValue(state)) / tau_ret_ode);
        sv_par_slip[i]->setDerivative(state, port_soa_vergence_state.d_par_slip_dt[i]);
        sv_par_basis[i]->setDerivative(state, port_soa_vergence_state.d_par_basis_dt[i]);
    }

    sv_inv_depth->setDerivative(state, inv_depth_dot);
    sv_eyes_gate->setDerivative(state, eyes_gate_dot);
    sv_burst_gate->setDerivative(state, burst_gate_dot);
    if (cb_adapt_states_allocated && sv_cb_grc[0][0][0] && sv_cb_w_pc[0][0][0][0]) {
        for (int s = 0; s < 2; ++s) {
            for (int k = 0; k < 3; ++k) {
                for (int i = 0; i < 3; ++i) {
                    sv_cb_grc[s][k][i]->setDerivative(state, port_cb_adapt_state.d_grc[s][k][i]);
                    sv_cb_el1[s][k][i]->setDerivative(state, port_cb_adapt_state.d_el1[s][k][i]);
                    sv_cb_el2[s][k][i]->setDerivative(state, port_cb_adapt_state.d_el2[s][k][i]);
                    for (int j = 0; j < 3; ++j) {
                        sv_cb_w_pc[s][k][i][j]->setDerivative(state, port_cb_adapt_state.d_w_pc[s][k][i][j]);
                        sv_cb_w_bs[s][k][i][j]->setDerivative(state, port_cb_adapt_state.d_w_bs[s][k][i][j]);
                    }
                }
            }
        }
    }
}

void FixationController::computeControls(const SimTK::State& state, SimTK::Vector& controls) const {
    if (!isEnabled()) return;

    SimTK::Vec3 tau_des_H[2], ni_dot_H[2], slide_dot_H[2], obs_xi_dot_H[2], obs_om_dot_H[2];
    SimTK::Vec3 ret_err_dot_E[2], ret_slip_dot_E[2], pursuit_dot_H[2];
    double inv_depth_dot = 0.0, eyes_gate_dot = 0.0, burst_gate_dot = 0.0;
    double u_target[2][6] = {{0.0}};

    evaluateOcularCore(
        state,
        tau_des_H,
        ni_dot_H,
        slide_dot_H,
        obs_xi_dot_H,
        obs_om_dot_H,
        ret_err_dot_E,
        ret_slip_dot_E,
        pursuit_dot_H,
        inv_depth_dot,
        eyes_gate_dot,
        burst_gate_dot,
        u_target);

    if (!sv_inv_depth) return;

    const bool use_mnoise = get_enable_sensor_noise() && (get_noise_scale() > 1e-9);
    const double n_scale  = use_mnoise ? std::max(0.0, get_noise_scale()) : 0.0;
    const double t_now    = state.getTime();
    const double tau_eff_tot = std::max(0.0, get_tau_eom_motor_delay()) + std::max(0.0, get_tau_eom_emd());
    const double tau_gam_del = std::max(0.0, get_tau_eom_gamma_delay());
    const double tau_pole_base = std::clamp(get_tau_ocular_lead_pole(), 0.0020, 0.0500);
    const double alpha_mot = std::clamp(get_alpha_lead_eom_motor(), 0.0, 0.50);
    const double k_fusi = get_enable_eom_fusimotor() ? std::clamp(get_K_eom_gamma(), 0.0, 1.0) : 0.0;

    const OcularHistoryRecord del_mot = sampleHistory(t_now, tau_eff_tot);
    const OcularHistoryRecord del_gam = sampleHistory(t_now, tau_gam_del);

    for (int e = 0; e < 2; ++e) {
        const EyePlantCache& ec = eye_cache[e];
        for (int m = 0; m < ec.num_muscles; ++m) {
            const double u0_m = (m < static_cast<int>(ec.u0_tonus.size())) ? ec.u0_tonus[m] : 0.06;
            double u_cmd = u0_m;
            if (del_mot.valid) {
                u_cmd = del_mot.eom_motor_comp[e][m];
            } else {
                const double u_mn = sv_mn_u[e][m]->getValue(state);
                const double x_ld = sv_eom_lead[e][m]->getValue(state);
                double tp_unused = tau_pole_base;
                u_cmd = evalFractionalLeadScalar(u_mn, u0_m, x_ld, tau_eff_tot + cached_eom_tau_act, tau_pole_base, alpha_mot, tp_unused);
            }

            double gd_pps = del_gam.valid
                ? del_gam.eom_gdyn_pps[e][m]
                : std::clamp(100.0 * k_fusi * ec.sv_gamma_dyn[m]->getValue(state), 0.0, 100.0);
            double gs_pps = del_gam.valid
                ? del_gam.eom_gstat_pps[e][m]
                : std::clamp(100.0 * k_fusi * ec.sv_gamma_stat[m]->getValue(state), 0.0, 100.0);

            if (use_mnoise) {
                const double sig_m = n_scale * std::hypot(0.0012, 0.025 * u_cmd);
                u_cmd += sig_m * noise_bank.eval(t_now, 12 + 6 * e + m);
            }
            u_cmd = std::clamp(u_cmd, ec.u_min[m], 1.0);

            const int n_ctrl = ec.muscles[m]->numControls();
            if (n_ctrl >= 3) {
                scratch_m_ctrl_3 = 0.0;
                scratch_m_ctrl_3[0] = u_cmd;
                scratch_m_ctrl_3[1] = gd_pps;
                scratch_m_ctrl_3[2] = gs_pps;
                ec.muscles[m]->addInControls(scratch_m_ctrl_3, controls);
            } else {
                scratch_m_ctrl_1 = 0.0;
                scratch_m_ctrl_1[0] = u_cmd;
                ec.muscles[m]->addInControls(scratch_m_ctrl_1, controls);
            }
        }
    }
}

// ============================================================================
// Stage::Velocity Outputs (Strictly Continuous State / Delayed History Readouts)
// ============================================================================
SimTK::Vec3 FixationController::getRightEyeRotvecHead(const SimTK::State& state) const {
    if (!isEnabled()) return SimTK::Vec3(0.0);
    initializeEyeGeometry(state);
    if (!sv_obs_xi[0][0]) return SimTK::Vec3(0.0);
    return SimTK::Vec3(
        sv_obs_xi[0][0]->getValue(state),
        sv_obs_xi[0][1]->getValue(state),
        sv_obs_xi[0][2]->getValue(state));
}

SimTK::Vec3 FixationController::getLeftEyeRotvecHead(const SimTK::State& state) const {
    if (!isEnabled()) return SimTK::Vec3(0.0);
    initializeEyeGeometry(state);
    if (!sv_obs_xi[1][0]) return SimTK::Vec3(0.0);
    return SimTK::Vec3(
        sv_obs_xi[1][0]->getValue(state),
        sv_obs_xi[1][1]->getValue(state),
        sv_obs_xi[1][2]->getValue(state));
}

SimTK::Vec3 FixationController::getConjugateGazeRotvecHead(const SimTK::State& state) const {
    if (!isEnabled()) return SimTK::Vec3(0.0);
    return 0.5 * (getRightEyeRotvecHead(state) + getLeftEyeRotvecHead(state));
}

SimTK::Vec3 FixationController::getConjugateEyeOmegaHead(const SimTK::State& state) const {
    if (!isEnabled()) return SimTK::Vec3(0.0);
    initializeEyeGeometry(state);
    if (!sv_obs_om[0][0] || !sv_obs_om[1][0]) return SimTK::Vec3(0.0);
    return 0.5 * SimTK::Vec3(
        sv_obs_om[0][0]->getValue(state) + sv_obs_om[1][0]->getValue(state),
        sv_obs_om[0][1]->getValue(state) + sv_obs_om[1][1]->getValue(state),
        sv_obs_om[0][2]->getValue(state) + sv_obs_om[1][2]->getValue(state));
}

SimTK::Vec3 FixationController::getDelayedEyeOmegaHead(const SimTK::State& state) const {
    if (!isEnabled()) return SimTK::Vec3(0.0);
    initializeEyeGeometry(state);
    if (!sv_eyes_gate) return SimTK::Vec3(0.0);
    const OcularHistoryRecord del_vis = sampleHistory(state.getTime(), get_tau_visual_delay());
    if (!del_vis.valid || del_vis.eyes_open_env < 1e-4) return SimTK::Vec3(0.0);
    return 0.5 * del_vis.eyes_open_env * (del_vis.est_omega_EH_H[0] + del_vis.est_omega_EH_H[1]);
}

SimTK::Vec3 FixationController::getDelayedRetinalSlipHead(const SimTK::State& state) const {
    if (!isEnabled()) return SimTK::Vec3(0.0);
    initializeEyeGeometry(state);
    if (!sv_eyes_gate) return SimTK::Vec3(0.0);
    const OcularHistoryRecord del_vis = sampleHistory(state.getTime(), get_tau_visual_delay());
    if (!del_vis.valid || del_vis.eyes_open_env < 1e-4) return SimTK::Vec3(0.0);
    return 0.5 * del_vis.eyes_open_env * (
        del_vis.est_R_EH[0] * del_vis.ret_slip_E[0] +
        del_vis.est_R_EH[1] * del_vis.ret_slip_E[1]);
}

SimTK::Vec3 FixationController::getDelayedFovealErrorHead(const SimTK::State& state) const {
    if (!isEnabled()) return SimTK::Vec3(0.0);
    initializeEyeGeometry(state);
    if (!sv_eyes_gate) return SimTK::Vec3(0.0);
    const OcularHistoryRecord del_vis = sampleHistory(state.getTime(), get_tau_visual_delay());
    if (!del_vis.valid || del_vis.eyes_open_env < 1e-4) return SimTK::Vec3(0.0);
    return 0.5 * del_vis.eyes_open_env * (
        del_vis.est_R_EH[0] * del_vis.ret_err_E[0] +
        del_vis.est_R_EH[1] * del_vis.ret_err_E[1]);
}

SimTK::Vec3 FixationController::getVisualUpHead(const SimTK::State& state) const {
    if (!isEnabled() || !get_enable_visual_horizon()) return SimTK::Vec3(0.0);
    initializeEyeGeometry(state);
    if (!sv_eyes_gate) return SimTK::Vec3(0.0);
    const OcularHistoryRecord del_vis = sampleHistory(state.getTime(), get_tau_visual_delay());
    if (!del_vis.valid || del_vis.eyes_open_env < 1e-4) return SimTK::Vec3(0.0);
    const SimTK::Vec3 up_H = 0.5 * (
        del_vis.est_R_EH[0] * del_vis.vis_up_E[0] +
        del_vis.est_R_EH[1] * del_vis.vis_up_E[1]);
    return (up_H.normSqr() > 1e-8) ? SimTK::Vec3(del_vis.eyes_open_env * up_H.normalize()) : SimTK::Vec3(0.0);
}

double FixationController::getEstimatedInvDepth(const SimTK::State& state) const {
    if (!isEnabled()) return 0.0;
    initializeEyeGeometry(state);
    return sv_inv_depth ? sv_inv_depth->getValue(state) : 0.0;
}

double FixationController::getVergenceAngleRad(const SimTK::State& state) const {
    if (!isEnabled()) return 0.0;
    initializeEyeGeometry(state);
    if (!sv_obs_xi[0][0]) return 0.0;
    const SimTK::Vec3 g_R = (expSO3(getRightEyeRotvecHead(state)) * eye_cache[0].R_E0_H) * eye_cache[0].fovea_dir_E;
    const SimTK::Vec3 g_L = (expSO3(getLeftEyeRotvecHead(state))  * eye_cache[1].R_E0_H) * eye_cache[1].fovea_dir_E;
    return std::acos(std::clamp(~g_R.normalize() * g_L.normalize(), -1.0, 1.0));
}

double FixationController::getSaccadeBurstGate(const SimTK::State& state) const {
    if (!isEnabled()) return 0.0;
    initializeEyeGeometry(state);
    return sv_burst_gate ? std::clamp(sv_burst_gate->getValue(state), 0.0, 1.0) : 0.0;
}

double FixationController::getEyesOpenGate(const SimTK::State& state) const {
    if (!isEnabled()) return 0.0;
    initializeEyeGeometry(state);
    return sv_eyes_gate ? std::clamp(sv_eyes_gate->getValue(state), 0.0, 1.0) : 0.0;
}

double FixationController::getDbgRightGazeErrDeg(const SimTK::State& state) const {
    initializeEyeGeometry(state);
    if (!eye_cache[0].body) return 0.0;
    const SimTK::Transform X_EW = eye_cache[0].body->getTransformInGround(state);
    const SimTK::Vec3 tgt_W = get_target_location()
        + (get_target_is_head_relative_offset() ? baseline_cyclopean_world : SimTK::Vec3(0.0));
    const SimTK::Vec3 u_tgt_W = (tgt_W - X_EW.p()).normalize();
    const SimTK::Vec3 g_true_W = X_EW.R().asMat33() * eye_cache[0].fovea_dir_E;
    return SimTK::convertRadiansToDegrees(std::acos(std::clamp(~g_true_W.normalize() * u_tgt_W, -1.0, 1.0)));
}

double FixationController::getDbgLeftGazeErrDeg(const SimTK::State& state) const {
    initializeEyeGeometry(state);
    if (!eye_cache[1].body) return 0.0;
    const SimTK::Transform X_EW = eye_cache[1].body->getTransformInGround(state);
    const SimTK::Vec3 tgt_W = get_target_location()
        + (get_target_is_head_relative_offset() ? baseline_cyclopean_world : SimTK::Vec3(0.0));
    const SimTK::Vec3 u_tgt_W = (tgt_W - X_EW.p()).normalize();
    const SimTK::Vec3 g_true_W = X_EW.R().asMat33() * eye_cache[1].fovea_dir_E;
    return SimTK::convertRadiansToDegrees(std::acos(std::clamp(~g_true_W.normalize() * u_tgt_W, -1.0, 1.0)));
}

double FixationController::getDbgListingTorsionDeg(const SimTK::State& state) const {
    initializeEyeGeometry(state);
    if (!cached_skull || !eye_cache[0].body || !eye_cache[1].body) return 0.0;
    const SimTK::Mat33 R_SW = cached_skull->getTransformInGround(state).R().asMat33();
    const double verg = getVergenceAngleRad(state);
    const SimTK::Vec3 sag_up_H = (interocular_axis_H % primary_gaze_H).normalize();
    double tor_sum = 0.0;
    for (int e = 0; e < 2; ++e) {
        const SimTK::Mat33 R_EW = eye_cache[e].body->getTransformInGround(state).R().asMat33();
        const SimTK::Mat33 R_rel_H = ((~R_SW) * R_EW) * (~eye_cache[e].R_E0_H);
        const SimTK::Vec3 xi_true_H = logSO3(R_rel_H);
        const double temporal_sign = (e == 0) ? -1.0 : +1.0;
        const double l2_tilt = temporal_sign * get_listing_L2_vergence_tilt() * verg;
        const SimTK::Vec3 n_L2_H = expSO3(l2_tilt * sag_up_H) * primary_gaze_H;
        tor_sum += 0.5 * std::abs(~xi_true_H * n_L2_H);
    }
    return SimTK::convertRadiansToDegrees(tor_sum);
}

double FixationController::getCbAdaptWPcNorm(const SimTK::State& state) const {
    if (!isEnabled() || !get_enable_cerebellar_adaptation() || !cb_adapt_states_allocated) return 0.0;
    initializeEyeGeometry(state);
    if (!sv_cb_w_pc[0][0][0][0]) return 0.0;
    double sq = 0.0;
    for (int s = 0; s < 2; ++s)
        for (int k = 0; k < 3; ++k)
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j) {
                    const double w = sv_cb_w_pc[s][k][i][j]->getValue(state);
                    sq += w * w;
                }
    return std::sqrt(sq);
}

double FixationController::getCbAdaptWBsNorm(const SimTK::State& state) const {
    if (!isEnabled() || !get_enable_cerebellar_adaptation() || !cb_adapt_states_allocated) return 0.0;
    initializeEyeGeometry(state);
    if (!sv_cb_w_bs[0][0][0][0]) return 0.0;
    double sq = 0.0;
    for (int s = 0; s < 2; ++s)
        for (int k = 0; k < 3; ++k)
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j) {
                    const double w = sv_cb_w_bs[s][k][i][j]->getValue(state);
                    sq += w * w;
                }
    return std::sqrt(sq);
}

SimTK::Vec3 FixationController::getCbAdaptPcOut(const SimTK::State& state) const {
    if (!isEnabled() || !get_enable_cerebellar_adaptation() || !get_enable_cerebellar_output() || !cb_adapt_states_allocated) {
        return SimTK::Vec3(0.0);
    }
    initializeEyeGeometry(state);
    if (!sv_cb_grc[0][0][0] || !sv_cb_w_pc[0][0][0][0]) return SimTK::Vec3(0.0);
    SimTK::Vec3 out(0.0);
    for (int s = 0; s < 2; ++s) {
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
                    out[i] += sv_cb_w_pc[s][k][i][j]->getValue(state) * b[k][j];
    }
    return out;
}

SimTK::Vec3 FixationController::getCbAdaptBsOut(const SimTK::State& state) const {
    if (!isEnabled() || !get_enable_cerebellar_adaptation() || !cb_adapt_states_allocated) {
        return SimTK::Vec3(0.0);
    }
    initializeEyeGeometry(state);
    if (!sv_cb_grc[0][0][0] || !sv_cb_w_bs[0][0][0][0]) return SimTK::Vec3(0.0);
    SimTK::Vec3 out(0.0);
    for (int s = 0; s < 2; ++s) {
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
                    out[i] += sv_cb_w_bs[s][k][i][j]->getValue(state) * b[k][j];
    }
    return out;
}

SimTK::Vec3 FixationController::getCbAdaptTotalOut(const SimTK::State& state) const {
    return getCbAdaptPcOut(state) + getCbAdaptBsOut(state);
}

SimTK::Vec3 FixationController::getCbAdaptCfErr(const SimTK::State&) const {
    return (isEnabled() && get_enable_cerebellar_adaptation()) ? port_cb_adapt_state.cf_slip_H : SimTK::Vec3(0.0);
}
