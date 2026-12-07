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

    constructProperty_tau_retinal_filter(0.008);
    constructProperty_tau_visual_delay(0.038);
    constructProperty_tau_avor_delay(0.007);
    constructProperty_tau_tvor_delay(0.012);
    constructProperty_tau_cor_delay(0.015);
    constructProperty_tau_eom_prop_delay(0.004);
    constructProperty_tau_neural_integrator(22.0);
    constructProperty_tau_slide(0.045);
    constructProperty_prior_fixation_distance(1.5);
    constructProperty_tau_depth_est(0.080);
    constructProperty_w_parallax_depth(1.5);

    constructProperty_eom_tonus_excitation(0.06);
    constructProperty_tau_motoneuron_ode(0.002);
    constructProperty_k_eom_act_lead(0.010);
    constructProperty_w_eom_spindle_obs(1.5);
    constructProperty_enable_eom_fusimotor(true);
    constructProperty_enable_saccades(true);
    constructProperty_enable_avor_pvp_gating(true);
    constructProperty_enable_sensor_noise(false);
    constructProperty_noise_seed(108);
    constructProperty_noise_scale(1.0);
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
            addStateVariable("obs_om_" + et + "_" + ax, SimTK::Stage::Velocity);
            addStateVariable("ret_err_" + et + "_" + ax, SimTK::Stage::Velocity);
            addStateVariable("ret_slip_" + et + "_" + ax, SimTK::Stage::Velocity);
            addStateVariable("pursuit_vel_" + et + "_" + ax, SimTK::Stage::Velocity);
        }
        for (int m = 0; m < 6; ++m) {
            addStateVariable("mn_u_" + et + "_" + std::to_string(m), SimTK::Stage::Velocity);
            addStateVariable("eom_gdyn_" + et + "_" + std::to_string(m), SimTK::Stage::Velocity);
            addStateVariable("eom_gstat_" + et + "_" + std::to_string(m), SimTK::Stage::Velocity);
        }
    }
    for (int i = 0; i < 3; ++i) {
        addStateVariable(std::string("avor_lead_") + kAx[i], SimTK::Stage::Velocity);
    }
    addStateVariable("est_inv_depth", SimTK::Stage::Velocity);
    addStateVariable("eyes_open_env", SimTK::Stage::Velocity);
    addStateVariable("saccade_burst_env", SimTK::Stage::Velocity);
}

void FixationController::extendInitStateFromProperties(SimTK::State& state) const {
    Super::extendInitStateFromProperties(state);
    is_initialized = false;
    history.clear();

    static const char* kEyeTag[2] = {"R", "L"};
    static const char* kAx[3] = {"x", "y", "z"};
    const double u_init = std::clamp(get_eom_tonus_excitation(), 0.01, 0.25);
    for (int e = 0; e < 2; ++e) {
        const std::string et(kEyeTag[e]);
        for (int i = 0; i < 3; ++i) {
            const std::string ax(kAx[i]);
            setStateVariableValue(state, "ni_xi_" + et + "_" + ax, 0.0);
            setStateVariableValue(state, "slide_" + et + "_" + ax, 0.0);
            setStateVariableValue(state, "obs_xi_" + et + "_" + ax, 0.0);
            setStateVariableValue(state, "obs_om_" + et + "_" + ax, 0.0);
            setStateVariableValue(state, "ret_err_" + et + "_" + ax, 0.0);
            setStateVariableValue(state, "ret_slip_" + et + "_" + ax, 0.0);
            setStateVariableValue(state, "pursuit_vel_" + et + "_" + ax, 0.0);
        }
        for (int m = 0; m < 6; ++m) {
            setStateVariableValue(state, "mn_u_" + et + "_" + std::to_string(m), u_init);
            setStateVariableValue(state, "eom_gdyn_" + et + "_" + std::to_string(m), 0.0);
            setStateVariableValue(state, "eom_gstat_" + et + "_" + std::to_string(m), 0.0);
        }
    }
    for (int i = 0; i < 3; ++i) {
        setStateVariableValue(state, std::string("avor_lead_") + kAx[i], 0.0);
    }
    const double d_prior = std::max(0.15, get_prior_fixation_distance());
    setStateVariableValue(state, "est_inv_depth", 1.0 / d_prior);
    setStateVariableValue(state, "eyes_open_env", get_eyes_open() ? 1.0 : 0.0);
    setStateVariableValue(state, "saccade_burst_env", 0.0);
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
            sv_obs_om[e][i]      = traverseToStateVariable("obs_om_" + et + "_" + ax);
            sv_ret_err_E[e][i]   = traverseToStateVariable("ret_err_" + et + "_" + ax);
            sv_ret_slip_E[e][i]  = traverseToStateVariable("ret_slip_" + et + "_" + ax);
            sv_pursuit_vel_H[e][i] = traverseToStateVariable("pursuit_vel_" + et + "_" + ax);
        }
        eye_cache[e].sv_gamma_dyn.assign(6, nullptr);
        eye_cache[e].sv_gamma_stat.assign(6, nullptr);
        for (int m = 0; m < 6; ++m) {
            sv_mn_u[e][m] = traverseToStateVariable("mn_u_" + et + "_" + std::to_string(m));
            eye_cache[e].sv_gamma_dyn[m]  = traverseToStateVariable("eom_gdyn_" + et + "_" + std::to_string(m));
            eye_cache[e].sv_gamma_stat[m] = traverseToStateVariable("eom_gstat_" + et + "_" + std::to_string(m));
        }
    }
    for (int i = 0; i < 3; ++i) {
        sv_avor_lead[i] = traverseToStateVariable(std::string("avor_lead_") + kAx[i]);
    }
    sv_inv_depth  = traverseToStateVariable("est_inv_depth");
    sv_eyes_gate  = traverseToStateVariable("eyes_open_env");
    sv_burst_gate = traverseToStateVariable("saccade_burst_env");

    // Discover inter-controller sensory outputs on HeadNeckNeuralController (zero link dependency)
    hn_vest_omega_out = nullptr;
    hn_mahony_rot_out = nullptr;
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
        ec.f_pass_0.clear();
        ec.u_min.clear();
        ec.u0_tonus.clear();
        ec.l_opt.clear();
        ec.base_ia_rate.clear();
        ec.base_ii_rate.clear();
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

                // Evaluate resting active force-length capacity & passive parallel fiber force at q=0
                double f_iso = mus->getMaxIsometricForce() * std::cos(mus->getPennationAngleAtOptimalFiberLength());
                double f_pas = 0.0;
                try {
                    mus->setActivation(work_state, 1.0);
                    const_cast<Model&>(model).equilibrateMuscles(work_state);
                    model.realizeDynamics(work_state);
                    const double fl_mult = std::max(0.25, mus->getActiveForceLengthMultiplier(work_state));
                    f_iso = mus->getMaxIsometricForce() * fl_mult * std::cos(mus->getPennationAngle(work_state));
                    f_pas = std::max(0.0, mus->getPassiveFiberForceAlongTendon(work_state));
                    mus->setActivation(work_state, std::clamp(get_eom_tonus_excitation(), 0.01, 0.25));
                } catch (...) {}
                ec.f_max.push_back(std::max(0.05, f_iso));
                ec.f_pass_0.push_back(f_pas);

                // Discover Mileusnic spindle primary_Ia / secondary_II outputs if present on EOM
                const OpenSim::Output<double>* ia_out = nullptr;
                const OpenSim::Output<double>* ii_out = nullptr;
                double ia0 = 0.0, ii0 = 0.0;
                try {
                    const Component& sp_comp = mus->getComponent("spindle");
                    ia_out = dynamic_cast<const OpenSim::Output<double>*>(&sp_comp.getOutput("primary_Ia"));
                    ii_out = dynamic_cast<const OpenSim::Output<double>*>(&sp_comp.getOutput("secondary_II"));
                } catch (...) {
                    try { ia_out = dynamic_cast<const OpenSim::Output<double>*>(&mus->getOutput("primary_afferent")); } catch (...) {}
                    try { ii_out = dynamic_cast<const OpenSim::Output<double>*>(&mus->getOutput("secondary_afferent")); } catch (...) {}
                }
                try {
                    model.realizeDynamics(work_state);
                    if (ia_out) ia0 = ia_out->getValue(work_state);
                    if (ii_out) ii0 = ii_out->getValue(work_state);
                } catch (...) {}
                ec.ia_outputs.push_back(ia_out);
                ec.ii_outputs.push_back(ii_out);
                ec.base_ia_rate.push_back(ia0);
                ec.base_ii_rate.push_back(ii0);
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
        for (int k = 0; k < 3; ++k) {
            SimTK::Vec3 qp(0.0), qm(0.0), zv(0.0);
            qp[k] = +dq_s; qm[k] = -dq_s;
            const SimTK::Vec3 col_s = -(evalRestoringGeneralizedTorque(qp, zv) - evalRestoringGeneralizedTorque(qm, zv)) / (2.0 * dq_s);
            qp[k] = +dq_l; qm[k] = -dq_l;
            const SimTK::Vec3 col_l = -(evalRestoringGeneralizedTorque(qp, zv) - evalRestoringGeneralizedTorque(qm, zv)) / (2.0 * dq_l);
            SimTK::Vec3 vp(0.0), vm(0.0);
            vp[k] = +dqd; vm[k] = -dqd;
            const SimTK::Vec3 col_b = -(evalRestoringGeneralizedTorque(zv, vp) - evalRestoringGeneralizedTorque(zv, vm)) / (2.0 * dqd);
            for (int r = 0; r < 3; ++r) {
                K_q_small(r, k) = col_s[r];
                K_q_large(r, k) = col_l[r];
                B_q(r, k)       = col_b[r];
            }
        }
        // Push generalized stiffness/damping forward to skull spatial frame H: K_H = J_w^-T * K_q * J_w^-1
        const SimTK::Mat33 Jinv = ec.J_omega_inv_0;
        const SimTK::Mat33 JinvT = ~Jinv;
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
        const SimTK::Vec3 dxi = logSO3(B.second.est_R_EH[e] * (~A.second.est_R_EH[e]));
        out.est_R_EH[e] = expSO3(w * dxi) * A.second.est_R_EH[e];
    }
    out.vest_omega_H  = omw * A.second.vest_omega_H  + w * B.second.vest_omega_H;
    out.neck_omega_H  = omw * A.second.neck_omega_H  + w * B.second.neck_omega_H;
    out.head_vel_H    = omw * A.second.head_vel_H    + w * B.second.head_vel_H;
    out.eyes_open_env = omw * A.second.eyes_open_env + w * B.second.eyes_open_env;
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

    // Evaluate pose-dependent active pulley moment arms A(q_hat)[r][m] = ma(q_hat)[r][m] * F_eff[m]
    double A[3][6] = {{0.0}};
    for (int m = 0; m < 6; ++m) {
        // Approximate isometric + concentric/eccentric force-velocity scaling from internal qd_hat
        double dl_dot = 0.0;
        for (int r = 0; r < 3; ++r) {
            double ma_rm = ec.ma_0[r][m];
            for (int k = 0; k < 3; ++k) ma_rm += ec.ma_d1[r][m][k] * q_hat[k];
            dl_dot -= ma_rm * qd_hat[r];
            A[r][m] = ma_rm;
        }
        // Mild physiological Hill force-velocity compensation during high-speed bursts
        const double v_norm = std::clamp(dl_dot / std::max(0.05, 4.0 * ec.l_opt[m]), -0.65, 0.65);
        const double fv_est = (v_norm < 0.0)
            ? std::max(0.28, (1.0 + v_norm) / (1.0 - 2.5 * v_norm))
            : (1.0 + 1.1 * v_norm) / (1.0 + 0.8 * v_norm);
        const double f_cap = ec.f_max[m] * fv_est;
        for (int r = 0; r < 3; ++r) A[r][m] *= f_cap;
    }

    // QP-Free Continuous Sherrington Reciprocal-Innervation Motor Pool Recruitment (Nuclei III, IV, VI):
    // Around balanced resting tonus u0_tonus, agonist recruits smoothly above u0 while antagonist
    // inhibits smoothly toward u_min via softplus, with 2-pass exact 3x3 Gramian closure on stack!
    double u_work[6];
    for (int m = 0; m < 6; ++m) u_work[m] = ec.u0_tonus[m];

    // Saccadic burst transiently increases bilateral active-pool responsiveness
    const double beta_sherr = 32.0 + 18.0 * burst_gate;
    for (int pass = 0; pass < 3; ++pass) {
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

    // 1. Read internal brain states (strictly zero simulator ground truth)
    SimTK::Vec3 ni_xi_H[2], slide_H[2], obs_xi_H[2], obs_om_H[2], ret_err_filt_E[2], ret_slip_filt_E[2], pursuit_vel_H[2];
    SimTK::Mat33 obs_R_EH[2];
    SimTK::Vec3 est_gaze_H[2];
    for (int e = 0; e < 2; ++e) {
        for (int i = 0; i < 3; ++i) {
            ni_xi_H[e][i]         = sv_ni_xi[e][i]->getValue(state);
            slide_H[e][i]         = sv_slide[e][i]->getValue(state);
            obs_xi_H[e][i]        = sv_obs_xi[e][i]->getValue(state);
            obs_om_H[e][i]        = sv_obs_om[e][i]->getValue(state);
            ret_err_filt_E[e][i]  = sv_ret_err_E[e][i]->getValue(state);
            ret_slip_filt_E[e][i] = sv_ret_slip_E[e][i]->getValue(state);
            pursuit_vel_H[e][i]   = sv_pursuit_vel_H[e][i]->getValue(state);
        }
        obs_R_EH[e] = expSO3(obs_xi_H[e]) * eye_cache[e].R_E0_H;
        est_gaze_H[e] = obs_R_EH[e] * eye_cache[e].fovea_dir_E;
        if (est_gaze_H[e].normSqr() > 1e-12) est_gaze_H[e] = est_gaze_H[e].normalize();
    }
    const double inv_depth_hat = std::clamp(sv_inv_depth->getValue(state), 0.0, 8.0);
    const double eyes_gate = std::clamp(sv_eyes_gate->getValue(state), 0.0, 1.0);
    const double burst_env = std::clamp(sv_burst_gate->getValue(state), 0.0, 1.0);
    const double target_eyes_gate = get_eyes_open() ? 1.0 : 0.0;
    out_eyes_gate_dot = (target_eyes_gate - eyes_gate) / 0.015;

    // 2. Physical Retinal Photoreceptor & Ganglion Optical Transduction (ONLY produces 2D retinal error & slip!)
    //    No distance, world pose, or velocity ever leaks out of this optical projection block.
    const SimTK::Vec3 tgt_world = get_target_location()
        + (get_target_is_head_relative_offset() ? baseline_cyclopean_world : SimTK::Vec3(0.0));
    const SimTK::Vec3 v_tgt_world = get_target_velocity_world();
    const SimTK::Vec3 om_scene_W  = get_visual_scene_omega_world();
    const SimTK::Vec3 v_scene_W   = get_visual_scene_vel_world();

    SimTK::Vec3 raw_ret_err_E[2]  = {SimTK::Vec3(0.0), SimTK::Vec3(0.0)};
    SimTK::Vec3 raw_ret_slip_E[2] = {SimTK::Vec3(0.0), SimTK::Vec3(0.0)};
    SimTK::Vec3 raw_vis_up_E[2]   = {SimTK::Vec3(0.0, 1.0, 0.0), SimTK::Vec3(0.0, 1.0, 0.0)};

    if (get_eyes_open()) {
        for (int e = 0; e < 2; ++e) {
            const Body& eb = *eye_cache[e].body;
            const SimTK::Transform X_EW = eb.getTransformInGround(state);
            const SimTK::Mat33 R_WE = ~X_EW.R().asMat33();
            const SimTK::Vec3 v_EW = eb.getMobilizedBody().getBodyOriginVelocity(state);
            const SimTK::Vec3 om_EW = eb.getMobilizedBody().getBodyAngularVelocity(state);
            const SimTK::Vec3 om_EE = R_WE * om_EW;

            const SimTK::Vec3 r_tgt_W = tgt_world - X_EW.p();
            const double dist_true = std::max(0.05, r_tgt_W.norm());
            const SimTK::Vec3 u_tgt_W = r_tgt_W / dist_true;
            const SimTK::Vec3 u_tgt_E = R_WE * u_tgt_W;

            // 2D foveal retinal position error on S^2 (strictly zero component along line of sight)
            raw_ret_err_E[e] = geodesicRayRotation(eye_cache[e].fovea_dir_E, u_tgt_E);

            // 2D angular retinal image slip velocity orthogonal to u_tgt_E
            const SimTK::Vec3 v_rel_W = (v_tgt_world + v_scene_W + (om_scene_W % r_tgt_W)) - v_EW;
            const SimTK::Vec3 om_trans_E = R_WE * ((u_tgt_W % v_rel_W) / dist_true);
            const SimTK::Vec3 om_EE_perp = om_EE - (~u_tgt_E * om_EE) * u_tgt_E;
            raw_ret_slip_E[e] = om_trans_E - om_EE_perp;

            // Peripheral visual horizon / verticality vector rotated by any virtual moving-room tilt rate
            const SimTK::Vec3 up_scene_W = SimTK::Vec3(0.0, 1.0, 0.0);
            raw_vis_up_E[e] = R_WE * up_scene_W;

            if (use_noise) {
                for (int i = 0; i < 3; ++i) {
                    const double pos_sig = n_scale * std::hypot(0.0006, 0.015 * raw_ret_err_E[e].norm());
                    const double slp_sig = n_scale * std::hypot(0.0040, 0.030 * raw_ret_slip_E[e].norm());
                    raw_ret_err_E[e][i]  += pos_sig * noise_bank.eval(t_now, 6 * e + i);
                    raw_ret_slip_E[e][i] += slp_sig * noise_bank.eval(t_now, 6 * e + 3 + i);
                }
                // Keep retinal signals strictly tangent to S^2
                raw_ret_err_E[e]  -= (~eye_cache[e].fovea_dir_E * raw_ret_err_E[e]) * eye_cache[e].fovea_dir_E;
                raw_ret_slip_E[e] -= (~u_tgt_E * raw_ret_slip_E[e]) * u_tgt_E;
            }
        }
    }

    const double tau_ret = std::max(0.002, get_tau_retinal_filter());
    for (int e = 0; e < 2; ++e) {
        out_ret_err_filt_dot_E[e]  = (eyes_gate * raw_ret_err_E[e]  - ret_err_filt_E[e])  / tau_ret;
        out_ret_slip_filt_dot_E[e] = (eyes_gate * raw_ret_slip_E[e] - ret_slip_filt_E[e]) / tau_ret;
    }

    // 3. Read Biological Vestibular, Observer & Cervical Spindle Streams from HeadNeckNeuralController
    SimTK::Vec3 vest_omega_H(0.0), neck_omega_H(0.0), head_vel_H(0.0);
    SimTK::Mat33 est_R_HW = baseline_R_HW;
    if (hn_mahony_rot_out) {
        try {
            est_R_HW = expSO3(hn_mahony_rot_out->getValue(state)) * baseline_R_HW;
        } catch (...) {}
    }
    if (hn_vest_omega_out) {
        try { vest_omega_H = hn_vest_omega_out->getValue(state); } catch (...) {}
    }
    if (hn_neck_omega_out) {
        try {
            // HeadNeckNeuralController expresses est_neck_omega in anatomical trunk triad A; map to skull H
            neck_omega_H = (~baseline_R_TH) * hn_neck_omega_out->getValue(state);
        } catch (...) {}
    }
    if (hn_obs_vel_out) {
        try {
            const SimTK::Vec3 v_W = hn_obs_vel_out->getValue(state);
            head_vel_H = (~est_R_HW) * v_W;
        } catch (...) {}
    }

    // 4. Decode Extraocular Muscle Spindle Ia/II Proprioception (Trigeminal V1 -> Flocculus)
    //    Note: Mileusnic spindle outputs live at Stage::Dynamics; if queried at Velocity we hold delayed history.
    SimTK::Vec3 eom_prop_xi_H[2] = {obs_xi_H[0], obs_xi_H[1]};
    SimTK::Vec3 eom_prop_om_H[2] = {obs_om_H[0], obs_om_H[1]};
    if (state.getSystemStage() >= SimTK::Stage::Dynamics) {
        for (int e = 0; e < 2; ++e) {
            const EyePlantCache& ec = eye_cache[e];
            if (ec.num_muscles < 6) continue;
            bool has_spindle = false;
            double dlen_est[6] = {0.0};
            double dvel_est[6] = {0.0};
            for (int m = 0; m < 6; ++m) {
                if (ec.ia_outputs[m] && ec.ii_outputs[m]) {
                    has_spindle = true;
                    const double ia = ec.ia_outputs[m]->getValue(state) - ec.base_ia_rate[m];
                    const double ii = ec.ii_outputs[m]->getValue(state) - ec.base_ii_rate[m];
                    // Group II tracks static normalized stretch (~135 imp/s per L0); Ia adds velocity sensitivity
                    dlen_est[m] = ii / 135.0;
                    dvel_est[m] = (ia - 0.85 * ii) / 65.0;
                }
            }
            if (has_spindle) {
                SimTK::Vec3 q_sp(0.0), qd_sp(0.0);
                for (int r = 0; r < 3; ++r) {
                    for (int m = 0; m < 6; ++m) {
                        q_sp[r]  += ec.decoder_prop[r][m] * dlen_est[m];
                        qd_sp[r] += ec.decoder_prop[r][m] * dvel_est[m];
                    }
                }
                eom_prop_xi_H[e] = ec.J_omega_0 * q_sp;
                eom_prop_om_H[e] = ec.J_omega_0 * qd_sp;
            }
        }
    }

    // Push monotonic history snapshot for axonal/visual delay lines
    if (history.empty() || t_now > history.back().first + 4.0e-4) {
        OcularHistoryRecord rec;
        rec.valid = true;
        for (int e = 0; e < 2; ++e) {
            rec.ret_err_E[e]      = ret_err_filt_E[e];
            rec.ret_slip_E[e]     = ret_slip_filt_E[e];
            rec.vis_up_E[e]       = raw_vis_up_E[e];
            rec.est_R_EH[e]       = obs_R_EH[e];
            rec.est_omega_EH_H[e] = obs_om_H[e];
            rec.eom_prop_xi_H[e]  = eom_prop_xi_H[e];
            rec.eom_prop_om_H[e]  = eom_prop_om_H[e];
        }
        rec.vest_omega_H  = vest_omega_H;
        rec.neck_omega_H  = neck_omega_H;
        rec.head_vel_H    = head_vel_H;
        rec.eyes_open_env = eyes_gate;
        history.emplace_back(t_now, rec);
        while (history.size() > 600 && (t_now - history.front().first) > 0.25) {
            history.pop_front();
        }
    }

    // 5. Sample Axonal & Visual Delay Lines
    const OcularHistoryRecord del_vis  = sampleHistory(t_now, get_tau_visual_delay());
    const OcularHistoryRecord del_avor = sampleHistory(t_now, get_tau_avor_delay());
    const OcularHistoryRecord del_tvor = sampleHistory(t_now, get_tau_tvor_delay());
    const OcularHistoryRecord del_cor  = sampleHistory(t_now, get_tau_cor_delay());
    const OcularHistoryRecord del_prop = sampleHistory(t_now, get_tau_eom_prop_delay());

    const SimTK::Vec3 vest_avor_H = del_avor.valid ? del_avor.vest_omega_H : vest_omega_H;
    const SimTK::Vec3 vest_tvor_H = del_tvor.valid ? del_tvor.vest_omega_H : vest_omega_H;
    const SimTK::Vec3 hvel_tvor_H = del_tvor.valid ? del_tvor.head_vel_H   : head_vel_H;
    const SimTK::Vec3 neck_cor_H  = del_cor.valid  ? del_cor.neck_omega_H  : neck_omega_H;
    const SimTK::Vec3 vest_cor_H  = del_cor.valid  ? del_cor.vest_omega_H  : vest_omega_H;

    // 6. Online Scalar Inverse Fixation-Depth Belief mu_D = 1 / D_hat [m^-1]
    //    Source A: Binocular Vergence Triangulation from internal gaze rays est_gaze_H[0, 1]
    const SimTK::Vec3 g_R = est_gaze_H[0];
    const SimTK::Vec3 g_L = est_gaze_H[1];
    const SimTK::Vec3 g_cyc = (g_R + g_L).normSqr() > 1e-8 ? SimTK::Vec3((g_R + g_L).normalize()) : primary_gaze_H;
    // Vergence convergence component in the epipolar plane spanned by interocular_axis_H and g_cyc:
    // For near target at distance D, right eye (+Z) rotates leftward (+epipolar normal) and left eye (-Z) rotates rightward:
    // (g_L - g_R) . interocular_axis_H > 0, specifically ~ b_IPD * cos(azimuth) / D!
    const SimTK::Vec3 b_perp_g = interocular_axis_H - (~interocular_axis_H * g_cyc) * g_cyc;
    const double b_eff = std::max(0.015, interpupillary_distance_m * b_perp_g.norm());
    const double verg_sin = std::max(0.0, ~(g_L - g_R) * (b_perp_g.normSqr() > 1e-8 ? b_perp_g.normalize() : interocular_axis_H));
    const double mu_vergence = std::clamp(verg_sin / b_eff, 0.0, 6.5);

    //    Source B: Prior context tether (dominant in darkness / EC)
    const double mu_prior = 1.0 / std::max(0.15, get_prior_fixation_distance());

    //    Source C: Online Otolith-Optic-Flow Motion Parallax Cross-Calibration (Analysis 4)
    double parallax_drive = 0.0;
    if (del_vis.valid && del_vis.eyes_open_env > 0.2 && (1.0 - burst_env) > 0.4) {
        SimTK::Vec3 slip_H_avg(0.0), parallax_basis_H(0.0);
        for (int e = 0; e < 2; ++e) {
            const SimTK::Vec3 g_del = del_vis.est_R_EH[e] * eye_cache[e].fovea_dir_E;
            const SimTK::Vec3 v_eye_del = del_vis.head_vel_H + (del_vis.vest_omega_H % eye_cache[e].orbit_pos_H);
            // Expected rotational slip if D -> infinity: -(vest_omega + est_omega_EH)_perp
            const SimTK::Vec3 om_tot_del = del_vis.vest_omega_H + del_vis.est_omega_EH_H[e];
            const SimTK::Vec3 om_perp_del = om_tot_del - (~g_del * om_tot_del) * g_del;
            const SimTK::Vec3 slip_H = del_vis.est_R_EH[e] * del_vis.ret_slip_E[e];
            const SimTK::Vec3 trans_slip_obs = slip_H + om_perp_del;
            // Recall translational slip = +mu_D * (v_eye x g)
            const SimTK::Vec3 basis_e = v_eye_del % g_del;
            slip_H_avg += 0.5 * trans_slip_obs;
            parallax_basis_H += 0.5 * basis_e;
        }
        const double b2 = parallax_basis_H.normSqr();
        if (b2 > 1e-4) {
            const double pred_err = ~(slip_H_avg - inv_depth_hat * parallax_basis_H) * parallax_basis_H;
            parallax_drive = std::max(0.0, get_w_parallax_depth()) * (pred_err / (b2 + 0.02));
        }
    }
    const double tau_d = std::max(0.020, get_tau_depth_est());
    const double mu_target = eyes_gate * mu_vergence + (1.0 - eyes_gate) * mu_prior;
    out_inv_depth_dot = (mu_target - inv_depth_hat) / tau_d + eyes_gate * parallax_drive;
    if ((inv_depth_hat <= 0.0 && out_inv_depth_dot < 0.0) || (inv_depth_hat >= 6.5 && out_inv_depth_dot > 0.0)) {
        out_inv_depth_dot = 0.0;
    }

    // 7. Reconstruct Target Direction & Velocity in Skull Frame via Corollary-Discharge Compensation
    //    (Robinson 1975 Local-Feedback Saccade + Yasui-Young / Robinson 1986 Internal-Feedback Pursuit)
    SimTK::Vec3 mot_err_L2_H[2] = {SimTK::Vec3(0.0), SimTK::Vec3(0.0)};
    SimTK::Vec3 des_xi_L2_H[2]  = {ni_xi_H[0], ni_xi_H[1]};
    const double verg_angle_now = std::acos(std::clamp(~g_R * g_L, -1.0, 1.0));
    const SimTK::Vec3 sag_up_H = (interocular_axis_H % primary_gaze_H).normalize();

    for (int e = 0; e < 2; ++e) {
        // Binocular L2 Listing's plane primary axis: tilts temporally by +/- L2 * vergence_angle
        // Right eye (e=0, +Z temporal): temporal tilt is -sag_up_H * th_L2; Left eye (e=1, -Z temporal): +sag_up_H * th_L2
        const double temporal_sign = (e == 0) ? -1.0 : +1.0;
        const double l2_tilt = temporal_sign * get_listing_L2_vergence_tilt() * verg_angle_now;
        const SimTK::Vec3 p0_L2_H = expSO3(l2_tilt * sag_up_H) * primary_gaze_H;

        if (del_vis.valid && del_vis.eyes_open_env > 0.05) {
            // Reconstruct target sightline at (t - tau_vis) in skull frame, then transport across tau_vis
            const SimTK::Vec3 u_tgt_del_E = expSO3(del_vis.ret_err_E[e]) * eye_cache[e].fovea_dir_E;
            const SimTK::Vec3 g_tgt_del_H = del_vis.est_R_EH[e] * u_tgt_del_E;
            const SimTK::Vec3 head_rot_adv = -get_tau_visual_delay() * vest_avor_H + get_tau_visual_delay() * pursuit_vel_H[e];
            SimTK::Vec3 g_tgt_now_H = expSO3(head_rot_adv) * g_tgt_del_H;
            if (g_tgt_now_H.normSqr() > 1e-12) g_tgt_now_H = g_tgt_now_H.normalize();

            // Exact Listing's Law (+ L2 vergence plane tilt) desired rotation vector in so(3)
            const SimTK::Vec3 xi_listing = geodesicRayRotation(p0_L2_H, g_tgt_now_H) + (l2_tilt * primary_gaze_H % p0_L2_H);
            // Cleaner exact composition on SO(3): R_des = Geodesic(p0_L2 -> g_tgt) * Geodesic(primary_gaze -> p0_L2)
            const SimTK::Mat33 R_L2_base = expSO3(geodesicRayRotation(primary_gaze_H, p0_L2_H));
            const SimTK::Mat33 R_des_H   = expSO3(geodesicRayRotation(p0_L2_H, g_tgt_now_H)) * R_L2_base;
            des_xi_L2_H[e] = logSO3(R_des_H);
            (void)xi_listing;

            // Instantaneous motor error = desired Listing rotation vector - LIVE corollary-discharge obs_xi_H!
            mot_err_L2_H[e] = del_vis.eyes_open_env * (des_xi_L2_H[e] - obs_xi_H[e]);

            // Yasui-Young / Robinson corollary-discharge target velocity reconstruction for smooth pursuit:
            const SimTK::Vec3 g_del_H = del_vis.est_R_EH[e] * eye_cache[e].fovea_dir_E;
            const SimTK::Vec3 v_eye_del_H = del_vis.head_vel_H + (del_vis.vest_omega_H % eye_cache[e].orbit_pos_H);
            const SimTK::Vec3 om_tvor_del_H = inv_depth_hat * (v_eye_del_H % g_del_H);
            const SimTK::Vec3 slip_del_H = del_vis.est_R_EH[e] * del_vis.ret_slip_E[e];
            const SimTK::Vec3 om_eye_space_perp = (del_vis.vest_omega_H + del_vis.est_omega_EH_H[e])
                - (~g_del_H * (del_vis.vest_omega_H + del_vis.est_omega_EH_H[e])) * g_del_H;
            const SimTK::Vec3 tgt_vel_space_H = slip_del_H + om_eye_space_perp - om_tvor_del_H;
            // Suppress visual motion pursuit transient during mid-flight saccadic bursts (saccadic suppression)
            const double sacc_supp = 1.0 - 0.85 * burst_env;
            out_pursuit_vel_dot_H[e] = (sacc_supp * get_K_pursuit() * tgt_vel_space_H - pursuit_vel_H[e]) / 0.025;
        } else {
            out_pursuit_vel_dot_H[e] = -pursuit_vel_H[e] / 0.15;
        }
    }

    // 8. Hering's Law Conjugate-Disconjugate Split:
    //    - Conjugate version error -> SC / PPRF / riMLF fast saccadic burst + foveal drift lock
    //    - Disconjugate disparity error -> SOA binocular vergence velocity
    const SimTK::Vec3 e_conj_H = 0.5 * (mot_err_L2_H[0] + mot_err_L2_H[1]);
    const SimTK::Vec3 e_verg_H = mot_err_L2_H[0] - mot_err_L2_H[1];
    const double conj_mag = e_conj_H.norm();
    const double dz = std::max(0.002, get_saccade_deadzone_rad());
    const double opn_release = get_enable_saccades() ? smoothstep01((conj_mag - dz) / std::max(0.004, 1.5 * dz)) : 0.0;
    out_burst_gate_dot = (opn_release - burst_env) / 0.004;

    SimTK::Vec3 omega_burst_conj_H(0.0);
    if (conj_mag > 1e-8 && opn_release > 1e-6) {
        const double vmax = std::max(0.5, get_saccade_vmax());
        const double th0  = std::max(0.02, get_saccade_theta0());
        const double speed = opn_release * vmax * (1.0 - std::exp(-conj_mag / th0));
        omega_burst_conj_H = (speed / conj_mag) * e_conj_H;
    }

    // Continuous foveal vernier fixation + SOA vergence (with Zee 1992 saccade-facilitated vergence boost!)
    const double k_fov  = std::max(0.0, get_K_foveal_pos()) * (1.0 - 0.65 * opn_release);
    const double k_verg = std::max(0.0, get_K_vergence()) * (1.0 + 2.2 * opn_release);
    const SimTK::Vec3 omega_foveal_conj_H = k_fov * e_conj_H;
    const SimTK::Vec3 omega_verg_half_H   = 0.5 * k_verg * e_verg_H;

    // 9. Vestibulo-Ocular & Cervico-Ocular Reflexes (aVOR + tVOR + COR)
    //    Roy & Cullen (2001/2004) PVP gating: active saccadic burst inhibits vestibular PVP neurons
    const double pvp_gate = get_enable_avor_pvp_gating()
        ? (1.0 / (1.0 + std::pow(omega_burst_conj_H.norm() / 2.5, 2)))
        : 1.0;

    // Causal biproper lead on delayed canal omega to compensate fast EOM activation lag
    SimTK::Vec3 vest_avor_lead_H(0.0);
    const double tau_lead_vor = std::clamp(get_k_eom_act_lead(), 0.0, 0.020);
    const double tau_pole_vor = 0.0025;
    for (int i = 0; i < 3; ++i) {
        const double xl = sv_avor_lead[i]->getValue(state);
        vest_avor_lead_H[i] = vest_avor_H[i] + (tau_lead_vor / tau_pole_vor) * (vest_avor_H[i] - xl);
    }

    // COR acts complementarily when neck spindle rotation diverges from canal sensation (clinical COR + canal washout)
    const double cor_canal_cancel = std::clamp(get_K_avor(), 0.0, 1.0);
    const SimTK::Vec3 omega_cor_H = -get_K_cor() * (neck_cor_H - cor_canal_cancel * vest_cor_H);
    dbg_last_cor_omega_H = omega_cor_H;

    // 10. Combine All Velocity Pathways -> Leaky Brainstem Neural Integrator (NPH/INC) & Pulse-Slide-Step Plant Inverse
    const double tau_ni    = std::max(0.5, get_tau_neural_integrator());
    const double tau_sl    = std::max(0.008, get_tau_slide());
    const double k_list    = std::max(0.0, get_K_listing_plane());
    const double k_vor     = get_K_avor() * pvp_gate;
    const double k_vor_tor = std::clamp(get_avor_torsion_gain(), 0.0, 1.0);
    const double k_tvor    = get_K_tvor() * pvp_gate;

    SimTK::Vec3 avor_avg(0.0), tvor_avg(0.0);
    for (int e = 0; e < 2; ++e) {
        const EyePlantCache& ec = eye_cache[e];
        const SimTK::Vec3 g_e = est_gaze_H[e];

        // 3D aVOR: full counter-rotation orthogonal to sightline + physiological torsional counter-rotation along sightline
        const SimTK::Vec3 om_vor_full = -k_vor * vest_avor_lead_H;
        const SimTK::Vec3 om_vor_axial = (~g_e * om_vor_full) * g_e;
        const SimTK::Vec3 om_avor_e = (om_vor_full - om_vor_axial) + k_vor_tor * om_vor_axial;

        // 3D tVOR: +K_tvor * (1/D_hat) * (v_orbit_H x g_e), including Viirre (1986) orbital lever-arm velocity!
        const SimTK::Vec3 v_orbit_H = hvel_tvor_H + (vest_tvor_H % ec.orbit_pos_H);
        const SimTK::Vec3 om_tvor_e = k_tvor * inv_depth_hat * (v_orbit_H % g_e);
        avor_avg += 0.5 * om_avor_e;
        tvor_avg += 0.5 * om_tvor_e;

        const double verg_sign = (e == 0) ? +1.0 : -1.0;
        const SimTK::Vec3 om_pursuit_e = eyes_gate * pursuit_vel_H[e];
        const SimTK::Vec3 xi_visual_e  = eyes_gate * (
            omega_burst_conj_H + omega_foveal_conj_H + verg_sign * omega_verg_half_H);

        // Listing's plane torsional restoring drive (orthogonal to L2 plane normal)
        const double temporal_sign = (e == 0) ? -1.0 : +1.0;
        const double l2_tilt = temporal_sign * get_listing_L2_vergence_tilt() * verg_angle_now;
        const SimTK::Vec3 n_L2_H = expSO3(l2_tilt * sag_up_H) * primary_gaze_H;
        const double listing_viol = ~ni_xi_H[e] * n_L2_H;
        const SimTK::Vec3 xi_listing_restore = -k_list * listing_viol * n_L2_H;

        // Total desired Lie-algebra rate xi_dot in so(3):
        // Spatial velocities (VOR/COR/pursuit) map via dexpInvSO3 so dexpSO3 recovers exact spatial velocity!
        const SimTK::Vec3 om_spatial_e = om_avor_e + om_tvor_e + omega_cor_H + om_pursuit_e;
        const SimTK::Vec3 xi_dot_cmd = dexpInvSO3(ni_xi_H[e], om_spatial_e) + xi_visual_e + xi_listing_restore;

        // Soft anatomical ROM wall at +/- 40 deg (0.70 rad)
        const double xi_norm = ni_xi_H[e].norm();
        SimTK::Vec3 rom_bleed(0.0);
        if (xi_norm > 0.68) {
            rom_bleed = -25.0 * ((xi_norm - 0.68) / xi_norm) * ni_xi_H[e];
        }

        out_ni_dot_H[e] = xi_dot_cmd - (1.0 / tau_ni) * ni_xi_H[e] + rom_bleed;

        // Convert Lie-algebra trajectory rate -> exact half-angle spatial angular velocity omega_cmd_H
        const SimTK::Vec3 omega_cmd_H = dexpSO3(ni_xi_H[e], xi_dot_cmd);

        // Robinson post-saccadic slide filter state (prevents post-saccadic glissades)
        out_slide_dot_H[e] = (omega_cmd_H - slide_H[e]) / tau_sl;

        // Covariant Robinson Pulse + Slide + Step Torque Law matched to discovered plant tensors!
        const double xi2 = ni_xi_H[e].normSqr();
        const SimTK::Vec3 tau_step  = 1.12 * ((ec.K_plant_H * ni_xi_H[e]) + xi2 * (ec.K_cubic_H * ni_xi_H[e]));
        const SimTK::Vec3 tau_pulse = 1.08 * (ec.B_plant_H * omega_cmd_H);
        const SimTK::Vec3 tau_slide = 0.18 * (ec.B_plant_H * (omega_cmd_H - slide_H[e]));
        const SimTK::Vec3 tau_damp  = 0.20 * (ec.B_plant_H * (omega_cmd_H - obs_om_H[e]));
        out_tau_des_H[e] = tau_step + tau_pulse + tau_slide + tau_damp;

        // Kinematically Exact Lie-Group Eye-in-Orbit Observer (Brainstem Corollary Discharge + Trigeminal V1 EOM Spindles):
        // Tracks neural-integrator plant trajectory at 12 ms EOM plant lag + spindle calibration, with obs_om_H
        // filtered at tau_ret so delayed eye velocity and delayed retinal slip are phase-matched to the millisecond!
        const SimTK::Vec3 prop_xi_err = del_prop.valid ? (del_prop.eom_prop_xi_H[e] - obs_xi_H[e]) : SimTK::Vec3(0.0);
        const double w_sp = std::max(0.0, get_w_eom_spindle_obs());
        const SimTK::Vec3 xi_rate_obs = (ni_xi_H[e] - obs_xi_H[e]) / 0.012 + w_sp * prop_xi_err;
        out_obs_xi_dot_H[e] = xi_rate_obs;
        const SimTK::Vec3 om_inst_H = dexpSO3(obs_xi_H[e], xi_rate_obs);
        out_obs_om_dot_H[e] = (om_inst_H - obs_om_H[e]) / tau_ret;

        // Allocate continuous QP-free extraocular motoneuron excitations in [u_min, 1]
        allocateEyeMuscles(e, obs_xi_H[e], obs_om_H[e], out_tau_des_H[e], opn_release, out_u_target[e]);
    }
    dbg_last_avor_omega_H = avor_avg;
    dbg_last_tvor_omega_H = tvor_avg;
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
                    sv_obs_om[e][i]        = traverseToStateVariable("obs_om_" + et + "_" + ax);
                    sv_ret_err_E[e][i]     = traverseToStateVariable("ret_err_" + et + "_" + ax);
                    sv_ret_slip_E[e][i]    = traverseToStateVariable("ret_slip_" + et + "_" + ax);
                    sv_pursuit_vel_H[e][i] = traverseToStateVariable("pursuit_vel_" + et + "_" + ax);
                }
                eye_cache[e].sv_gamma_dyn.assign(6, nullptr);
                eye_cache[e].sv_gamma_stat.assign(6, nullptr);
                for (int m = 0; m < 6; ++m) {
                    sv_mn_u[e][m] = traverseToStateVariable("mn_u_" + et + "_" + std::to_string(m));
                    eye_cache[e].sv_gamma_dyn[m]  = traverseToStateVariable("eom_gdyn_" + et + "_" + std::to_string(m));
                    eye_cache[e].sv_gamma_stat[m] = traverseToStateVariable("eom_gstat_" + et + "_" + std::to_string(m));
                }
            }
            for (int i = 0; i < 3; ++i) sv_avor_lead[i] = traverseToStateVariable(std::string("avor_lead_") + kAx[i]);
            sv_inv_depth  = traverseToStateVariable("est_inv_depth");
            sv_eyes_gate  = traverseToStateVariable("eyes_open_env");
            sv_burst_gate = traverseToStateVariable("saccade_burst_env");
        }
        for (int e = 0; e < 2; ++e) {
            for (int i = 0; i < 3; ++i) {
                sv_ni_xi[e][i]->setDerivative(state, 0.0);
                sv_slide[e][i]->setDerivative(state, 0.0);
                sv_obs_xi[e][i]->setDerivative(state, 0.0);
                sv_obs_om[e][i]->setDerivative(state, 0.0);
                sv_ret_err_E[e][i]->setDerivative(state, 0.0);
                sv_ret_slip_E[e][i]->setDerivative(state, 0.0);
                sv_pursuit_vel_H[e][i]->setDerivative(state, 0.0);
            }
            for (int m = 0; m < 6; ++m) {
                sv_mn_u[e][m]->setDerivative(state, 0.0);
                eye_cache[e].sv_gamma_dyn[m]->setDerivative(state, 0.0);
                eye_cache[e].sv_gamma_stat[m]->setDerivative(state, 0.0);
            }
        }
        for (int i = 0; i < 3; ++i) sv_avor_lead[i]->setDerivative(state, 0.0);
        sv_inv_depth->setDerivative(state, 0.0);
        sv_eyes_gate->setDerivative(state, 0.0);
        sv_burst_gate->setDerivative(state, 0.0);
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
    for (int e = 0; e < 2; ++e) {
        for (int i = 0; i < 3; ++i) {
            sv_ni_xi[e][i]->setDerivative(state, ni_dot_H[e][i]);
            sv_slide[e][i]->setDerivative(state, slide_dot_H[e][i]);
            sv_obs_xi[e][i]->setDerivative(state, obs_xi_dot_H[e][i]);
            sv_obs_om[e][i]->setDerivative(state, obs_om_dot_H[e][i]);
            sv_ret_err_E[e][i]->setDerivative(state, ret_err_dot_E[e][i]);
            sv_ret_slip_E[e][i]->setDerivative(state, ret_slip_dot_E[e][i]);
            sv_pursuit_vel_H[e][i]->setDerivative(state, pursuit_dot_H[e][i]);
        }
        for (int m = 0; m < 6; ++m) {
            const double u_curr = sv_mn_u[e][m]->getValue(state);
            sv_mn_u[e][m]->setDerivative(state, (u_target[e][m] - u_curr) / tau_mn);

            const double gd = eye_cache[e].sv_gamma_dyn[m]->getValue(state);
            const double gs = eye_cache[e].sv_gamma_stat[m]->getValue(state);
            const double u_exc = std::max(0.0, u_target[e][m] - 0.02);
            eye_cache[e].sv_gamma_dyn[m]->setDerivative(state, ((use_fusi ? 0.65 * u_exc : 0.0) - gd) / 0.025);
            eye_cache[e].sv_gamma_stat[m]->setDerivative(state, ((use_fusi ? 0.80 * u_exc : 0.0) - gs) / 0.035);
        }
    }

    const OcularHistoryRecord del_avor = sampleHistory(state.getTime(), get_tau_avor_delay());
    const SimTK::Vec3 vest_avor_H = del_avor.valid ? del_avor.vest_omega_H : SimTK::Vec3(0.0);
    for (int i = 0; i < 3; ++i) {
        const double xl = sv_avor_lead[i]->getValue(state);
        sv_avor_lead[i]->setDerivative(state, (vest_avor_H[i] - xl) / 0.0025);
    }

    sv_inv_depth->setDerivative(state, inv_depth_dot);
    sv_eyes_gate->setDerivative(state, eyes_gate_dot);
    sv_burst_gate->setDerivative(state, burst_gate_dot);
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
    const double k_act    = std::clamp(get_k_eom_act_lead() / 0.010, 0.0, 2.5);

    for (int e = 0; e < 2; ++e) {
        const EyePlantCache& ec = eye_cache[e];
        for (int m = 0; m < ec.num_muscles; ++m) {
            const double u_mn = sv_mn_u[e][m]->getValue(state);
            // Goldfarb / Robinson motoneuron pulse-step inner activation lead compensating EOM tau_act/tau_deact
            double a_curr = u_mn;
            try { a_curr = ec.muscles[m]->getActivation(state); } catch (...) {}
            double u_cmd = u_mn + k_act * (u_target[e][m] - a_curr);

            if (use_mnoise) {
                const double sig_m = n_scale * std::hypot(0.0012, 0.025 * u_mn);
                u_cmd += sig_m * noise_bank.eval(t_now, 12 + 6 * e + m);
            }
            u_cmd = std::clamp(u_cmd, ec.u_min[m], 1.0);

            scratch_m_ctrl = 0.0;
            scratch_m_ctrl[0] = u_cmd;
            ec.muscles[m]->addInControls(scratch_m_ctrl, controls);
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
