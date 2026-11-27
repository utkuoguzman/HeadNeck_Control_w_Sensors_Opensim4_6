#include "HeadNeckNeuralControllerAdaptive.h"
#include <OpenSim/Simulation/Model/Model.h>
#include <algorithm>
#include <cmath>
#include <string>

using namespace OpenSim;
using namespace SimTK;

namespace {

inline double alertSupraAdaptive(double u) {
    if (u >= 0.0) return 1.0;
    const double a = std::clamp(1.0 + u, 0.0, 1.0);
    return a * a;
}

inline double alertSpinalAdaptive(double u) {
    if (u >= 0.0) return 1.0;
    return std::clamp(1.0 + u, 0.0, 1.0);
}

inline SimTK::Vec3 logSO3Adaptive(const SimTK::Mat33& R) {
    const SimTK::Vec3 v(
        0.5 * (R(2, 1) - R(1, 2)),
        0.5 * (R(0, 2) - R(2, 0)),
        0.5 * (R(1, 0) - R(0, 1)));
    const double s = v.norm();
    const double c = std::clamp(0.5 * (R(0, 0) + R(1, 1) + R(2, 2) - 1.0), -1.0, 1.0);
    if (s < 1e-7 && c > 0.0) {
        return (1.0 + (s * s) / 6.0) * v;
    }
    const double th = std::atan2(s, c);
    return (s > 1e-12) ? ((th / s) * v) : SimTK::Vec3(0.0);
}

inline SimTK::Vec3 skullOmegaInBody(const OpenSim::Body& skull, const SimTK::State& state) {
    const SimTK::Rotation& R_HW = skull.getTransformInGround(state).R();
    return (~R_HW) * skull.getVelocityInGround(state)[0];
}

inline int upperTriIdx(int r, int c) {
    if (r > c) std::swap(r, c);
    return r * 12 - (r * (r - 1)) / 2 + (c - r);
}

} // namespace

HeadNeckNeuralControllerAdaptive::HeadNeckNeuralControllerAdaptive() : HeadNeckNeuralController() {
    constructProperty_enable_adaptation(true);
    constructProperty_use_lip_reflex_law(true);
    constructProperty_adaptation_gain(12.0);
    constructProperty_rls_forgetting_rate(0.80);
    constructProperty_rls_cov_init(4.0);
    constructProperty_rls_cov_max(20.0);
    constructProperty_fx_delay_s(0.012);
    constructProperty_fx_omega_ref(14.5);
    constructProperty_fx_zeta_ref(0.65);
    constructProperty_fx_error_vel_lead(0.012);
    constructProperty_upright_cone_safety(1.05);
    constructProperty_plant_tensor_scale_inertia(1.0);
    constructProperty_plant_tensor_scale_grav(1.0);
    constructProperty_plant_tensor_scale_musc(1.0);
    constructProperty_initial_lip_theta();
}

std::array<double, HeadNeckNeuralControllerAdaptive::kNumTheta> HeadNeckNeuralControllerAdaptive::getDefaultTheta12() const {
    std::array<double, kNumTheta> out = {{
        1.20, 3.50, 0.80,
        0.08, 0.62, 0.06, 0.20,
        2.20, 0.15,
        0.55, 0.18, 0.22
    }};
    const int n_prop = getProperty_initial_lip_theta().size();
    for (int i = 0; i < std::min(n_prop, kNumTheta); ++i) {
        out[i] = get_initial_lip_theta(i);
    }
    return out;
}

void HeadNeckNeuralControllerAdaptive::extendAddToSystem(SimTK::MultibodySystem& system) const {
    Super::extendAddToSystem(system);
    for (int k = 0; k < kNumTheta; ++k) {
        addStateVariable("adapt_theta_" + std::to_string(k), SimTK::Stage::Velocity);
    }
    for (int i = 0; i < kNumFxEntries; ++i) {
        addStateVariable("fx_pos_" + std::to_string(i), SimTK::Stage::Velocity);
        addStateVariable("fx_vel_" + std::to_string(i), SimTK::Stage::Velocity);
    }
    for (int i = 0; i < kNumCovEntries; ++i) {
        addStateVariable("adapt_P_" + std::to_string(i), SimTK::Stage::Velocity);
    }
}

void HeadNeckNeuralControllerAdaptive::extendConnectToModel(Model& model) {
    Super::extendConnectToModel(model);
    adaptive_geom_initialized = false;
    fx_history.clear();
}

void HeadNeckNeuralControllerAdaptive::initializeAdaptiveGeometry(const SimTK::State& state) const {
    if (!is_initialized) {
        initializeGeometryAndBaseline(state);
    }
    for (int k = 0; k < kNumTheta; ++k) {
        sv_adapt_theta[k] = traverseToStateVariable("adapt_theta_" + std::to_string(k));
    }
    for (int i = 0; i < kNumFxEntries; ++i) {
        sv_fx_pos[i] = traverseToStateVariable("fx_pos_" + std::to_string(i));
        sv_fx_vel[i] = traverseToStateVariable("fx_vel_" + std::to_string(i));
    }
    for (int i = 0; i < kNumCovEntries; ++i) {
        sv_adapt_P[i] = traverseToStateVariable("adapt_P_" + std::to_string(i));
    }

    // Horizontal gravitational Hessian eigenbasis for exact upright stability cone
    const SimTK::Vec3 g_world(0.0, -9.81, 0.0);
    const SimTK::Vec3 u_g = (~cached_R_A0_W) * (SimTK::Vec3(0.0, 1.0, 0.0));
    SimTK::Mat33 Pi_H(1.0);
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
            Pi_H(r, c) -= u_g[r] * u_g[c];

    int best_c = 0;
    double best_n = -1.0;
    for (int c = 0; c < 3; ++c) {
        const SimTK::Vec3 col(Pi_H(0, c), Pi_H(1, c), Pi_H(2, c));
        if (col.normSqr() > best_n) { best_n = col.normSqr(); best_c = c; }
    }
    const SimTK::Vec3 b1 = SimTK::Vec3(Pi_H(0, best_c), Pi_H(1, best_c), Pi_H(2, best_c)) / std::sqrt(std::max(1e-16, best_n));
    const SimTK::Vec3 b2 = (u_g % b1).normalize();

    const SimTK::Mat33 G_h = tensor_Kg3;
    const double h11 = ~b1 * (G_h * b1);
    const double h22 = ~b2 * (G_h * b2);
    const double h12 = ~b1 * (G_h * b2);
    const double th = 0.5 * std::atan2(2.0 * h12, h11 - h22);
    cone_eig_vec[0] = (std::cos(th) * b1 + std::sin(th) * b2).normalize();
    cone_eig_vec[1] = (-std::sin(th) * b1 + std::cos(th) * b2).normalize();

    const double s_G = std::max(1e-4, get_plant_tensor_scale_grav());
    const double s_M = std::max(1e-4, get_plant_tensor_scale_musc());
    const double s_sup = alertSupraAdaptive(get_urgency());
    const double s_spn = alertSpinalAdaptive(get_urgency());
    const double safety = std::max(0.0, get_upright_cone_safety());
    const double g_norm = g_world.norm();
    (void)g_norm;

    for (int a = 0; a < 2; ++a) {
        const SimTK::Vec3& ea = cone_eig_vec[a];
        cone_kg_eig[a] = std::max(0.0, ~ea * (tensor_Kg3 * ea));
        for (int k = 0; k < kNumTheta; ++k) cone_c_vec[a][k] = 0.0;
        cone_c_vec[a][0]  = s_sup * s_G * std::max(0.0, ~ea * (tensor_Kg3 * ea));
        cone_c_vec[a][1]  = s_sup * std::max(0.0, ~ea * (tensor_Kdisc3 * ea));
        cone_c_vec[a][9]  = s_spn * std::max(0.0, ~ea * (tensor_Kdisc3 * ea));
        cone_c_vec[a][10] = s_spn * s_M * std::max(0.0, ~ea * (tensor_Gmu3 * ea));
        cone_rhs[a] = safety * cone_kg_eig[a];
    }

    adaptive_geom_initialized = true;
}

void HeadNeckNeuralControllerAdaptive::projectThetaOntoCone(double theta[kNumTheta]) const {
    for (int k = 0; k < kNumTheta; ++k) {
        theta[k] = std::clamp(theta[k], 0.0, 30.0);
    }
    for (int pass = 0; pass < 3; ++pass) {
        for (int a = 0; a < 2; ++a) {
            double dot_v = 0.0, csq = 0.0;
            for (int k = 0; k < kNumTheta; ++k) {
                dot_v += cone_c_vec[a][k] * theta[k];
                csq   += cone_c_vec[a][k] * cone_c_vec[a][k];
            }
            const double viol = cone_rhs[a] - dot_v;
            if (viol > 0.0 && csq > 1e-12) {
                const double step = viol / csq;
                for (int k = 0; k < kNumTheta; ++k) {
                    theta[k] = std::clamp(theta[k] + step * cone_c_vec[a][k], 0.0, 30.0);
                }
            }
        }
    }
}

double HeadNeckNeuralControllerAdaptive::computeConeMargin(const double theta[kNumTheta]) const {
    double min_m = 1e12;
    for (int a = 0; a < 2; ++a) {
        double d = 0.0;
        for (int k = 0; k < kNumTheta; ++k) d += cone_c_vec[a][k] * theta[k];
        min_m = std::min(min_m, d - cone_rhs[a]);
    }
    return min_m;
}

void HeadNeckNeuralControllerAdaptive::extendInitStateFromProperties(SimTK::State& state) const {
    Super::extendInitStateFromProperties(state);
    fx_history.clear();
    const auto th_def = getDefaultTheta12();
    for (int k = 0; k < kNumTheta; ++k) {
        setStateVariableValue(state, "adapt_theta_" + std::to_string(k), std::clamp(th_def[k], 0.0, 30.0));
    }
    for (int i = 0; i < kNumFxEntries; ++i) {
        setStateVariableValue(state, "fx_pos_" + std::to_string(i), 0.0);
        setStateVariableValue(state, "fx_vel_" + std::to_string(i), 0.0);
    }
    const double p0 = std::max(1e-3, get_rls_cov_init());
    for (int r = 0; r < kNumTheta; ++r) {
        for (int c = r; c < kNumTheta; ++c) {
            setStateVariableValue(state, "adapt_P_" + std::to_string(upperTriIdx(r, c)), (r == c) ? p0 : 0.0);
        }
    }
}

void HeadNeckNeuralControllerAdaptive::readThetaFromState(const SimTK::State& state, double theta_out[kNumTheta]) const {
    for (int k = 0; k < kNumTheta; ++k) {
        theta_out[k] = sv_adapt_theta[k]
            ? sv_adapt_theta[k]->getValue(state)
            : getStateVariableValue(state, "adapt_theta_" + std::to_string(k));
    }
}

void HeadNeckNeuralControllerAdaptive::evaluateRawRegressorAndError(
    const SimTK::State& state,
    double Y_out[3][kNumTheta],
    SimTK::Vec3& e_adapt_out) const {
    if (!adaptive_geom_initialized) {
        initializeAdaptiveGeometry(state);
    }
    for (int r = 0; r < 3; ++r)
        for (int k = 0; k < kNumTheta; ++k) Y_out[r][k] = 0.0;

    const double s_I = std::max(1e-4, get_plant_tensor_scale_inertia());
    const double s_G = std::max(1e-4, get_plant_tensor_scale_grav());
    const double s_M = std::max(1e-4, get_plant_tensor_scale_musc());
    const SimTK::Mat33 I3_s  = s_I * tensor_I3;
    const SimTK::Mat33 I3h_s = s_I * tensor_I3_horiz;
    const SimTK::Mat33 Kg3_s = s_G * tensor_Kg3;
    const SimTK::Mat33 Kd3_s = tensor_Kdisc3;
    const SimTK::Mat33 Gm3_s = s_M * tensor_Gmu3;

    const double u_urg = get_urgency();
    const double s_sup = alertSupraAdaptive(u_urg);
    const double s_spn = alertSpinalAdaptive(u_urg);

    SimTK::Vec3 x_ton(0.0), x_ti(0.0), x_sc(0.0), v_sc(0.0), x_ph(0.0), v_ph(0.0), traj_xi(0.0), traj_om(0.0);
    for (int i = 0; i < 3; ++i) {
        x_ton[i]   = state_variable_tonic_state[i]  ? state_variable_tonic_state[i]->getValue(state)  : 0.0;
        x_ti[i]    = state_variable_tonic_int[i]    ? state_variable_tonic_int[i]->getValue(state)    : 0.0;
        x_sc[i]    = state_variable_canal_state[i]  ? state_variable_canal_state[i]->getValue(state)  : 0.0;
        v_sc[i]    = state_variable_canal_vel[i]    ? state_variable_canal_vel[i]->getValue(state)    : 0.0;
        x_ph[i]    = state_variable_phasic_state[i] ? state_variable_phasic_state[i]->getValue(state) : 0.0;
        v_ph[i]    = state_variable_phasic_vel[i]   ? state_variable_phasic_vel[i]->getValue(state)   : 0.0;
        traj_xi[i] = state_variable_traj_rot[i]     ? state_variable_traj_rot[i]->getValue(state)     : 0.0;
        traj_om[i] = state_variable_traj_vel[i]     ? state_variable_traj_vel[i]->getValue(state)     : 0.0;
    }

    // Semicircular canal angular acceleration state readout in frame A
    SimTK::Vec3 alpha_canal_A(0.0);
    if (cached_skull) {
        const SimTK::Vec3 om_sk_H = skullOmegaInBody(*cached_skull, state);
        const SimTK::Vec3 rp = right_canal_projection_matrix * om_sk_H;
        const SimTK::Vec3 lp = left_canal_projection_matrix * om_sk_H;
        const double cin[6] = {rp[0], rp[1], rp[2], lp[0], lp[1], lp[2]};
        const auto& cp0 = canal_filter_parameters[0];
        constexpr double reg_pb = 2.83 * (0.0027 / 0.0175);
        double rout[6] = {0.0};
        for (int ci = 0; ci < 6; ++ci) {
            const double x0 = state_variable_semicircular_canal[ci][0][0] ? state_variable_semicircular_canal[ci][0][0]->getValue(state) : 0.0;
            const double x1 = state_variable_semicircular_canal[ci][0][1] ? state_variable_semicircular_canal[ci][0][1]->getValue(state) : 0.0;
            rout[ci] = cp0.state_space_output_c0 * x0 + cp0.state_space_output_c1 * x1 + cp0.direct_feedthrough_d * cin[ci];
        }
        const SimTK::Vec3 reg_om_H = (0.5 / reg_pb) * (
            right_canal_inverse_matrix * SimTK::Vec3(rout[0], rout[1], rout[2]) +
            left_canal_inverse_matrix  * SimTK::Vec3(rout[3], rout[4], rout[5]));
        SimTK::Vec3 al_H(0.0);
        for (int i = 0; i < 3; ++i) {
            const double ls = state_variable_luen_omega[i] ? state_variable_luen_omega[i]->getValue(state) : 0.0;
            al_H[i] = (reg_om_H[i] - ls) / 0.0175;
        }
        alpha_canal_A = baseline_R_head_to_trunk.asMat33() * al_H;
    }

    // Decoded neck proprioceptive error in so(3)
    SimTK::Vec3 c_pos(0.0), c_vel(0.0);
    const int d = num_neck_dofs;
    const int M = static_cast<int>(active_muscle_indices.size());
    if (get_enable_decoder() && d > 0 && M > 0) {
        const int d_cap = std::min(d, 32);
        const int M_cap = std::min(M, 160);
        double dl_m[160] = {0.0}, vl_m[160] = {0.0};
        for (int m = 0; m < M_cap; ++m) {
            dl_m[m] = state_variable_spindle_length_change[m] ? state_variable_spindle_length_change[m]->getValue(state) : 0.0;
            vl_m[m] = state_variable_spindle_velocity[m] ? state_variable_spindle_velocity[m]->getValue(state) : 0.0;
        }
        double q_d[32] = {0.0}, qd_d[32] = {0.0};
        for (int r = 0; r < d_cap; ++r) {
            double sq = 0.0, sv = 0.0;
            for (int m = 0; m < M_cap; ++m) {
                const double dw = proprioceptive_decoder_d(r, m);
                sq += dw * dl_m[m];
                sv += dw * vl_m[m];
            }
            q_d[r] = sq;
            qd_d[r] = sv;
        }
        SimTK::Vec3 dec_xi(0.0), dec_om(0.0);
        for (int r = 0; r < 3; ++r) {
            for (int k = 0; k < d_cap; ++k) {
                dec_xi[r] += J_omega_d(r, k) * q_d[k];
                dec_om[r] += J_omega_d(r, k) * qd_d[k];
            }
        }
        const bool sp_cancels = get_enable_fusimotor() && get_enable_efference_cancellation();
        c_pos = sp_cancels ? dec_xi : (dec_xi - traj_xi);
        c_vel = sp_cancels ? dec_om : (dec_om - traj_om);
    }

    auto setCol = [&](int col_idx, const SimTK::Vec3& v) {
        Y_out[0][col_idx] = v[0];
        Y_out[1][col_idx] = v[1];
        Y_out[2][col_idx] = v[2];
    };

    const bool ton_on = get_enable_vcr() && get_enable_vcr_tonic();
    const bool sc_on  = get_enable_vcr() && get_enable_vcr_canal();
    const bool ph_on  = get_enable_vcr() && get_enable_vcr_phasic();
    const bool ccr_on = get_enable_ccr() && get_enable_ccr_task();

    if (ton_on) {
        setCol(0, s_sup * (Kg3_s * x_ton));
        setCol(1, s_sup * (Kd3_s * x_ton));
        setCol(2, s_sup * ((Kg3_s + 0.25 * Kd3_s) * x_ti));
    }
    if (sc_on) {
        setCol(3, s_sup * ((50.0 * I3_s) * x_sc));
        setCol(4, s_sup * (Gm3_s * x_sc));
        setCol(5, s_sup * ((0.15 * Gm3_s) * v_sc));
        setCol(6, s_sup * ((2.0 * I3h_s) * alpha_canal_A));
    }
    if (ph_on) {
        constexpr double inv_g = 1.0 / 9.81;
        setCol(7, (s_sup * inv_g) * (Gm3_s * x_ph));
        setCol(8, (s_sup * inv_g) * ((0.25 * Kg3_s) * v_ph));
    }
    if (ccr_on) {
        setCol(9,  s_spn * (Kd3_s * c_pos));
        setCol(10, s_spn * (Gm3_s * c_pos));
        setCol(11, s_spn * ((0.15 * Gm3_s) * c_vel));
    }

    e_adapt_out = SimTK::Vec3(0.0);
    if (cached_skull) {
        const SimTK::Mat33 R_HW = cached_skull->getTransformInGround(state).R().asMat33();
        const SimTK::Vec3 xi_space_A = (~cached_R_A0_W) * logSO3Adaptive(R_HW * (~baseline_R_head_to_world.asMat33()));
        const SimTK::Vec3 om_space_A = (~cached_R_A0_W) * cached_skull->getVelocityInGround(state)[0];
        const double cv = std::max(0.0, get_fx_error_vel_lead());
        e_adapt_out = (xi_space_A - traj_xi) + cv * (om_space_A - traj_om);
    }
}

void HeadNeckNeuralControllerAdaptive::sampleDelayedY(
    double current_time, const double Y_now[3][kNumTheta], double Y_del_out[3][kNumTheta]) const {
    const double dly = std::max(0.0, get_fx_delay_s());
    if (fx_history.empty() || dly <= 1e-6) {
        for (int r = 0; r < 3; ++r)
            for (int k = 0; k < kNumTheta; ++k) Y_del_out[r][k] = Y_now[r][k];
        return;
    }
    const double t_tgt = current_time - dly;
    auto cmp = [](const FxSample& a, double t) { return a.time < t; };
    auto it = std::lower_bound(fx_history.begin(), fx_history.end(), t_tgt, cmp);
    if (it == fx_history.end()) {
        const auto& bk = fx_history.back().y_flat;
        for (int r = 0; r < 3; ++r)
            for (int k = 0; k < kNumTheta; ++k) Y_del_out[r][k] = bk[r * kNumTheta + k];
        return;
    }
    if (it == fx_history.begin()) {
        const auto& fr = it->y_flat;
        for (int r = 0; r < 3; ++r)
            for (int k = 0; k < kNumTheta; ++k) Y_del_out[r][k] = fr[r * kNumTheta + k];
        return;
    }
    auto it0 = it;
    --it0;
    const double w = (it->time > it0->time) ? (t_tgt - it0->time) / (it->time - it0->time) : 0.0;
    const double omw = 1.0 - w;
    for (int r = 0; r < 3; ++r) {
        for (int k = 0; k < kNumTheta; ++k) {
            const int idx = r * kNumTheta + k;
            Y_del_out[r][k] = omw * it0->y_flat[idx] + w * it->y_flat[idx];
        }
    }
}

SimTK::Vec3 HeadNeckNeuralControllerAdaptive::computeAdaptiveWrenchOverride(
    const SimTK::State& state,
    const SimTK::Vec3& /*vcr_wrench*/,
    const SimTK::Vec3& /*ccr_wrench*/,
    bool& replace_reflex_wrench) const {
    double Y_now[3][kNumTheta];
    SimTK::Vec3 e_adp(0.0);
    evaluateRawRegressorAndError(state, Y_now, e_adp);

    const double t_sim = state.getTime();
    while (!fx_history.empty() && fx_history.back().time >= t_sim) {
        fx_history.pop_back();
    }
    FxSample smp;
    smp.time = t_sim;
    for (int r = 0; r < 3; ++r)
        for (int k = 0; k < kNumTheta; ++k) smp.y_flat[r * kNumTheta + k] = Y_now[r][k];
    fx_history.push_back(smp);
    while (!fx_history.empty() && fx_history.front().time < t_sim - 0.10) {
        fx_history.pop_front();
    }

    if (!get_use_lip_reflex_law()) {
        replace_reflex_wrench = false;
        return SimTK::Vec3(0.0);
    }

    double th[kNumTheta];
    readThetaFromState(state, th);
    projectThetaOntoCone(th);

    SimTK::Vec3 tau_lip(0.0);
    for (int r = 0; r < 3; ++r) {
        double acc = 0.0;
        for (int k = 0; k < kNumTheta; ++k) acc -= Y_now[r][k] * th[k];
        tau_lip[r] = acc;
    }
    replace_reflex_wrench = true;
    return tau_lip;
}

void HeadNeckNeuralControllerAdaptive::computeExtraStateDerivatives(const SimTK::State& state) const {
    double Y_now[3][kNumTheta];
    SimTK::Vec3 e_adp(0.0);
    evaluateRawRegressorAndError(state, Y_now, e_adp);

    double Y_del[3][kNumTheta];
    sampleDelayedY(state.getTime(), Y_now, Y_del);

    const double w_ref = std::max(0.5, get_fx_omega_ref());
    const double z_ref = std::max(0.05, get_fx_zeta_ref());
    const double w_sq = w_ref * w_ref;
    const double two_zw = 2.0 * z_ref * w_ref;
    const double c_v = std::max(0.0, get_fx_error_vel_lead());

    double Phi_f[3][kNumTheta];
    for (int r = 0; r < 3; ++r) {
        for (int k = 0; k < kNumTheta; ++k) {
            const int idx = r * kNumTheta + k;
            const double z = sv_fx_pos[idx]->getValue(state);
            const double v = sv_fx_vel[idx]->getValue(state);
            sv_fx_pos[idx]->setDerivative(state, v);
            sv_fx_vel[idx]->setDerivative(state, w_sq * (Y_del[r][k] - z) - two_zw * v);
            Phi_f[r][k] = z + c_v * v;
        }
    }

    if (!get_enable_adaptation()) {
        for (int k = 0; k < kNumTheta; ++k) sv_adapt_theta[k]->setDerivative(state, 0.0);
        for (int i = 0; i < kNumCovEntries; ++i) sv_adapt_P[i]->setDerivative(state, 0.0);
        return;
    }

    double th[kNumTheta];
    readThetaFromState(state, th);

    double P[kNumTheta][kNumTheta];
    double trP = 0.0;
    for (int r = 0; r < kNumTheta; ++r) {
        for (int c = r; c < kNumTheta; ++c) {
            const double pv = sv_adapt_P[upperTriIdx(r, c)]->getValue(state);
            P[r][c] = pv;
            P[c][r] = pv;
        }
        trP += P[r][r];
    }

    double norm_sq = 0.0;
    double grad_raw[kNumTheta] = {0.0};
    for (int k = 0; k < kNumTheta; ++k) {
        double gk = 0.0;
        for (int r = 0; r < 3; ++r) {
            const double phi = Phi_f[r][k];
            norm_sq += phi * phi;
            gk += phi * e_adp[r];
        }
        grad_raw[k] = gk;
    }

    const double m2 = 1.0 + norm_sq;
    const double gamma = std::max(0.0, get_adaptation_gain());
    double dth[kNumTheta] = {0.0};
    for (int i = 0; i < kNumTheta; ++i) {
        double s = 0.0;
        for (int j = 0; j < kNumTheta; ++j) s += P[i][j] * grad_raw[j];
        dth[i] = (gamma / m2) * s;
    }

    // Smooth box barriers [0, 30]
    for (int k = 0; k < kNumTheta; ++k) {
        if (th[k] <= 1e-4 && dth[k] < 0.0) dth[k] = 0.0;
        if (th[k] < 0.0) dth[k] += -40.0 * th[k];
        if (th[k] >= 29.9 && dth[k] > 0.0) dth[k] = 0.0;
    }

    // Exact P-metric convex upright stability cone smooth CBF tangent projection & restoration
    constexpr double kConeCbfGate = 0.35;
    for (int a = 0; a < 2; ++a) {
        double g_val = -cone_rhs[a];
        double c_dth = 0.0;
        double Pc[kNumTheta] = {0.0};
        for (int i = 0; i < kNumTheta; ++i) {
            g_val += cone_c_vec[a][i] * th[i];
            c_dth += cone_c_vec[a][i] * dth[i];
            double acc = 0.0;
            for (int j = 0; j < kNumTheta; ++j) acc += P[i][j] * cone_c_vec[a][j];
            Pc[i] = acc;
        }
        double cPc = 0.0;
        for (int i = 0; i < kNumTheta; ++i) cPc += cone_c_vec[a][i] * Pc[i];
        cPc = std::max(1e-8, cPc);
        if (g_val < kConeCbfGate && c_dth < 0.0) {
            const double u_cb = std::clamp((kConeCbfGate - g_val) / kConeCbfGate, 0.0, 1.0);
            const double w_cb = u_cb * u_cb * (3.0 - 2.0 * u_cb);
            const double alpha = w_cb * (c_dth / cPc);
            for (int i = 0; i < kNumTheta; ++i) dth[i] -= alpha * Pc[i];
        }
        if (g_val < 0.0) {
            const double restore = (-120.0 * g_val) / cPc;
            for (int i = 0; i < kNumTheta; ++i) dth[i] += restore * Pc[i];
        }
    }

    for (int k = 0; k < kNumTheta; ++k) {
        sv_adapt_theta[k]->setDerivative(state, dth[k]);
    }

    // Excitation-gated bounded-trace covariance ODE (no covariance windup during quiet periods)
    const double w_exc = norm_sq / (0.05 + norm_sq);
    const double lam_f = std::max(0.0, get_rls_forgetting_rate());
    const double p_max = std::max(0.5, get_rls_cov_max());
    const double forget_coef = w_exc * lam_f * (1.0 - trP / (static_cast<double>(kNumTheta) * p_max));

    double G_phi[kNumTheta][kNumTheta];
    for (int i = 0; i < kNumTheta; ++i) {
        for (int j = i; j < kNumTheta; ++j) {
            double s = 0.0;
            for (int r = 0; r < 3; ++r) s += Phi_f[r][i] * Phi_f[r][j];
            G_phi[i][j] = s;
            G_phi[j][i] = s;
        }
    }
    double GP[kNumTheta][kNumTheta];
    for (int i = 0; i < kNumTheta; ++i) {
        for (int j = 0; j < kNumTheta; ++j) {
            double s = 0.0;
            for (int q = 0; q < kNumTheta; ++q) s += G_phi[i][q] * P[q][j];
            GP[i][j] = s;
        }
    }

    for (int i = 0; i < kNumTheta; ++i) {
        for (int j = i; j < kNumTheta; ++j) {
            double pgp = 0.0;
            for (int q = 0; q < kNumTheta; ++q) pgp += P[i][q] * GP[q][j];
            const double dP_ij = forget_coef * P[i][j] - (gamma / m2) * pgp;
            sv_adapt_P[upperTriIdx(i, j)]->setDerivative(state, dP_ij);
        }
    }
}

SimTK::Vector HeadNeckNeuralControllerAdaptive::getAdaptThetaVec(const SimTK::State& state) const {
    if (!adaptive_geom_initialized) initializeAdaptiveGeometry(state);
    double th[kNumTheta];
    readThetaFromState(state, th);
    SimTK::Vector out(kNumTheta, 0.0);
    for (int k = 0; k < kNumTheta; ++k) out[k] = th[k];
    return out;
}

SimTK::Vec3 HeadNeckNeuralControllerAdaptive::getDbgLipWrench(const SimTK::State& state) const {
    double Y_now[3][kNumTheta];
    SimTK::Vec3 e_adp(0.0);
    evaluateRawRegressorAndError(state, Y_now, e_adp);
    double th[kNumTheta];
    readThetaFromState(state, th);
    SimTK::Vec3 tau(0.0);
    for (int r = 0; r < 3; ++r) {
        double acc = 0.0;
        for (int k = 0; k < kNumTheta; ++k) acc -= Y_now[r][k] * th[k];
        tau[r] = acc;
    }
    return tau;
}

SimTK::Vector HeadNeckNeuralControllerAdaptive::getDbgRawRegressorFlat(const SimTK::State& state) const {
    double Y_now[3][kNumTheta];
    SimTK::Vec3 e_adp(0.0);
    evaluateRawRegressorAndError(state, Y_now, e_adp);
    SimTK::Vector out(kNumFxEntries, 0.0);
    for (int r = 0; r < 3; ++r)
        for (int k = 0; k < kNumTheta; ++k) out[r * kNumTheta + k] = Y_now[r][k];
    return out;
}

SimTK::Vector HeadNeckNeuralControllerAdaptive::getDbgFxRegressorFlat(const SimTK::State& state) const {
    if (!adaptive_geom_initialized) initializeAdaptiveGeometry(state);
    const double c_v = std::max(0.0, get_fx_error_vel_lead());
    SimTK::Vector out(kNumFxEntries, 0.0);
    for (int i = 0; i < kNumFxEntries; ++i) {
        const double z = sv_fx_pos[i] ? sv_fx_pos[i]->getValue(state) : getStateVariableValue(state, "fx_pos_" + std::to_string(i));
        const double v = sv_fx_vel[i] ? sv_fx_vel[i]->getValue(state) : getStateVariableValue(state, "fx_vel_" + std::to_string(i));
        out[i] = z + c_v * v;
    }
    return out;
}

SimTK::Vec3 HeadNeckNeuralControllerAdaptive::getDbgAdaptErrorVec(const SimTK::State& state) const {
    double Y_now[3][kNumTheta];
    SimTK::Vec3 e_adp(0.0);
    evaluateRawRegressorAndError(state, Y_now, e_adp);
    return e_adp;
}

double HeadNeckNeuralControllerAdaptive::getDbgUprightConeMargin(const SimTK::State& state) const {
    if (!adaptive_geom_initialized) initializeAdaptiveGeometry(state);
    double th[kNumTheta];
    readThetaFromState(state, th);
    return computeConeMargin(th);
}
