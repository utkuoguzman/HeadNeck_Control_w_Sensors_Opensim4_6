#ifndef OPENSIM_HEAD_NECK_NEURAL_CONTROLLER_ADAPTIVE_H_
#define OPENSIM_HEAD_NECK_NEURAL_CONTROLLER_ADAPTIVE_H_

#include "HeadNeckNeuralController.h"
#include "RegisterTypes_osimHeadNeckNeuralAdaptive.h"
#include <array>
#include <deque>
#include <vector>

namespace OpenSim {

class OSIMHEADNECKNEURALADAPTIVE_API HeadNeckNeuralControllerAdaptive : public HeadNeckNeuralController {
OpenSim_DECLARE_CONCRETE_OBJECT(HeadNeckNeuralControllerAdaptive, HeadNeckNeuralController);

public:
    OpenSim_DECLARE_PROPERTY(enable_adaptation, bool, "If true, runs continuous Filtered-X RLS adaptation without time freeze (default: true)");
    OpenSim_DECLARE_PROPERTY(use_lip_reflex_law, bool, "If true, uses coordinate-free LIP reflex torque law (default: true)");
    OpenSim_DECLARE_PROPERTY(use_residual_lip_law, bool, "If true, adds incremental delta-LIP torque on top of calibrated reflexes starting from delta_theta=0 (default: false)");
    OpenSim_DECLARE_PROPERTY(enable_extended_17d_lip, bool, "If true, enables +5 cortical SO(3) and nullspace station LIP columns for 17D total (default: false)");
    OpenSim_DECLARE_PROPERTY(residual_theta_bound, double, "Symmetric parameter box bound [-B, +B] in residual delta-LIP mode (default: 15.0)");
    OpenSim_DECLARE_PROPERTY(adaptation_gain, double, "Normalized RLS adaptation rate gain gamma_adapt (default: 12.0)");
    OpenSim_DECLARE_PROPERTY(rls_forgetting_rate, double, "Excitation-gated bounded-trace covariance forgetting rate (default: 0.80)");
    OpenSim_DECLARE_PROPERTY(rls_cov_init, double, "Initial isotropic RLS covariance diagonal P0 (default: 4.0)");
    OpenSim_DECLARE_PROPERTY(rls_cov_max, double, "Maximum per-parameter covariance trace target P_max (default: 20.0)");
    OpenSim_DECLARE_PROPERTY(fx_delay_s, double, "Internal plant-reference transport delay for Filtered-X alignment (default: 0.012 s)");
    OpenSim_DECLARE_PROPERTY(fx_omega_ref, double, "Natural frequency of 2nd-order Filtered-X plant reference filter (default: 14.5 rad/s)");
    OpenSim_DECLARE_PROPERTY(fx_zeta_ref, double, "Damping ratio of 2nd-order Filtered-X plant reference filter (default: 0.65)");
    OpenSim_DECLARE_PROPERTY(fx_error_vel_lead, double, "Error velocity lead c_v shaping Filtered-X and tracking error (default: 0.012 s)");
    OpenSim_DECLARE_PROPERTY(upright_cone_safety, double, "Minimum postural stiffness factor above gravitational Hessian eigenvalues (default: 1.05)");
    OpenSim_DECLARE_PROPERTY(plant_tensor_scale_inertia, double, "Optional scale on internal kinetic tensor prior I_3 (default: 1.0)");
    OpenSim_DECLARE_PROPERTY(plant_tensor_scale_grav, double, "Optional scale on internal gravitational tensor prior K_g,3 (default: 1.0)");
    OpenSim_DECLARE_PROPERTY(plant_tensor_scale_musc, double, "Optional scale on internal muscle-capacity tensor prior G_mu,3 (default: 1.0)");
    OpenSim_DECLARE_LIST_PROPERTY(initial_lip_theta, double, "Optional 12-element or 17-element initial LIP parameter vector theta_0");

    HeadNeckNeuralControllerAdaptive();

    OpenSim_DECLARE_OUTPUT(adapt_theta, SimTK::Vector, getAdaptThetaVec, SimTK::Stage::Velocity);
    OpenSim_DECLARE_OUTPUT(dbg_lip_wrench, SimTK::Vec3, getDbgLipWrench, SimTK::Stage::Velocity);
    OpenSim_DECLARE_OUTPUT(dbg_raw_regressor_flat, SimTK::Vector, getDbgRawRegressorFlat, SimTK::Stage::Velocity);
    OpenSim_DECLARE_OUTPUT(dbg_fx_regressor_flat, SimTK::Vector, getDbgFxRegressorFlat, SimTK::Stage::Velocity);
    OpenSim_DECLARE_OUTPUT(dbg_ext17_raw_flat, SimTK::Vector, getDbgExt17RawFlat, SimTK::Stage::Velocity);
    OpenSim_DECLARE_OUTPUT(dbg_ext17_fx_flat, SimTK::Vector, getDbgExt17FxFlat, SimTK::Stage::Velocity);
    OpenSim_DECLARE_OUTPUT(dbg_adapt_error_vec, SimTK::Vec3, getDbgAdaptErrorVec, SimTK::Stage::Velocity);
    OpenSim_DECLARE_OUTPUT(dbg_trans_adapt_error_vec, SimTK::Vec3, getDbgTransAdaptErrorVec, SimTK::Stage::Velocity);
    OpenSim_DECLARE_OUTPUT(dbg_upright_cone_margin, double, getDbgUprightConeMargin, SimTK::Stage::Velocity);

    SimTK::Vector getAdaptThetaVec(const SimTK::State& state) const;
    SimTK::Vec3 getDbgLipWrench(const SimTK::State& state) const;
    SimTK::Vector getDbgRawRegressorFlat(const SimTK::State& state) const;
    SimTK::Vector getDbgFxRegressorFlat(const SimTK::State& state) const;
    SimTK::Vector getDbgExt17RawFlat(const SimTK::State& state) const;
    SimTK::Vector getDbgExt17FxFlat(const SimTK::State& state) const;
    SimTK::Vec3 getDbgAdaptErrorVec(const SimTK::State& state) const;
    SimTK::Vec3 getDbgTransAdaptErrorVec(const SimTK::State& state) const;
    double getDbgUprightConeMargin(const SimTK::State& state) const;

protected:
    void extendAddToSystem(SimTK::MultibodySystem& system) const override;
    void extendConnectToModel(Model& model) override;
    void extendInitStateFromProperties(SimTK::State& state) const override;

    void computeExtraStateDerivatives(const SimTK::State& state) const override;
    SimTK::Vec3 computeAdaptiveWrenchOverride(
        const SimTK::State& state,
        const SimTK::Vec3& vcr_wrench,
        const SimTK::Vec3& ccr_wrench,
        bool& replace_reflex_wrench) const override;
    void addAdaptiveNullspaceWrench(
        const SimTK::State& state,
        int d_cap,
        const SimTK::Matrix& active_null_proj,
        double* null_tot_d) const override;

private:
    static constexpr int kNumLegacyTheta = 12;
    static constexpr int kMaxTheta = 17;
    static constexpr int kLegacyFxEntries = 36;
    static constexpr int kMaxFxEntries = 51;   // 3 * 17
    static constexpr int kMaxCovEntries = 153; // 17 * 18 / 2

    mutable bool adaptive_geom_initialized = false;
    mutable SimTK::Vec3 cached_p_rel_T0{0.0};
    mutable const StateVariable* sv_adapt_theta[kMaxTheta] = {nullptr};
    mutable const StateVariable* sv_fx_pos[kMaxFxEntries] = {nullptr};
    mutable const StateVariable* sv_fx_vel[kMaxFxEntries] = {nullptr};
    mutable const StateVariable* sv_adapt_P[kMaxCovEntries] = {nullptr};

    mutable SimTK::Vec3 cone_eig_vec[2] = {SimTK::Vec3(1.0, 0.0, 0.0), SimTK::Vec3(0.0, 0.0, 1.0)};
    mutable double cone_kg_eig[2] = {0.0, 0.0};
    mutable double cone_c_vec[2][kMaxTheta] = {{0.0}};
    mutable double cone_rhs_legacy[2] = {0.0, 0.0};
    mutable double cone_rhs_residual[2] = {0.0, 0.0};

    struct FxSample {
        double time = 0.0;
        std::array<double, kMaxFxEntries> y_flat{};
    };
    mutable std::deque<FxSample> fx_history;

    int activeThetaDim() const;
    double activeConeRhs(int axis) const;
    void initializeAdaptiveGeometry(const SimTK::State& state) const;
    std::array<double, kMaxTheta> getDefaultTheta() const;
    void readThetaFromState(const SimTK::State& state, double theta_out[kMaxTheta]) const;
    void projectThetaOntoCone(double theta[kMaxTheta]) const;
    double computeConeMargin(const double theta[kMaxTheta]) const;
    void computeStationState(
        const SimTK::State& state,
        SimTK::Vec3& p_sta_A_out,
        SimTK::Vec3& v_sta_A_out) const;
    void evaluateExtendedRegressorAndErrors(
        const SimTK::State& state,
        double Y_out[3][kMaxTheta],
        SimTK::Vec3& e_rot_out,
        SimTK::Vec3& e_trans_out,
        SimTK::Vec3& e_sh_cmd_out,
        SimTK::Vec3& e_sh_vcmd_out,
        double& g_sh_out,
        double& e_eng_out) const;
    void sampleDelayedY17(double current_time, const double Y_now[3][kMaxTheta], double Y_del_out[3][kMaxTheta]) const;
};

} // namespace OpenSim

#endif // OPENSIM_HEAD_NECK_NEURAL_CONTROLLER_ADAPTIVE_H_
