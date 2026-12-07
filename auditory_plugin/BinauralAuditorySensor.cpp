#include "BinauralAuditorySensor.h"
#include <OpenSim/Simulation/Model/BodySet.h>
#include <OpenSim/Simulation/Model/Model.h>
#include <cmath>

namespace OpenSim {

namespace {

class AuditoryChunkEventHandler : public SimTK::PeriodicEventHandler {
public:
    AuditoryChunkEventHandler(const BinauralAuditorySensor* sensor, SimTK::Real interval_s)
        : SimTK::PeriodicEventHandler(interval_s), sensor_(sensor) {}

    void handleEvent(SimTK::State& state, SimTK::Real /*accuracy*/, bool& /*shouldTerminate*/) const override {
        if (sensor_) {
            sensor_->handleChunkTick(state);
        }
    }

private:
    const BinauralAuditorySensor* sensor_;
};

} // namespace

BinauralAuditorySensor::BinauralAuditorySensor() {
    constructProperties();
}

void BinauralAuditorySensor::constructProperties() {
    constructProperty_head_body_name("skull");
    constructProperty_trunk_body_name("torso");
    constructProperty_hrtf_bank_path("osim_files/hrtf/hutubs_pp1_meas_sh.bin");
    constructProperty_decoder_hrtf_bank_path("");

    constructProperty_room_center_m(SimTK::Vec3(0.0, 0.8, 0.0));
    constructProperty_room_dimensions_m(SimTK::Vec3(5.0, 4.0, 10.0)); // depth=5m, height=4m, width=10m
    constructProperty_room_rt60_s(0.45);
    constructProperty_enable_room_reverb(true);
    constructProperty_enable_torso_reflection(true);

    constructProperty_left_ear_gain(1.0);
    constructProperty_right_ear_gain(1.0);
    constructProperty_ohc_health_L(1.0);
    constructProperty_ohc_health_R(1.0);
    constructProperty_ihc_health_L(1.0);
    constructProperty_ihc_health_R(1.0);
    constructProperty_itd_weight(1.0);
    constructProperty_ild_weight(1.0);
    constructProperty_dcn_spectral_weight(1.0);
    constructProperty_precedence_echo_suppress(0.92);
    constructProperty_use_wallach_advection(true);
    constructProperty_use_skull_omega_for_wallach(true);
    constructProperty_wallach_omega_bias_head(SimTK::Vec3(0.0, 0.0, 0.0));

    constructProperty_num_speakers(1);

    constructProperty_speaker0_pos_world(SimTK::Vec3(2.0, 0.4848, 0.0));
    constructProperty_speaker0_gain(0.5);
    constructProperty_speaker0_freq_hz(1000.0);
    constructProperty_speaker0_onset_s(0.0);
    constructProperty_speaker0_duration_s(-1.0);
    constructProperty_speaker0_signal_mode(0);

    constructProperty_speaker1_pos_world(SimTK::Vec3(-2.0, 0.4848, 0.0));
    constructProperty_speaker1_gain(0.0);
    constructProperty_speaker1_freq_hz(1000.0);
    constructProperty_speaker1_onset_s(0.0);
    constructProperty_speaker1_duration_s(-1.0);
    constructProperty_speaker1_signal_mode(0);

    constructProperty_speaker2_pos_world(SimTK::Vec3(0.0, 0.4848, -2.5));
    constructProperty_speaker2_gain(0.0);
    constructProperty_speaker2_freq_hz(1000.0);
    constructProperty_speaker2_onset_s(0.0);
    constructProperty_speaker2_duration_s(-1.0);
    constructProperty_speaker2_signal_mode(0);

    constructProperty_speaker3_pos_world(SimTK::Vec3(0.0, 0.4848, +2.5));
    constructProperty_speaker3_gain(0.0);
    constructProperty_speaker3_freq_hz(1000.0);
    constructProperty_speaker3_onset_s(0.0);
    constructProperty_speaker3_duration_s(-1.0);
    constructProperty_speaker3_signal_mode(0);

    constructProperty_speaker4_pos_world(SimTK::Vec3(1.5, 1.5, -1.5));
    constructProperty_speaker4_gain(0.0);
    constructProperty_speaker4_freq_hz(1000.0);
    constructProperty_speaker4_onset_s(0.0);
    constructProperty_speaker4_duration_s(-1.0);
    constructProperty_speaker4_signal_mode(0);

    constructProperty_speaker5_pos_world(SimTK::Vec3(1.5, 1.5, +1.5));
    constructProperty_speaker5_gain(0.0);
    constructProperty_speaker5_freq_hz(1000.0);
    constructProperty_speaker5_onset_s(0.0);
    constructProperty_speaker5_duration_s(-1.0);
    constructProperty_speaker5_signal_mode(0);
}

std::array<SpeakerSpec, AuditoryDSPState::kMaxSpeakers> BinauralAuditorySensor::collectSpeakers() const {
    std::array<SpeakerSpec, AuditoryDSPState::kMaxSpeakers> spks{};
    spks[0] = {get_speaker0_pos_world(), get_speaker0_gain(), get_speaker0_freq_hz(),
               get_speaker0_onset_s(), get_speaker0_duration_s(), get_speaker0_signal_mode()};
    spks[1] = {get_speaker1_pos_world(), get_speaker1_gain(), get_speaker1_freq_hz(),
               get_speaker1_onset_s(), get_speaker1_duration_s(), get_speaker1_signal_mode()};
    spks[2] = {get_speaker2_pos_world(), get_speaker2_gain(), get_speaker2_freq_hz(),
               get_speaker2_onset_s(), get_speaker2_duration_s(), get_speaker2_signal_mode()};
    spks[3] = {get_speaker3_pos_world(), get_speaker3_gain(), get_speaker3_freq_hz(),
               get_speaker3_onset_s(), get_speaker3_duration_s(), get_speaker3_signal_mode()};
    spks[4] = {get_speaker4_pos_world(), get_speaker4_gain(), get_speaker4_freq_hz(),
               get_speaker4_onset_s(), get_speaker4_duration_s(), get_speaker4_signal_mode()};
    spks[5] = {get_speaker5_pos_world(), get_speaker5_gain(), get_speaker5_freq_hz(),
               get_speaker5_onset_s(), get_speaker5_duration_s(), get_speaker5_signal_mode()};
    return spks;
}

AuditorySimParams BinauralAuditorySensor::collectParams() const {
    AuditorySimParams p;
    p.room_center_m = get_room_center_m();
    p.room_dimensions_m = get_room_dimensions_m();
    p.room_rt60_s = get_room_rt60_s();
    p.enable_room_reverb = get_enable_room_reverb();
    p.enable_torso_reflection = get_enable_torso_reflection();
    p.left_ear_gain = get_left_ear_gain();
    p.right_ear_gain = get_right_ear_gain();
    p.ohc_health_L = get_ohc_health_L();
    p.ohc_health_R = get_ohc_health_R();
    p.ihc_health_L = get_ihc_health_L();
    p.ihc_health_R = get_ihc_health_R();
    p.itd_weight = get_itd_weight();
    p.ild_weight = get_ild_weight();
    p.dcn_spectral_weight = get_dcn_spectral_weight();
    p.precedence_echo_suppress = get_precedence_echo_suppress();
    p.use_wallach_advection = get_use_wallach_advection();
    p.use_skull_omega_for_wallach = get_use_skull_omega_for_wallach();
    p.wallach_omega_bias_head = get_wallach_omega_bias_head();
    return p;
}

void BinauralAuditorySensor::extendConnectToModel(Model& model) {
    Super::extendConnectToModel(model);
    cached_skull_ = model.getBodySet().contains(get_head_body_name())
        ? &model.getBodySet().get(get_head_body_name()) : nullptr;
    cached_trunk_ = model.getBodySet().contains(get_trunk_body_name())
        ? &model.getBodySet().get(get_trunk_body_name()) : nullptr;

    core_ = std::make_shared<AuditoryAcousticCore>();
    core_->init(get_hrtf_bank_path(), get_decoder_hrtf_bank_path(), collectSpeakers());
}

void BinauralAuditorySensor::extendAddToSystem(SimTK::MultibodySystem& system) const {
    Super::extendAddToSystem(system);

    addDiscreteVariable("dv_dir_x", SimTK::Stage::Dynamics);
    addDiscreteVariable("dv_dir_y", SimTK::Stage::Dynamics);
    addDiscreteVariable("dv_dir_z", SimTK::Stage::Dynamics);
    addDiscreteVariable("dv_anchor_x", SimTK::Stage::Dynamics);
    addDiscreteVariable("dv_anchor_y", SimTK::Stage::Dynamics);
    addDiscreteVariable("dv_anchor_z", SimTK::Stage::Dynamics);
    addDiscreteVariable("dv_certainty", SimTK::Stage::Dynamics);
    addDiscreteVariable("dv_itd_sec", SimTK::Stage::Dynamics);
    addDiscreteVariable("dv_ild_db", SimTK::Stage::Dynamics);
    addDiscreteVariable("dv_chunks", SimTK::Stage::Dynamics);
    addDiscreteVariable("dv_ihc_vs", SimTK::Stage::Dynamics);
    addDiscreteVariable("dv_cochlea_db", SimTK::Stage::Dynamics);
    addDiscreteVariable("dv_ear_freq_L", SimTK::Stage::Dynamics);
    addDiscreteVariable("dv_comb_db", SimTK::Stage::Dynamics);
    addDiscreteVariable("dv_bm_probe_L", SimTK::Stage::Dynamics);
    addDiscreteVariable("dv_ear_rms_L", SimTK::Stage::Dynamics);
    addDiscreteVariable("dv_ear_rms_R", SimTK::Stage::Dynamics);

    system.addEventHandler(new AuditoryChunkEventHandler(this, AuditoryDSPState::kDtChunk));
}

void BinauralAuditorySensor::extendInitStateFromProperties(SimTK::State& state) const {
    Super::extendInitStateFromProperties(state);

    if (!core_) {
        core_ = std::make_shared<AuditoryAcousticCore>();
        core_->init(get_hrtf_bank_path(), get_decoder_hrtf_bank_path(), collectSpeakers());
    } else {
        core_->reset(collectSpeakers());
    }

    setDiscreteVariableValue(state, "dv_dir_x", 1.0);
    setDiscreteVariableValue(state, "dv_dir_y", 0.0);
    setDiscreteVariableValue(state, "dv_dir_z", 0.0);
    setDiscreteVariableValue(state, "dv_anchor_x", 1.0);
    setDiscreteVariableValue(state, "dv_anchor_y", 0.0);
    setDiscreteVariableValue(state, "dv_anchor_z", 0.0);
    setDiscreteVariableValue(state, "dv_certainty", 0.0);
    setDiscreteVariableValue(state, "dv_itd_sec", 0.0);
    setDiscreteVariableValue(state, "dv_ild_db", 0.0);
    setDiscreteVariableValue(state, "dv_chunks", 0.0);
    setDiscreteVariableValue(state, "dv_ihc_vs", 0.0);
    setDiscreteVariableValue(state, "dv_cochlea_db", -120.0);
    setDiscreteVariableValue(state, "dv_ear_freq_L", 0.0);
    setDiscreteVariableValue(state, "dv_comb_db", 0.0);
    setDiscreteVariableValue(state, "dv_bm_probe_L", 0.0);
    setDiscreteVariableValue(state, "dv_ear_rms_L", 0.0);
    setDiscreteVariableValue(state, "dv_ear_rms_R", 0.0);
}

void BinauralAuditorySensor::handleChunkTick(SimTK::State& state) const {
    // Only process committed 2 ms ticks for t > 0
    if (state.getTime() < 1e-6 || !core_) return;

    const Model& model = getModel();
    model.realizeVelocity(state);

    SimTK::Transform X_WH;
    SimTK::Vec3 v_WH(0.0);
    SimTK::Vec3 omega_WH(0.0);
    if (cached_skull_) {
        X_WH = cached_skull_->getTransformInGround(state);
        const SimTK::SpatialVec V_WH = cached_skull_->getVelocityInGround(state);
        omega_WH = V_WH[0];
        v_WH = V_WH[1];
    }
    SimTK::Transform X_WT;
    if (cached_trunk_) {
        X_WT = cached_trunk_->getTransformInGround(state);
    }

    const auto speakers = collectSpeakers();
    const long long state_chunks = static_cast<long long>(std::llround(getDiscreteVariableValue(state, "dv_chunks")));
    core_->syncToChunk(state_chunks, speakers);

    core_->stepChunk(X_WH, v_WH, omega_WH, X_WT, get_num_speakers(), speakers, collectParams());

    setDiscreteVariableValue(state, "dv_dir_x", core_->st.out_dir_H[0]);
    setDiscreteVariableValue(state, "dv_dir_y", core_->st.out_dir_H[1]);
    setDiscreteVariableValue(state, "dv_dir_z", core_->st.out_dir_H[2]);
    setDiscreteVariableValue(state, "dv_anchor_x", core_->st.out_anchor_W[0]);
    setDiscreteVariableValue(state, "dv_anchor_y", core_->st.out_anchor_W[1]);
    setDiscreteVariableValue(state, "dv_anchor_z", core_->st.out_anchor_W[2]);
    setDiscreteVariableValue(state, "dv_certainty", core_->st.out_certainty);
    setDiscreteVariableValue(state, "dv_itd_sec", core_->st.out_itd_s);
    setDiscreteVariableValue(state, "dv_ild_db", core_->st.out_ild_db);
    setDiscreteVariableValue(state, "dv_chunks", double(core_->st.committed_chunks));
    setDiscreteVariableValue(state, "dv_ihc_vs", core_->st.out_ihc_vector_strength);
    setDiscreteVariableValue(state, "dv_cochlea_db", core_->st.out_cochlea_out_db);
    setDiscreteVariableValue(state, "dv_ear_freq_L", core_->st.out_ear_freq_L_hz);
    setDiscreteVariableValue(state, "dv_comb_db", core_->st.out_comb_contrast_db);
    setDiscreteVariableValue(state, "dv_bm_probe_L", core_->st.out_bm_probe_L);
    setDiscreteVariableValue(state, "dv_ear_rms_L", core_->st.out_ear_rms_L);
    setDiscreteVariableValue(state, "dv_ear_rms_R", core_->st.out_ear_rms_R);
}

SimTK::Vec3 BinauralAuditorySensor::getAuditoryDirHead(const SimTK::State& s) const {
    return SimTK::Vec3(
        getDiscreteVariableValue(s, "dv_dir_x"),
        getDiscreteVariableValue(s, "dv_dir_y"),
        getDiscreteVariableValue(s, "dv_dir_z")
    );
}

SimTK::Vec3 BinauralAuditorySensor::getAuditoryAnchorWorld(const SimTK::State& s) const {
    return SimTK::Vec3(
        getDiscreteVariableValue(s, "dv_anchor_x"),
        getDiscreteVariableValue(s, "dv_anchor_y"),
        getDiscreteVariableValue(s, "dv_anchor_z")
    );
}

double BinauralAuditorySensor::getAuditoryCertainty(const SimTK::State& s) const {
    return getDiscreteVariableValue(s, "dv_certainty");
}

double BinauralAuditorySensor::getAuditoryItdSec(const SimTK::State& s) const {
    return getDiscreteVariableValue(s, "dv_itd_sec");
}

double BinauralAuditorySensor::getAuditoryIldDb(const SimTK::State& s) const {
    return getDiscreteVariableValue(s, "dv_ild_db");
}

double BinauralAuditorySensor::getAuditoryCommittedChunks(const SimTK::State& s) const {
    return getDiscreteVariableValue(s, "dv_chunks");
}

double BinauralAuditorySensor::getAuditoryIhcVectorStrength(const SimTK::State& s) const {
    return getDiscreteVariableValue(s, "dv_ihc_vs");
}

double BinauralAuditorySensor::getAuditoryCochleaOutDb(const SimTK::State& s) const {
    return getDiscreteVariableValue(s, "dv_cochlea_db");
}

double BinauralAuditorySensor::getAuditoryEarFreqLHz(const SimTK::State& s) const {
    return getDiscreteVariableValue(s, "dv_ear_freq_L");
}

double BinauralAuditorySensor::getAuditoryCombContrastDb(const SimTK::State& s) const {
    return getDiscreteVariableValue(s, "dv_comb_db");
}

double BinauralAuditorySensor::getAuditoryBmProbeL(const SimTK::State& s) const {
    return getDiscreteVariableValue(s, "dv_bm_probe_L");
}

double BinauralAuditorySensor::getAuditoryEarRmsL(const SimTK::State& s) const {
    return getDiscreteVariableValue(s, "dv_ear_rms_L");
}

double BinauralAuditorySensor::getAuditoryEarRmsR(const SimTK::State& s) const {
    return getDiscreteVariableValue(s, "dv_ear_rms_R");
}

} // namespace OpenSim
