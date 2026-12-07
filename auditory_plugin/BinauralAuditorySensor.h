#ifndef OPENSIM_BINAURAL_AUDITORY_SENSOR_H
#define OPENSIM_BINAURAL_AUDITORY_SENSOR_H

#include "osimAuditoryDLL.h"
#include "AuditoryAcousticCore.h"
#include <OpenSim/Simulation/Model/ModelComponent.h>
#include <memory>

namespace OpenSim {

class Body;

class OSIMAUDITORY_API BinauralAuditorySensor : public ModelComponent {
    OpenSim_DECLARE_CONCRETE_OBJECT(BinauralAuditorySensor, ModelComponent);
public:
    OpenSim_DECLARE_PROPERTY(head_body_name, std::string, "Name of skull/head body in Model BodySet (default: skull)");
    OpenSim_DECLARE_PROPERTY(trunk_body_name, std::string, "Name of torso/trunk body for shoulder bounce reflection (default: torso)");
    OpenSim_DECLARE_PROPERTY(hrtf_bank_path, std::string, "Path to binary AHRF spherical-harmonic HRTF bank used for acoustic rendering");
    OpenSim_DECLARE_PROPERTY(decoder_hrtf_bank_path, std::string, "Optional separate binary AHRF template bank for the brain S^2 decoder (empty = matched)");

    // 10m x 4m x 5m default room geometry
    OpenSim_DECLARE_PROPERTY(room_center_m, SimTK::Vec3, "Room center coordinates in ground frame [m]");
    OpenSim_DECLARE_PROPERTY(room_dimensions_m, SimTK::Vec3, "Room extents (X depth, Y height, Z width) in ground frame [m]");
    OpenSim_DECLARE_PROPERTY(room_rt60_s, double, "Target broadband RT60 reverberation time [s]");
    OpenSim_DECLARE_PROPERTY(enable_room_reverb, bool, "Include 24-image ISM early reflections and 4-delay Householder FDN tail");
    OpenSim_DECLARE_PROPERTY(enable_torso_reflection, bool, "Include 3D torso ellipsoid specular shoulder bounce comb reflection");

    // Cochlear / neural cue gains & lesion flags
    OpenSim_DECLARE_PROPERTY(left_ear_gain, double, "Outer/middle ear linear sensitivity gain on left ear (0 = deaf)");
    OpenSim_DECLARE_PROPERTY(right_ear_gain, double, "Outer/middle ear linear sensitivity gain on right ear (0 = deaf)");
    OpenSim_DECLARE_PROPERTY(ohc_health_L, double, "Left cochlea outer hair cell active gain health in [0, 1]");
    OpenSim_DECLARE_PROPERTY(ohc_health_R, double, "Right cochlea outer hair cell active gain health in [0, 1]");
    OpenSim_DECLARE_PROPERTY(ihc_health_L, double, "Left cochlea inner hair cell transduction health in [0, 1]");
    OpenSim_DECLARE_PROPERTY(ihc_health_R, double, "Right cochlea inner hair cell transduction health in [0, 1]");
    OpenSim_DECLARE_PROPERTY(itd_weight, double, "MSO ITD cue weight in S^2 Bayesian likelihood");
    OpenSim_DECLARE_PROPERTY(ild_weight, double, "LSO ILD cue weight in S^2 Bayesian likelihood");
    OpenSim_DECLARE_PROPERTY(dcn_spectral_weight, double, "DCN Type-IV spectral notch weight in S^2 Bayesian likelihood");
    OpenSim_DECLARE_PROPERTY(precedence_echo_suppress, double, "IC echo-suppression strength after onset wavefront in [0, 1]");
    OpenSim_DECLARE_PROPERTY(use_wallach_advection, bool, "Advect S^2 auditory belief by head angular velocity to resolve cone-of-confusion ambiguity");
    OpenSim_DECLARE_PROPERTY(use_skull_omega_for_wallach, bool, "Include true skull angular velocity in Wallach prediction");
    OpenSim_DECLARE_PROPERTY(wallach_omega_bias_head, SimTK::Vec3, "Additive angular-velocity bias in skull frame for audiogyral illusion probes [rad/s]");

    // Up to 6 stationary world loudspeakers (Python PropertyHelper-compatible flat slots)
    OpenSim_DECLARE_PROPERTY(num_speakers, int, "Active world speaker count in [0..6]");
    OpenSim_DECLARE_PROPERTY(speaker0_pos_world, SimTK::Vec3, "Speaker 0 world position [m]");
    OpenSim_DECLARE_PROPERTY(speaker0_gain, double, "Speaker 0 amplitude gain");
    OpenSim_DECLARE_PROPERTY(speaker0_freq_hz, double, "Speaker 0 tone frequency when signal_mode=1 [Hz]");
    OpenSim_DECLARE_PROPERTY(speaker0_onset_s, double, "Speaker 0 onset time [s]");
    OpenSim_DECLARE_PROPERTY(speaker0_duration_s, double, "Speaker 0 duration [s] (<= 0 continuous)");
    OpenSim_DECLARE_PROPERTY(speaker0_signal_mode, int, "Speaker 0 signal mode: 0=noise, 1=tone, 2=click, 3=modulated");

    OpenSim_DECLARE_PROPERTY(speaker1_pos_world, SimTK::Vec3, "Speaker 1 world position [m]");
    OpenSim_DECLARE_PROPERTY(speaker1_gain, double, "Speaker 1 amplitude gain");
    OpenSim_DECLARE_PROPERTY(speaker1_freq_hz, double, "Speaker 1 tone frequency [Hz]");
    OpenSim_DECLARE_PROPERTY(speaker1_onset_s, double, "Speaker 1 onset time [s]");
    OpenSim_DECLARE_PROPERTY(speaker1_duration_s, double, "Speaker 1 duration [s]");
    OpenSim_DECLARE_PROPERTY(speaker1_signal_mode, int, "Speaker 1 signal mode");

    OpenSim_DECLARE_PROPERTY(speaker2_pos_world, SimTK::Vec3, "Speaker 2 world position [m]");
    OpenSim_DECLARE_PROPERTY(speaker2_gain, double, "Speaker 2 amplitude gain");
    OpenSim_DECLARE_PROPERTY(speaker2_freq_hz, double, "Speaker 2 tone frequency [Hz]");
    OpenSim_DECLARE_PROPERTY(speaker2_onset_s, double, "Speaker 2 onset time [s]");
    OpenSim_DECLARE_PROPERTY(speaker2_duration_s, double, "Speaker 2 duration [s]");
    OpenSim_DECLARE_PROPERTY(speaker2_signal_mode, int, "Speaker 2 signal mode");

    OpenSim_DECLARE_PROPERTY(speaker3_pos_world, SimTK::Vec3, "Speaker 3 world position [m]");
    OpenSim_DECLARE_PROPERTY(speaker3_gain, double, "Speaker 3 amplitude gain");
    OpenSim_DECLARE_PROPERTY(speaker3_freq_hz, double, "Speaker 3 tone frequency [Hz]");
    OpenSim_DECLARE_PROPERTY(speaker3_onset_s, double, "Speaker 3 onset time [s]");
    OpenSim_DECLARE_PROPERTY(speaker3_duration_s, double, "Speaker 3 duration [s]");
    OpenSim_DECLARE_PROPERTY(speaker3_signal_mode, int, "Speaker 3 signal mode");

    OpenSim_DECLARE_PROPERTY(speaker4_pos_world, SimTK::Vec3, "Speaker 4 world position [m]");
    OpenSim_DECLARE_PROPERTY(speaker4_gain, double, "Speaker 4 amplitude gain");
    OpenSim_DECLARE_PROPERTY(speaker4_freq_hz, double, "Speaker 4 tone frequency [Hz]");
    OpenSim_DECLARE_PROPERTY(speaker4_onset_s, double, "Speaker 4 onset time [s]");
    OpenSim_DECLARE_PROPERTY(speaker4_duration_s, double, "Speaker 4 duration [s]");
    OpenSim_DECLARE_PROPERTY(speaker4_signal_mode, int, "Speaker 4 signal mode");

    OpenSim_DECLARE_PROPERTY(speaker5_pos_world, SimTK::Vec3, "Speaker 5 world position [m]");
    OpenSim_DECLARE_PROPERTY(speaker5_gain, double, "Speaker 5 amplitude gain");
    OpenSim_DECLARE_PROPERTY(speaker5_freq_hz, double, "Speaker 5 tone frequency [Hz]");
    OpenSim_DECLARE_PROPERTY(speaker5_onset_s, double, "Speaker 5 onset time [s]");
    OpenSim_DECLARE_PROPERTY(speaker5_duration_s, double, "Speaker 5 duration [s]");
    OpenSim_DECLARE_PROPERTY(speaker5_signal_mode, int, "Speaker 5 signal mode");

    // Stage::Velocity Outputs (safe to read inside HeadNeckNeuralController::computeControls!)
    OpenSim_DECLARE_OUTPUT(auditory_dir_head, SimTK::Vec3, getAuditoryDirHead, SimTK::Stage::Velocity);
    OpenSim_DECLARE_OUTPUT(auditory_anchor_world, SimTK::Vec3, getAuditoryAnchorWorld, SimTK::Stage::Velocity);
    OpenSim_DECLARE_OUTPUT(auditory_certainty, double, getAuditoryCertainty, SimTK::Stage::Velocity);
    OpenSim_DECLARE_OUTPUT(auditory_itd_sec, double, getAuditoryItdSec, SimTK::Stage::Velocity);
    OpenSim_DECLARE_OUTPUT(auditory_ild_db, double, getAuditoryIldDb, SimTK::Stage::Velocity);
    OpenSim_DECLARE_OUTPUT(auditory_committed_chunks, double, getAuditoryCommittedChunks, SimTK::Stage::Velocity);
    OpenSim_DECLARE_OUTPUT(auditory_ihc_vector_strength, double, getAuditoryIhcVectorStrength, SimTK::Stage::Velocity);
    OpenSim_DECLARE_OUTPUT(auditory_cochlea_out_db, double, getAuditoryCochleaOutDb, SimTK::Stage::Velocity);
    OpenSim_DECLARE_OUTPUT(auditory_ear_freq_L_hz, double, getAuditoryEarFreqLHz, SimTK::Stage::Velocity);
    OpenSim_DECLARE_OUTPUT(auditory_comb_contrast_db, double, getAuditoryCombContrastDb, SimTK::Stage::Velocity);
    OpenSim_DECLARE_OUTPUT(auditory_bm_probe_L, double, getAuditoryBmProbeL, SimTK::Stage::Velocity);
    OpenSim_DECLARE_OUTPUT(auditory_ear_rms_L, double, getAuditoryEarRmsL, SimTK::Stage::Velocity);
    OpenSim_DECLARE_OUTPUT(auditory_ear_rms_R, double, getAuditoryEarRmsR, SimTK::Stage::Velocity);

    BinauralAuditorySensor();

    SimTK::Vec3 getAuditoryDirHead(const SimTK::State& s) const;
    SimTK::Vec3 getAuditoryAnchorWorld(const SimTK::State& s) const;
    double getAuditoryCertainty(const SimTK::State& s) const;
    double getAuditoryItdSec(const SimTK::State& s) const;
    double getAuditoryIldDb(const SimTK::State& s) const;
    double getAuditoryCommittedChunks(const SimTK::State& s) const;
    double getAuditoryIhcVectorStrength(const SimTK::State& s) const;
    double getAuditoryCochleaOutDb(const SimTK::State& s) const;
    double getAuditoryEarFreqLHz(const SimTK::State& s) const;
    double getAuditoryCombContrastDb(const SimTK::State& s) const;
    double getAuditoryBmProbeL(const SimTK::State& s) const;
    double getAuditoryEarRmsL(const SimTK::State& s) const;
    double getAuditoryEarRmsR(const SimTK::State& s) const;

    void handleChunkTick(SimTK::State& state) const;

protected:
    void extendConnectToModel(Model& model) override;
    void extendAddToSystem(SimTK::MultibodySystem& system) const override;
    void extendInitStateFromProperties(SimTK::State& state) const override;

private:
    void constructProperties();
    std::array<SpeakerSpec, AuditoryDSPState::kMaxSpeakers> collectSpeakers() const;
    AuditorySimParams collectParams() const;

    mutable std::shared_ptr<AuditoryAcousticCore> core_;
    mutable const Body* cached_skull_{nullptr};
    mutable const Body* cached_trunk_{nullptr};
};

} // namespace OpenSim

#endif // OPENSIM_BINAURAL_AUDITORY_SENSOR_H
