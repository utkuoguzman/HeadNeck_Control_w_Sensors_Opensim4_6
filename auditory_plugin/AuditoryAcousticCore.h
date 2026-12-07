#ifndef AUDITORY_ACOUSTIC_CORE_H
#define AUDITORY_ACOUSTIC_CORE_H

#include <SimTKcommon.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace OpenSim {

static constexpr double kAudPi = 3.14159265358979323846;

struct SpeakerSpec {
    SimTK::Vec3 pos_world{2.0, 0.4848, 0.0};
    double gain{0.0};
    double freq_hz{1000.0};
    double onset_s{0.0};
    double duration_s{-1.0}; // <= 0 means continuous for [onset_s, +inf)
    int signal_mode{0};      // 0: broadband pink noise, 1: pure tone, 2: transient click, 3: modulated broadband
};

struct AuditorySimParams {
    SimTK::Vec3 room_center_m{0.0, 0.8, 0.0};
    SimTK::Vec3 room_dimensions_m{5.0, 4.0, 10.0}; // depth(X)=5m, height(Y)=4m, width(Z)=10m
    double room_rt60_s{0.45};
    bool enable_room_reverb{true};
    bool enable_torso_reflection{true};

    // Ear outer/cochlear gains & lesion parameters
    double left_ear_gain{1.0};
    double right_ear_gain{1.0};
    double ohc_health_L{1.0};
    double ohc_health_R{1.0};
    double ihc_health_L{1.0};
    double ihc_health_R{1.0};

    // Neural cue & Bayesian Wallach weights
    double itd_weight{1.0};
    double ild_weight{1.0};
    double dcn_spectral_weight{1.0};
    double precedence_echo_suppress{0.92}; // 0=off, 0.92=strong law of first wavefront
    bool use_wallach_advection{true};
    bool use_skull_omega_for_wallach{true};
    SimTK::Vec3 wallach_omega_bias_head{0.0, 0.0, 0.0};
};

struct HRTFBank {
    static constexpr int kFs = 48000;
    static constexpr int kLMax = 12;
    static constexpr int kNSh = (kLMax + 1) * (kLMax + 1); // 169
    static constexpr int kNTaps = 256;
    static constexpr int kAlignSample = 32;
    static constexpr int kTapStart = 16;
    static constexpr int kNTapsActive = 96; // covers taps [16..111] (~2.0 ms after onset, 99.5% HRIR energy)
    static constexpr int kNDirs = 128;
    static constexpr int kNSpecBands = 16;
    static constexpr float kSpecFMin = 4000.0f;
    static constexpr float kSpecFMax = 16000.0f;

    std::vector<double> sh_tau_L;      // [169]
    std::vector<double> sh_tau_R;      // [169]
    std::vector<double> sh_hrir_L;     // [169 * 256]
    std::vector<double> sh_hrir_R;     // [169 * 256]
    std::array<SimTK::Vec3, kNDirs> fib_dirs_H;
    std::array<double, kNDirs> tpl_itd_s;
    std::array<double, kNDirs> tpl_ild_db;
    std::array<double, kNDirs * kNSpecBands> tpl_spec_L;
    std::array<double, kNDirs * kNSpecBands> tpl_spec_R;

    double frontal_tau_common_s{0.0};
    bool loaded{false};

    // Pure polynomial Cartesian Real Spherical Harmonics (Zero-RPY, matches prepare_hutubs_sofa.py to <1e-14).
    static void evalRealSHCartesian(const SimTK::Vec3& dir_H, double* Y_out) {
        double nrm = dir_H.norm();
        double x = (nrm > 1e-15) ? dir_H[0] / nrm : 1.0;
        double y = (nrm > 1e-15) ? dir_H[1] / nrm : 0.0;
        double z = (nrm > 1e-15) ? dir_H[2] / nrm : 0.0;

        double C[kLMax + 1];
        double S[kLMax + 1];
        C[0] = 1.0;
        S[0] = 0.0;
        for (int m = 1; m <= kLMax; ++m) {
            C[m] = x * C[m - 1] - y * S[m - 1];
            S[m] = x * S[m - 1] + y * C[m - 1];
        }

        const double inv_sqrt_4pi = 1.0 / std::sqrt(4.0 * kAudPi);
        const double sqrt2 = std::sqrt(2.0);

        for (int m = 0; m <= kLMax; ++m) {
            double pi_mm = 1.0;
            double ratio_mm = 1.0;
            for (int k = 1; k <= m; ++k) {
                pi_mm *= (2.0 * k - 1.0);
                ratio_mm /= ((2.0 * k - 1.0) * (2.0 * k));
            }
            double pi_prev2 = 0.0;
            double pi_prev1 = pi_mm;
            double ratio = ratio_mm;
            const double scale_m = inv_sqrt_4pi * (m > 0 ? sqrt2 : 1.0);
            const double norm_mm = std::sqrt((2.0 * m + 1.0) * ratio) * scale_m;
            if (m == 0) {
                Y_out[0] = norm_mm * pi_prev1;
            } else {
                const int l = m;
                Y_out[l * l + l + m] = norm_mm * pi_prev1 * C[m];
                Y_out[l * l + l - m] = norm_mm * pi_prev1 * S[m];
            }
            for (int l = m + 1; l <= kLMax; ++l) {
                double pi_cur = (l == m + 1)
                    ? ((2.0 * m + 1.0) * z * pi_prev1)
                    : (((2.0 * l - 1.0) * z * pi_prev1 - (l + m - 1.0) * pi_prev2) / double(l - m));
                ratio *= double(l - m) / double(l + m);
                const double norm_lm = std::sqrt((2.0 * l + 1.0) * ratio) * scale_m;
                if (m == 0) {
                    Y_out[l * l + l] = norm_lm * pi_cur;
                } else {
                    Y_out[l * l + l + m] = norm_lm * pi_cur * C[m];
                    Y_out[l * l + l - m] = norm_lm * pi_cur * S[m];
                }
                pi_prev2 = pi_prev1;
                pi_prev1 = pi_cur;
            }
        }
    }

    void buildWoodworthFallback() {
        sh_tau_L.assign(kNSh, 0.0);
        sh_tau_R.assign(kNSh, 0.0);
        sh_hrir_L.assign(kNSh * kNTaps, 0.0);
        sh_hrir_R.assign(kNSh * kNTaps, 0.0);

        // Delta pulse at kAlignSample projected cleanly onto Y_0^0
        const double inv_y00 = std::sqrt(4.0 * kAudPi);
        sh_hrir_L[0 * kNTaps + kAlignSample] = inv_y00 * 0.22;
        sh_hrir_R[0 * kNTaps + kAlignSample] = inv_y00 * 0.22;

        // First-order Woodworth-like delay & ILD dipole on Y_1^{+/-} and Y_1^0
        const double golden_angle = kAudPi * (3.0 - std::sqrt(5.0));
        for (int k = 0; k < kNDirs; ++k) {
            double y = 1.0 - 2.0 * (double(k) + 0.5) / double(kNDirs);
            double r = std::sqrt(std::max(0.0, 1.0 - y * y));
            double ang = golden_angle * double(k);
            SimTK::Vec3 d(r * std::cos(ang), y, r * std::sin(ang));
            d = d / std::max(d.norm(), 1e-12);
            fib_dirs_H[k] = d;
            // Due-left is d[2] = -1 -> ITD(R-L) = -2*(0.0875/343)*1.3 * d[2] > 0
            tpl_itd_s[k] = -0.00066 * d[2];
            tpl_ild_db[k] = -14.0 * d[2];
            for (int b = 0; b < kNSpecBands; ++b) {
                tpl_spec_L[k * kNSpecBands + b] = 0.0;
                tpl_spec_R[k * kNSpecBands + b] = 0.0;
            }
        }
        // Encode tau dipole on SH order 1 matching fib_dirs_H (tau_L ~ +0.00033*z, tau_R ~ -0.00033*z)
        // Y_{1,0} = sqrt(3/(4*pi))*z
        const double scale_tau = 0.00033 / std::sqrt(3.0 / (4.0 * kAudPi));
        sh_tau_L[1 * 1 + 1 + 0] = +scale_tau;
        sh_tau_R[1 * 1 + 1 + 0] = -scale_tau;
        frontal_tau_common_s = 0.0;
        loaded = true;
    }

    void loadFromBinary(const std::string& path) {
        if (path.empty() || path == "analytic") {
            buildWoodworthFallback();
            return;
        }
        std::ifstream f(path, std::ios::binary);
        if (!f.is_open()) {
            throw std::runtime_error("BinauralAuditorySensor: cannot open HRTF binary file: " + path);
        }
        char magic[4]{};
        uint32_t u32[7]{};
        float f32[2]{};
        uint32_t res[6]{};
        f.read(magic, 4);
        f.read(reinterpret_cast<char*>(u32), sizeof(u32));
        f.read(reinterpret_cast<char*>(f32), sizeof(f32));
        f.read(reinterpret_cast<char*>(res), sizeof(res));
        if (!f || std::memcmp(magic, "AHRF", 4) != 0 || u32[0] != 1 || u32[1] != kFs ||
            u32[2] != kLMax || u32[3] != kNTaps || u32[5] != kNDirs || u32[6] != kNSpecBands) {
            throw std::runtime_error("BinauralAuditorySensor: invalid AHRF header in: " + path);
        }

        auto readFloats = [&](size_t n) -> std::vector<float> {
            std::vector<float> v(n);
            f.read(reinterpret_cast<char*>(v.data()), std::streamsize(n * sizeof(float)));
            if (!f) {
                throw std::runtime_error("BinauralAuditorySensor: truncated AHRF payload in: " + path);
            }
            return v;
        };

        auto v_tauL = readFloats(kNSh);
        auto v_tauR = readFloats(kNSh);
        auto v_hL = readFloats(kNSh * kNTaps);
        auto v_hR = readFloats(kNSh * kNTaps);
        auto v_dirs = readFloats(kNDirs * 3);
        auto v_itd = readFloats(kNDirs);
        auto v_ild = readFloats(kNDirs);
        auto v_spL = readFloats(kNDirs * kNSpecBands);
        auto v_spR = readFloats(kNDirs * kNSpecBands);

        sh_tau_L.assign(v_tauL.begin(), v_tauL.end());
        sh_tau_R.assign(v_tauR.begin(), v_tauR.end());
        sh_hrir_L.assign(v_hL.begin(), v_hL.end());
        sh_hrir_R.assign(v_hR.begin(), v_hR.end());
        for (int k = 0; k < kNDirs; ++k) {
            fib_dirs_H[k] = SimTK::Vec3(v_dirs[3 * k + 0], v_dirs[3 * k + 1], v_dirs[3 * k + 2]);
            tpl_itd_s[k] = double(v_itd[k]);
            tpl_ild_db[k] = double(v_ild[k]);
            for (int b = 0; b < kNSpecBands; ++b) {
                tpl_spec_L[k * kNSpecBands + b] = double(v_spL[k * kNSpecBands + b]);
                tpl_spec_R[k * kNSpecBands + b] = double(v_spR[k * kNSpecBands + b]);
            }
        }

        // Measure frontal (+X) common delay baseline so frontal direction has 0 excess lag
        double y_front[kNSh];
        evalRealSHCartesian(SimTK::Vec3(1.0, 0.0, 0.0), y_front);
        double tL0 = 0.0, tR0 = 0.0;
        for (int k = 0; k < kNSh; ++k) {
            tL0 += y_front[k] * sh_tau_L[k];
            tR0 += y_front[k] * sh_tau_R[k];
        }
        frontal_tau_common_s = 0.5 * (tL0 + tR0);
        loaded = true;
    }

    void evalDirection(
        const SimTK::Vec3& dir_H,
        double& out_tau_L_s,
        double& out_tau_R_s,
        double* out_hL_active,
        double* out_hR_active
    ) const {
        double Y[kNSh];
        evalRealSHCartesian(dir_H, Y);
        double tL = 0.0, tR = 0.0;
        for (int s = 0; s < kNSh; ++s) {
            tL += Y[s] * sh_tau_L[s];
            tR += Y[s] * sh_tau_R[s];
        }
        out_tau_L_s = tL - frontal_tau_common_s;
        out_tau_R_s = tR - frontal_tau_common_s;

        std::fill(out_hL_active, out_hL_active + kNTapsActive, 0.0);
        std::fill(out_hR_active, out_hR_active + kNTapsActive, 0.0);
        for (int s = 0; s < kNSh; ++s) {
            const double ys = Y[s];
            if (std::abs(ys) < 1e-15) continue;
            const double* pL = &sh_hrir_L[s * kNTaps + kTapStart];
            const double* pR = &sh_hrir_R[s * kNTaps + kTapStart];
            for (int t = 0; t < kNTapsActive; ++t) {
                out_hL_active[t] += ys * pL[t];
                out_hR_active[t] += ys * pR[t];
            }
        }
    }
};

struct AuditoryDSPState {
    static constexpr int kFs = 48000;
    static constexpr int kChunkSamples = 96;
    static constexpr double kDtChunk = 0.002;
    static constexpr double kSpeedOfSound = 343.0;
    static constexpr int kNCochlea = 64;
    static constexpr int kMaxMsoCh = 16;
    static constexpr int kMaxSpeakers = 6;
    static constexpr int kEmitRingSize = 4096;
    static constexpr int kEmitMask = kEmitRingSize - 1;
    static constexpr int kFdnOrder = 4;
    static constexpr int kMaxLag = 38; // +/- 792 us @ 48 kHz
    static constexpr int kNLags = 2 * kMaxLag + 1;
    static constexpr int kHistTaps = HRTFBank::kNTapsActive;

    long long committed_chunks{0};

    // Speaker emission ring buffers and oscillator / pink-noise filter state
    std::array<std::array<double, kEmitRingSize>, kMaxSpeakers> emit_ring{};
    std::array<int, kMaxSpeakers> emit_write_idx{};
    std::array<double, kMaxSpeakers> emit_phase{};
    std::array<uint32_t, kMaxSpeakers> rng_state{};
    std::array<std::array<double, 3>, kMaxSpeakers> pink_b{};
    std::array<std::array<double, kHistTaps + kChunkSamples>, kMaxSpeakers> spk_hist_L{};
    std::array<std::array<double, kHistTaps + kChunkSamples>, kMaxSpeakers> spk_hist_R{};

    // Smooth trajectory continuity across 2 ms chunk boundaries
    bool pose_initialized{false};
    SimTK::Vec3 prev_head_pos_W{0.0};
    SimTK::Rotation prev_R_WH;

    // 4-delay Householder FDN late reverberation state (48 kHz prime lengths)
    static constexpr std::array<int, kFdnOrder> kFdnDelays{241, 313, 401, 499};
    std::array<std::array<double, 512>, kFdnOrder> fdn_lines{};
    std::array<int, kFdnOrder> fdn_pos{};
    std::array<double, kFdnOrder> fdn_lp{};

    // 64-channel CARFAC v2 cochlear filterbank state per ear (double precision for <1e-12 continuity)
    std::array<std::array<double, kNCochlea>, 2> lp_stage{};
    std::array<std::array<double, kNCochlea>, 2> bm_z1{};
    std::array<std::array<double, kNCochlea>, 2> bm_z2{};
    std::array<std::array<double, kNCochlea>, 2> bm_lin_z1{};
    std::array<std::array<double, kNCochlea>, 2> bm_lin_z2{};
    std::array<std::array<double, kNCochlea>, 2> bm_z2_prev{};
    std::array<std::array<double, kNCochlea>, 2> ohc_env{};
    std::array<std::array<double, kNCochlea>, 2> ihc_lp1{};
    std::array<std::array<double, kNCochlea>, 2> ihc_lp2{};
    std::array<std::array<double, kNCochlea>, 2> ihc_lp3{};
    std::array<std::array<double, kMaxMsoCh>, 2> ihc_dc{};

    // Compact ring buffer of MSO low-frequency cochlea slots for cross-chunk lag indexing
    static constexpr int kIhcRingLen = 128;
    std::array<std::array<std::array<double, kIhcRingLen>, kMaxMsoCh>, 2> ihc_delay{};
    int ihc_ring_pos{0};

    // Wallach SO(3) co-rotating inertial proxy frame for zero-diffusion S^2 advection
    SimTK::Rotation Q_wallach;

    // Precedence-effect IC onset capture / echo-suppression gate
    double env_fast{0.0};
    double env_slow{0.0};
    double onset_peak{0.0};
    int capture_rem{0};
    int inhibit_rem{0};

    // 128-unit continuous S^2 Bayesian belief & smoothed 16-band DCN energy
    std::array<double, HRTFBank::kNDirs> belief_S2{};
    std::array<double, HRTFBank::kNSpecBands> dcn_smooth_L{};
    std::array<double, HRTFBank::kNSpecBands> dcn_smooth_R{};

    // Cached telemetry outputs
    SimTK::Vec3 out_dir_H{1.0, 0.0, 0.0};
    double out_certainty{0.0};
    double out_itd_s{0.0};
    double out_ild_db{0.0};
    SimTK::Vec3 out_anchor_W{1.0, 0.0, 0.0};
    double out_ihc_vector_strength{0.0};
    double out_cochlea_out_db{-120.0};
    double out_ear_rms_L{0.0};
    double out_ear_rms_R{0.0};
    double out_ear_freq_L_hz{0.0};
    double out_comb_contrast_db{0.0};
    double out_bm_probe_L{0.0};

    // Zero-crossing instantaneous carrier frequency tracker (for Doppler verification)
    double zc_prev_x{0.0};
    double zc_last_t{-1.0};
    double zc_smooth_period_s{0.0};
    long long zc_sample_counter{0};
};

class AuditoryAcousticCore {
public:
    HRTFBank env_hrtf;
    HRTFBank brain_hrtf;
    AuditoryDSPState st;

    // Precomputed Greenwood CARFAC constants (channels 0=18kHz .. 63=100Hz)
    std::array<double, AuditoryDSPState::kNCochlea> cf_hz{};
    std::array<double, AuditoryDSPState::kNCochlea> pole_cos{};
    std::array<double, AuditoryDSPState::kNCochlea> pole_sin{};
    std::array<double, AuditoryDSPState::kNCochlea> stage_lp_alpha{};
    std::array<int, AuditoryDSPState::kNCochlea> ch_mso_slot{};
    std::array<bool, AuditoryDSPState::kNCochlea> ch_is_lso{};
    std::array<int, AuditoryDSPState::kNCochlea> ch_dcn_band{};
    std::array<double, HRTFBank::kNSpecBands> carfac_diffuse_offset_db{};
    std::array<bool, HRTFBank::kNSpecBands> spec_band_valid{};
    std::array<double, HRTFBank::kNDirs * HRTFBank::kNSpecBands> brain_dcn_tpl_L{};
    std::array<double, HRTFBank::kNDirs * HRTFBank::kNSpecBands> brain_dcn_tpl_R{};
    std::array<double, HRTFBank::kNSpecBands> brain_dcn_dif_L{};
    std::array<double, HRTFBank::kNSpecBands> brain_dcn_dif_R{};

    // Snapshot checkpoints for exact Simbody rollback safety
    std::map<long long, AuditoryDSPState> checkpoints;

    AuditoryAcousticCore() {
        env_hrtf.buildWoodworthFallback();
        brain_hrtf.buildWoodworthFallback();
        initCochleaTable();
        reset(std::array<SpeakerSpec, 6>{});
    }

    void init(const std::string& env_path, const std::string& decoder_path,
              const std::array<SpeakerSpec, AuditoryDSPState::kMaxSpeakers>& speakers) {
        env_hrtf.loadFromBinary(env_path);
        if (decoder_path.empty()) {
            brain_hrtf = env_hrtf;
        } else {
            brain_hrtf.loadFromBinary(decoder_path);
        }
        initCochleaTable();
        calibrateParsevalDCNTemplates();
        reset(speakers);
    }

    void initCochleaTable() {
        // Greenwood mapping from apex x=0.0825 (~100 Hz) to base x=0.972 (~18 kHz)
        // Stored base->apex (c=0 high freq, c=63 low freq) so wave cascades base-to-apex!
        const double x_base = 0.972;
        const double x_apex = 0.0825;
        const double log_fmin = std::log(double(HRTFBank::kSpecFMin));
        const double log_fmax = std::log(double(HRTFBank::kSpecFMax));
        const double inv_log_span = double(HRTFBank::kNSpecBands) / (log_fmax - log_fmin);
        int mso_idx = 0;
        for (int c = 0; c < AuditoryDSPState::kNCochlea; ++c) {
            double frac = double(c) / double(AuditoryDSPState::kNCochlea - 1);
            double x = x_base + (x_apex - x_base) * frac;
            double f = 165.4 * (std::pow(10.0, 2.1 * x) - 0.88);
            cf_hz[c] = f;
            double theta = 2.0 * kAudPi * f / double(AuditoryDSPState::kFs);
            pole_cos[c] = std::cos(theta);
            pole_sin[c] = std::sin(theta);
            stage_lp_alpha[c] = 1.0 - std::exp(-2.0 * kAudPi * std::min(21000.0, 1.35 * f) / double(AuditoryDSPState::kFs));
            if (f >= 250.0 && f <= 1500.0 && ((c & 1) == 0) && mso_idx < AuditoryDSPState::kMaxMsoCh) {
                ch_mso_slot[c] = mso_idx++;
            } else {
                ch_mso_slot[c] = -1;
            }
            ch_is_lso[c] = (f >= 1500.0 && f <= 12000.0);
            if (f >= double(HRTFBank::kSpecFMin) && f <= double(HRTFBank::kSpecFMax)) {
                int b = int(std::floor(std::log(f / double(HRTFBank::kSpecFMin)) * inv_log_span));
                ch_dcn_band[c] = std::max(0, std::min(HRTFBank::kNSpecBands - 1, b));
            } else {
                ch_dcn_band[c] = -1;
            }
        }
    }

    static double nextUniformSigned(uint32_t& s) {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        return (double(int32_t(s)) / 2147483648.0);
    }

    double generateSpeakerSample(int idx, const SpeakerSpec& spk, double t_emit, AuditoryDSPState& dst) const {
        if (spk.gain <= 0.0) return 0.0;

        // Smooth onset/offset envelope [onset_s, onset_s + duration_s]
        double env = 1.0;
        if (t_emit < spk.onset_s) return 0.0;
        if (spk.signal_mode != 2) {
            const double t_rel = t_emit - spk.onset_s;
            if (t_rel < 0.002) {
                env = 0.5 * (1.0 - std::cos(kAudPi * t_rel / 0.002));
            }
            if (spk.duration_s > 0.0) {
                if (t_emit > spk.onset_s + spk.duration_s) return 0.0;
                const double t_rem = (spk.onset_s + spk.duration_s) - t_emit;
                if (t_rem < 0.002) {
                    env = std::min(env, 0.5 * (1.0 - std::cos(kAudPi * t_rem / 0.002)));
                }
            }
        } else {
            // Deterministic Gabor broadband click burst so equal-gain click pairs have identical energy
            double dur = (spk.duration_s > 0.0) ? spk.duration_s : 0.0025;
            if (t_emit > spk.onset_s + dur) return 0.0;
            const double dt_c = t_emit - (spk.onset_s + 0.5 * dur);
            const double sigma = 0.00028;
            double gauss = std::exp(-0.5 * (dt_c / sigma) * (dt_c / sigma));
            double carrier = 0.55 + 0.45 * std::cos(2.0 * kAudPi * 1800.0 * dt_c);
            return spk.gain * gauss * carrier;
        }

        if (spk.signal_mode == 1) {
            // Exact phase-accumulated pure tone
            dst.emit_phase[idx] += 2.0 * kAudPi * spk.freq_hz / double(AuditoryDSPState::kFs);
            if (dst.emit_phase[idx] >= 2.0 * kAudPi) {
                dst.emit_phase[idx] -= 2.0 * kAudPi * std::floor(dst.emit_phase[idx] / (2.0 * kAudPi));
            }
            return spk.gain * env * std::sin(dst.emit_phase[idx]);
        }

        // Mode 0: flat broadband white noise (excites 100 Hz - 20 kHz evenly for accurate DCN pinna notch decoding)
        double white = nextUniformSigned(dst.rng_state[idx]);
        if (spk.signal_mode == 3) {
            // Mode 3: pink-tilted 4 Hz syllabic AM (speech-like envelope anchor)
            auto& pb = dst.pink_b[idx];
            pb[0] = 0.997 * pb[0] + white * 0.099;
            pb[1] = 0.985 * pb[1] + white * 0.130;
            pb[2] = 0.950 * pb[2] + white * 0.180;
            double pink = (pb[0] + pb[1] + pb[2] + 0.55 * white) * 0.55;
            double mod = 0.55 + 0.45 * std::sin(2.0 * kAudPi * 4.0 * t_emit);
            return spk.gain * env * mod * pink;
        }
        return spk.gain * env * white;
    }

    static double readRingCubic(const std::array<double, AuditoryDSPState::kEmitRingSize>& ring,
                                int write_idx, double delay_samples) {
        double d = std::max(1.0, std::min(delay_samples, double(AuditoryDSPState::kEmitRingSize - 5)));
        int d_int = int(std::floor(d));
        double f = d - double(d_int); // fractional delay in [0, 1)
        // Older samples sit at write_idx - d_int - k; sample points at {-1, 0, +1, +2} relative to d_int
        // Use backward 4-point Lagrange interpolation in delay coordinate t = d - d_int:
        double y_m1 = ring[(write_idx - d_int + 1) & AuditoryDSPState::kEmitMask];
        double y_0  = ring[(write_idx - d_int + 0) & AuditoryDSPState::kEmitMask];
        double y_1  = ring[(write_idx - d_int - 1) & AuditoryDSPState::kEmitMask];
        double y_2  = ring[(write_idx - d_int - 2) & AuditoryDSPState::kEmitMask];
        double c_m1 = -f * (f - 1.0) * (f - 2.0) / 6.0;
        double c_0  = (f + 1.0) * (f - 1.0) * (f - 2.0) / 2.0;
        double c_1  = -(f + 1.0) * f * (f - 2.0) / 2.0;
        double c_2  = (f + 1.0) * f * (f - 1.0) / 6.0;
        return c_m1 * y_m1 + c_0 * y_0 + c_1 * y_1 + c_2 * y_2;
    }

    // Step one ear sample through normalized 64-channel CARFAC v2 + differentiated bandpass LSO/DCN + zero-exp IHC
    void stepEarCARFAC(int ear, double x_in, double ear_gain, double ohc_health, double ihc_health,
                       double* bm_out, double* bm_lin_out, double* ihc_out) {
        double x = x_in * ear_gain;
        // 3-pole IHC membrane LPF (~1100 Hz cutoff -> VS(500Hz) > 0.60, VS(4000Hz) < 0.03)
        const double ihc_alpha = 1.0 - std::exp(-2.0 * kAudPi * 1100.0 / double(AuditoryDSPState::kFs));
        const double b_passive = 0.85;
        const double b_active = 0.004;
        const double inv_v_knee = 1.0 / 0.160;
        const double ohc_h = std::max(0.0, std::min(1.0, ohc_health));
        const double ihc_h = std::max(0.0, std::min(1.0, ihc_health));

        double stage_dc = x;
        for (int c = 0; c < AuditoryDSPState::kNCochlea; ++c) {
            // Unity-DC 1-pole traveling-wave low-pass cascade (guaranteed BIBO stable, zero apex underflow)
            st.lp_stage[ear][c] += stage_lp_alpha[c] * (stage_dc - st.lp_stage[ear][c]);
            stage_dc = st.lp_stage[ear][c];

            const double u_in = stage_dc * (b_passive * pole_sin[c]);

            // Nonlinear active OHC CARFAC resonator
            const double env_norm = st.ohc_env[ear][c] * inv_v_knee;
            const double nl_frac = 1.0 / (1.0 + env_norm * env_norm);
            const double damping = b_passive - ohc_h * (b_passive - b_active) * nl_frac;
            const double r = 1.0 - damping * pole_sin[c];
            const double z1 = st.bm_z1[ear][c];
            const double z2 = st.bm_z2[ear][c];
            const double nz1 = r * (pole_cos[c] * z1 - pole_sin[c] * z2) + u_in;
            const double nz2 = r * (pole_cos[c] * z2 + pole_sin[c] * z1);
            st.bm_z1[ear][c] = nz1;
            st.bm_z2[ear][c] = nz2;
            st.ohc_env[ear][c] = 0.985 * st.ohc_env[ear][c] + 0.015 * std::abs(nz2);
            bm_out[c] = nz2;

            // Linear differentiated bandpass branch ONLY on LSO / DCN channels (>= 1.5 kHz)
            if (ch_is_lso[c] || ch_dcn_band[c] >= 0) {
                const double b_lin = (ch_dcn_band[c] >= 0) ? 0.06 : 0.20;
                const double r_lin = 1.0 - b_lin * pole_sin[c];
                const double u_lin = x * pole_sin[c];
                const double lz1 = st.bm_lin_z1[ear][c];
                const double lz2 = st.bm_lin_z2[ear][c];
                const double nlz1 = r_lin * (pole_cos[c] * lz1 - pole_sin[c] * lz2) + u_lin;
                const double nlz2 = r_lin * (pole_cos[c] * lz2 + pole_sin[c] * lz1);
                st.bm_lin_z1[ear][c] = nlz1;
                st.bm_lin_z2[ear][c] = nlz2;
                bm_lin_out[c] = nlz1 - lz1; // exact zero-DC velocity bandpass!
            } else {
                bm_lin_out[c] = 0.0;
            }

            // Smooth C^1 rational stereocilia half-wave rectification (zero exp/log1p overhead, 0 resting DC!)
            const double rect = ((nz2 > 0.0) ? (nz2 * nz2 / (nz2 + 0.008)) : 0.0) * ihc_h;
            st.ihc_lp1[ear][c] += ihc_alpha * (rect - st.ihc_lp1[ear][c]);
            st.ihc_lp2[ear][c] += ihc_alpha * (st.ihc_lp1[ear][c] - st.ihc_lp2[ear][c]);
            st.ihc_lp3[ear][c] += ihc_alpha * (st.ihc_lp2[ear][c] - st.ihc_lp3[ear][c]);
            ihc_out[c] = st.ihc_lp3[ear][c];
        }
    }

    void calibrateParsevalDCNTemplates() {
        carfac_diffuse_offset_db.fill(0.0);
        brain_dcn_dif_L.fill(0.0);
        brain_dcn_dif_R.fill(0.0);
        brain_dcn_tpl_L.fill(0.0);
        brain_dcn_tpl_R.fill(0.0);
        spec_band_valid.fill(false);

        static constexpr int kImpLen = 192;
        std::array<std::array<double, kImpLen>, AuditoryDSPState::kNCochlea> imp_bp{};
        for (int c = 0; c < AuditoryDSPState::kNCochlea; ++c) {
            if (ch_dcn_band[c] < 0) continue;
            spec_band_valid[ch_dcn_band[c]] = true;
            const double r_lin = 1.0 - 0.06 * pole_sin[c];
            double z1 = 0.0, z2 = 0.0;
            for (int n = 0; n < kImpLen; ++n) {
                double u = (n == 0) ? pole_sin[c] : 0.0;
                double nz1 = r_lin * (pole_cos[c] * z1 - pole_sin[c] * z2) + u;
                double nz2 = r_lin * (pole_cos[c] * z2 + pole_sin[c] * z1);
                imp_bp[c][n] = nz1 - z1;
                z1 = nz1;
                z2 = nz2;
            }
        }

        // Exact Parseval template spectrum over 96-tap SH HRIRs across all 128 S^2 brain_hrtf directions
        double hL[HRTFBank::kNTapsActive];
        double hR[HRTFBank::kNTapsActive];
        double tauL = 0.0, tauR = 0.0;
        constexpr int kConvLen = HRTFBank::kNTapsActive + kImpLen - 1;
        for (int k = 0; k < HRTFBank::kNDirs; ++k) {
            brain_hrtf.evalDirection(brain_hrtf.fib_dirs_H[k], tauL, tauR, hL, hR);
            std::array<double, HRTFBank::kNSpecBands> pL{};
            std::array<double, HRTFBank::kNSpecBands> pR{};
            pL.fill(0.0);
            pR.fill(0.0);
            for (int c = 0; c < AuditoryDSPState::kNCochlea; ++c) {
                const int b = ch_dcn_band[c];
                if (b < 0) continue;
                double sL = 0.0, sR = 0.0;
                for (int n = 0; n < kConvLen; ++n) {
                    const int j0 = std::max(0, n - (kImpLen - 1));
                    const int j1 = std::min(HRTFBank::kNTapsActive - 1, n);
                    double vL = 0.0, vR = 0.0;
                    for (int j = j0; j <= j1; ++j) {
                        const double w = imp_bp[c][n - j];
                        vL += hL[j] * w;
                        vR += hR[j] * w;
                    }
                    sL += vL * vL;
                    sR += vR * vR;
                }
                pL[b] += sL;
                pR[b] += sR;
            }
            for (int b = 0; b < HRTFBank::kNSpecBands; ++b) {
                if (!spec_band_valid[b]) continue;
                double dbL = 10.0 * std::log10(pL[b] + 1e-18);
                double dbR = 10.0 * std::log10(pR[b] + 1e-18);
                brain_dcn_tpl_L[k * HRTFBank::kNSpecBands + b] = dbL;
                brain_dcn_tpl_R[k * HRTFBank::kNSpecBands + b] = dbR;
                brain_dcn_dif_L[b] += dbL;
                brain_dcn_dif_R[b] += dbR;
            }
        }
        int valid_cnt = 0;
        for (int b = 0; b < HRTFBank::kNSpecBands; ++b) {
            if (!spec_band_valid[b]) continue;
            brain_dcn_dif_L[b] /= double(HRTFBank::kNDirs);
            brain_dcn_dif_R[b] /= double(HRTFBank::kNDirs);
            ++valid_cnt;
        }
        for (int k = 0; k < HRTFBank::kNDirs; ++k) {
            double mL = 0.0, mR = 0.0;
            for (int b = 0; b < HRTFBank::kNSpecBands; ++b) {
                if (!spec_band_valid[b]) continue;
                brain_dcn_tpl_L[k * HRTFBank::kNSpecBands + b] -= brain_dcn_dif_L[b];
                brain_dcn_tpl_R[k * HRTFBank::kNSpecBands + b] -= brain_dcn_dif_R[b];
                mL += brain_dcn_tpl_L[k * HRTFBank::kNSpecBands + b];
                mR += brain_dcn_tpl_R[k * HRTFBank::kNSpecBands + b];
            }
            if (valid_cnt > 0) {
                mL /= double(valid_cnt);
                mR /= double(valid_cnt);
                for (int b = 0; b < HRTFBank::kNSpecBands; ++b) {
                    if (!spec_band_valid[b]) continue;
                    brain_dcn_tpl_L[k * HRTFBank::kNSpecBands + b] -= mL;
                    brain_dcn_tpl_R[k * HRTFBank::kNSpecBands + b] -= mR;
                }
            }
        }
    }

    void reset(const std::array<SpeakerSpec, AuditoryDSPState::kMaxSpeakers>& speakers) {
        st = AuditoryDSPState{};
        for (int s = 0; s < AuditoryDSPState::kMaxSpeakers; ++s) {
            st.rng_state[s] = 1337u + uint32_t(s) * 7919u;
            // Pre-fill emission ring for continuous pre-t=0 signals so room & head path have immediate causal sound
            if (speakers[s].gain > 0.0 && speakers[s].onset_s <= 0.0 && speakers[s].signal_mode != 2) {
                for (int n = -3072; n < 0; ++n) {
                    double t_emit = double(n) / double(AuditoryDSPState::kFs);
                    // Override onset check cleanly by setting a pre-start value directly via temp copy
                    SpeakerSpec spk_warm = speakers[s];
                    spk_warm.onset_s = -1.0;
                    double val = generateSpeakerSample(s, spk_warm, t_emit, st);
                    int idx = st.emit_write_idx[s] & AuditoryDSPState::kEmitMask;
                    st.emit_ring[s][idx] = val;
                    st.emit_write_idx[s] = (st.emit_write_idx[s] + 1) & AuditoryDSPState::kEmitMask;
                }
            }
        }
        std::fill(st.belief_S2.begin(), st.belief_S2.end(), 1.0 / double(HRTFBank::kNDirs));
        checkpoints.clear();
        checkpoints[0] = st;
    }

    void syncToChunk(long long target_chunk, const std::array<SpeakerSpec, AuditoryDSPState::kMaxSpeakers>& speakers) {
        if (st.committed_chunks == target_chunk) return;
        auto it = checkpoints.find(target_chunk);
        if (it != checkpoints.end()) {
            st = it->second;
            return;
        }
        // Fallback: reset cleanly if asked for chunk 0 or unknown state
        reset(speakers);
    }

    // Advance one exact 96-sample (2.0 ms) chunk and update belief & diagnostics.
    void stepChunk(
        const SimTK::Transform& X_WH,
        const SimTK::Vec3& v_WH,
        const SimTK::Vec3& omega_WH,
        const SimTK::Transform& X_WT,
        int num_speakers,
        const std::array<SpeakerSpec, AuditoryDSPState::kMaxSpeakers>& speakers,
        const AuditorySimParams& params
    ) {
        const SimTK::Vec3 p_head_curr = X_WH.p();
        const SimTK::Rotation R_WH_curr = X_WH.R();
        if (!st.pose_initialized) {
            st.prev_head_pos_W = p_head_curr - v_WH * AuditoryDSPState::kDtChunk;
            st.prev_R_WH = R_WH_curr;
            st.pose_initialized = true;
        }

        const SimTK::Vec3 p_head_prev = st.prev_head_pos_W;
        const SimTK::Vec3 dp_head = p_head_curr - p_head_prev;
        const SimTK::Vec3 ear_L_H(0.0, -0.01, -0.0875);
        const SimTK::Vec3 ear_R_H(0.0, -0.01, +0.0875);

        const int active_spk = std::max(0, std::min(num_speakers, AuditoryDSPState::kMaxSpeakers));
        const double t_chunk_start = double(st.committed_chunks) * AuditoryDSPState::kDtChunk;

        std::array<double, AuditoryDSPState::kChunkSamples> canal_L{};
        std::array<double, AuditoryDSPState::kChunkSamples> canal_R{};
        canal_L.fill(0.0);
        canal_R.fill(0.0);

        // Room parameters for 2nd-order 24-image ISM + 4-ch Householder FDN
        const double dx = std::max(1.0, params.room_dimensions_m[0]);
        const double dy = std::max(1.0, params.room_dimensions_m[1]);
        const double dz = std::max(1.0, params.room_dimensions_m[2]);
        const double xmin = params.room_center_m[0] - 0.5 * dx;
        const double xmax = params.room_center_m[0] + 0.5 * dx;
        const double ymin = params.room_center_m[1] - 0.5 * dy;
        const double ymax = params.room_center_m[1] + 0.5 * dy;
        const double zmin = params.room_center_m[2] - 0.5 * dz;
        const double zmax = params.room_center_m[2] + 0.5 * dz;
        const double vol = dx * dy * dz;
        const double surf = 2.0 * (dx * dy + dy * dz + dz * dx);
        const double rt60 = std::max(0.10, params.room_rt60_s);
        const double sabine_alpha = std::max(0.05, std::min(0.95, 0.161 * vol / (surf * rt60)));
        const double rho_wall = std::sqrt(1.0 - sabine_alpha);

        double fdn_drive_chunk[AuditoryDSPState::kChunkSamples]{};

        // Torso reflector upper-shoulder center in World frame
        const SimTK::Vec3 shoulder_W = X_WT.p() + X_WT.R() * SimTK::Vec3(0.02, 0.24, 0.0);
        const SimTK::Vec3 torso_up_W = X_WT.R() * SimTK::Vec3(0.0, 1.0, 0.0);

        for (int s = 0; s < active_spk; ++s) {
            const SpeakerSpec& spk = speakers[s];
            if (spk.gain <= 0.0) continue;

            // Emit 96 source samples into speaker s emission ring buffer
            for (int n = 0; n < AuditoryDSPState::kChunkSamples; ++n) {
                double t_emit = t_chunk_start + double(n) / double(AuditoryDSPState::kFs);
                double x_emit = generateSpeakerSample(s, spk, t_emit, st);
                int idx = st.emit_write_idx[s] & AuditoryDSPState::kEmitMask;
                st.emit_ring[s][idx] = x_emit;
                st.emit_write_idx[s] = (st.emit_write_idx[s] + 1) & AuditoryDSPState::kEmitMask;
            }

            // Speaker direction & HUTUBS SH HRIR at current head pose
            SimTK::Vec3 to_spk_W = spk.pos_world - p_head_curr;
            double r_head_curr = std::max(0.12, to_spk_W.norm());
            SimTK::Vec3 dir_W = to_spk_W / r_head_curr;
            SimTK::Vec3 dir_H = (~R_WH_curr) * dir_W;

            double tau_L_ex = 0.0, tau_R_ex = 0.0;
            double hL_act[HRTFBank::kNTapsActive];
            double hR_act[HRTFBank::kNTapsActive];
            env_hrtf.evalDirection(dir_H, tau_L_ex, tau_R_ex, hL_act, hR_act);

            // Preserve clean streaming history window for 144-tap FIR convolution
            for (int k = 0; k < AuditoryDSPState::kHistTaps; ++k) {
                st.spk_hist_L[s][k] = st.spk_hist_L[s][k + AuditoryDSPState::kChunkSamples];
                st.spk_hist_R[s][k] = st.spk_hist_R[s][k + AuditoryDSPState::kChunkSamples];
            }

            // Sample-interpolated ear/head propagation delay gives exact C^1 Doppler across chunk
            for (int n = 0; n < AuditoryDSPState::kChunkSamples; ++n) {
                const double alpha_n = double(n + 1) / double(AuditoryDSPState::kChunkSamples);
                const SimTK::Vec3 p_h_n = p_head_prev + dp_head * alpha_n;
                const SimTK::Vec3 ear_L_W_n = p_h_n + R_WH_curr * ear_L_H;
                const SimTK::Vec3 ear_R_W_n = p_h_n + R_WH_curr * ear_R_H;

                const double r_center_n = std::max(0.12, (spk.pos_world - p_h_n).norm());
                const double r_L_n = std::max(0.05, (spk.pos_world - ear_L_W_n).norm());
                const double r_R_n = std::max(0.05, (spk.pos_world - ear_R_W_n).norm());

                // True 3D near-field 1/r DVF + reference 1.0 m attenuation
                const double nf_L = std::max(0.25, std::min(4.0, r_center_n / r_L_n)) / std::max(r_center_n, 0.20);
                const double nf_R = std::max(0.25, std::min(4.0, r_center_n / r_R_n)) / std::max(r_center_n, 0.20);

                // Carrier propagation time + directional HUTUBS TOA offset (clamped >= 0.5 samples)
                const int w_sample = (st.emit_write_idx[s] - AuditoryDSPState::kChunkSamples + n) & AuditoryDSPState::kEmitMask;
                const double d_base = (r_center_n / AuditoryDSPState::kSpeedOfSound) * double(AuditoryDSPState::kFs);
                const double d_L = std::max(1.0, d_base + tau_L_ex * double(AuditoryDSPState::kFs));
                const double d_R = std::max(1.0, d_base + tau_R_ex * double(AuditoryDSPState::kFs));

                st.spk_hist_L[s][AuditoryDSPState::kHistTaps + n] = nf_L * readRingCubic(st.emit_ring[s], w_sample, d_L);
                st.spk_hist_R[s][AuditoryDSPState::kHistTaps + n] = nf_R * readRingCubic(st.emit_ring[s], w_sample, d_R);
            }

            // Convolve direct path with SH-reconstructed 144-tap HRIR
            const double h_norm = 4.5; // matches nominal HUTUBS RMS amplitude (~0.22 * 4.5 ~ 1.0)
            for (int n = 0; n < AuditoryDSPState::kChunkSamples; ++n) {
                double sumL = 0.0, sumR = 0.0;
                const double* bL = &st.spk_hist_L[s][AuditoryDSPState::kHistTaps + n];
                const double* bR = &st.spk_hist_R[s][AuditoryDSPState::kHistTaps + n];
                for (int t = 0; t < HRTFBank::kNTapsActive; ++t) {
                    sumL += hL_act[t] * bL[-t];
                    sumR += hR_act[t] * bR[-t];
                }
                canal_L[n] += h_norm * sumL;
                canal_R[n] += h_norm * sumR;
            }

            // 3D Torso Ellipsoid shoulder reflection (adds realistic 350-1000 Hz comb notches)
            if (params.enable_torso_reflection) {
                const double proj_s = ~torso_up_W * (spk.pos_world - shoulder_W);
                const double proj_h = ~torso_up_W * (p_head_curr - shoulder_W);
                if (proj_s > -0.10 && proj_h > 0.05) {
                    SimTK::Vec3 spk_mirror = spk.pos_world - (2.0 * std::max(0.0, proj_s)) * torso_up_W;
                    double r_torso = std::max(0.30, (spk_mirror - p_head_curr).norm());
                    double excess_samples = ((r_torso - r_head_curr) / AuditoryDSPState::kSpeedOfSound) * double(AuditoryDSPState::kFs);
                    double g_torso = 0.32 / std::max(r_torso, 0.35);
                    double torso_delay_L = std::max(1.0, (r_torso / AuditoryDSPState::kSpeedOfSound + tau_L_ex) * double(AuditoryDSPState::kFs));
                    double torso_delay_R = std::max(1.0, (r_torso / AuditoryDSPState::kSpeedOfSound + tau_R_ex) * double(AuditoryDSPState::kFs));
                    (void)excess_samples;
                    for (int n = 0; n < AuditoryDSPState::kChunkSamples; ++n) {
                        const int w_sample = (st.emit_write_idx[s] - AuditoryDSPState::kChunkSamples + n) & AuditoryDSPState::kEmitMask;
                        canal_L[n] += g_torso * readRingCubic(st.emit_ring[s], w_sample, torso_delay_L);
                        canal_R[n] += g_torso * readRingCubic(st.emit_ring[s], w_sample, torso_delay_R);
                    }
                }
            }

            // 24-image 2nd-order Room ISM + feed FDN late tail
            if (params.enable_room_reverb) {
                auto mirrorAxis = [](double p0, double lo, double hi, int k) -> double {
                    double W = hi - lo;
                    if (k == 0) return p0;
                    if ((k & 1) != 0) {
                        // Odd reflection order: (-1)->2*lo-p0, (+1)->2*hi-p0
                        return (k > 0) ? (2.0 * hi - p0 + double(k - 1) * W)
                                       : (2.0 * lo - p0 + double(k + 1) * W);
                    }
                    return p0 + double(k) * W;
                };

                for (int kx = -2; kx <= 2; ++kx) {
                    for (int ky = -2; ky <= 2; ++ky) {
                        for (int kz = -2; kz <= 2; ++kz) {
                            const int ord = std::abs(kx) + std::abs(ky) + std::abs(kz);
                            if (ord < 1 || ord > 2) continue;
                            const SimTK::Vec3 p_img(
                                mirrorAxis(spk.pos_world[0], xmin, xmax, kx),
                                mirrorAxis(spk.pos_world[1], ymin, ymax, ky),
                                mirrorAxis(spk.pos_world[2], zmin, zmax, kz)
                            );
                            const SimTK::Vec3 d_img_W = p_img - p_head_curr;
                            const double r_img = std::max(0.35, d_img_W.norm());
                            const SimTK::Vec3 u_img_H = (~R_WH_curr) * (d_img_W / r_img);

                            // Spatial Woodworth ITD & 1st-order head shadow ILD for early wall image
                            const double itd_img = -0.00066 * u_img_H[2];
                            const double g_refl = std::pow(rho_wall, double(ord)) / r_img;
                            const double g_L_img = g_refl * std::max(0.25, 1.0 - 0.55 * u_img_H[2]);
                            const double g_R_img = g_refl * std::max(0.25, 1.0 + 0.55 * u_img_H[2]);
                            const double d_img_L = std::max(1.0, std::min(double(AuditoryDSPState::kEmitRingSize - 5),
                                (r_img / AuditoryDSPState::kSpeedOfSound - 0.5 * itd_img) * double(AuditoryDSPState::kFs)));
                            const double d_img_R = std::max(1.0, std::min(double(AuditoryDSPState::kEmitRingSize - 5),
                                (r_img / AuditoryDSPState::kSpeedOfSound + 0.5 * itd_img) * double(AuditoryDSPState::kFs)));

                            // Hoist linear/cubic delay indices & coefficients outside n=0..95 loop (constant per chunk)
                            const int diL = int(std::floor(d_img_L));
                            const double fL = d_img_L - double(diL);
                            const int diR = int(std::floor(d_img_R));
                            const double fR = d_img_R - double(diR);
                            const double g_fdn = (ord == 2) ? (0.06 * g_refl) : 0.0;
                            const double* ring = st.emit_ring[s].data();
                            // Contiguous fast-path eliminates & kEmitMask bit-masking inside AVX2 loop when non-wrapping
                            const int w0 = st.emit_write_idx[s] - AuditoryDSPState::kChunkSamples;
                            const int idx0_L = (w0 - diL) & AuditoryDSPState::kEmitMask;
                            const int idx0_R = (w0 - diR) & AuditoryDSPState::kEmitMask;
                            if (idx0_L >= 1 && idx0_L + AuditoryDSPState::kChunkSamples < AuditoryDSPState::kEmitRingSize &&
                                idx0_R >= 1 && idx0_R + AuditoryDSPState::kChunkSamples < AuditoryDSPState::kEmitRingSize) {
                                const double* pL0 = &ring[idx0_L];
                                const double* pLm = &ring[idx0_L - 1];
                                const double* pR0 = &ring[idx0_R];
                                const double* pRm = &ring[idx0_R - 1];
                                for (int n = 0; n < AuditoryDSPState::kChunkSamples; ++n) {
                                    const double sigL = pL0[n] + fL * (pLm[n] - pL0[n]);
                                    const double sigR = pR0[n] + fR * (pRm[n] - pR0[n]);
                                    canal_L[n] += g_L_img * sigL;
                                    canal_R[n] += g_R_img * sigR;
                                    fdn_drive_chunk[n] += g_fdn * (sigL + sigR);
                                }
                            } else {
                                for (int n = 0; n < AuditoryDSPState::kChunkSamples; ++n) {
                                    const int w_sample = (w0 + n) & AuditoryDSPState::kEmitMask;
                                    double yL0 = ring[(w_sample - diL) & AuditoryDSPState::kEmitMask];
                                    double yL1 = ring[(w_sample - diL - 1) & AuditoryDSPState::kEmitMask];
                                    double sigL = yL0 + fL * (yL1 - yL0);
                                    double yR0 = ring[(w_sample - diR) & AuditoryDSPState::kEmitMask];
                                    double yR1 = ring[(w_sample - diR - 1) & AuditoryDSPState::kEmitMask];
                                    double sigR = yR0 + fR * (yR1 - yR0);
                                    canal_L[n] += g_L_img * sigL;
                                    canal_R[n] += g_R_img * sigR;
                                    fdn_drive_chunk[n] += g_fdn * (sigL + sigR);
                                }
                            }
                        }
                    }
                }
            }
        }

        // 4-delay Householder FDN late diffuse tail
        if (params.enable_room_reverb) {
            const double ln10_3 = std::log(1000.0);
            double fdn_g[AuditoryDSPState::kFdnOrder];
            for (int i = 0; i < AuditoryDSPState::kFdnOrder; ++i) {
                double d_s = double(AuditoryDSPState::kFdnDelays[i]) / double(AuditoryDSPState::kFs);
                fdn_g[i] = std::exp(-ln10_3 * d_s / rt60);
            }
            for (int n = 0; n < AuditoryDSPState::kChunkSamples; ++n) {
                double x[AuditoryDSPState::kFdnOrder];
                double sum_x = 0.0;
                for (int i = 0; i < AuditoryDSPState::kFdnOrder; ++i) {
                    int p = st.fdn_pos[i];
                    double raw = st.fdn_lines[i][p];
                    st.fdn_lp[i] = 0.72 * st.fdn_lp[i] + 0.28 * raw; // air HF absorption
                    x[i] = fdn_g[i] * st.fdn_lp[i];
                    sum_x += x[i];
                }
                const double half_sum = 0.5 * sum_x; // Householder H = I - 0.5 * 1*1^T
                for (int i = 0; i < AuditoryDSPState::kFdnOrder; ++i) {
                    double fb = x[i] - half_sum + fdn_drive_chunk[n];
                    int p = st.fdn_pos[i];
                    st.fdn_lines[i][p] = fb;
                    st.fdn_pos[i] = (p + 1) % AuditoryDSPState::kFdnDelays[i];
                }
                // Decorrelated diffuse binaural injection (+ + - - vs + - + -)
                canal_L[n] += 0.18 * (x[0] + x[1] - x[2] - x[3]);
                canal_R[n] += 0.18 * (x[0] - x[1] + x[2] - x[3]);
            }
        }

        // 64-channel CARFAC v2 + Precedence-Effect MSO / LSO / DCN accumulation
        double ear_sq_L = 0.0, ear_sq_R = 0.0;
        double ihc_sq_L = 0.0;
        double bm_o[2][AuditoryDSPState::kNCochlea];
        double bm_lin[2][AuditoryDSPState::kNCochlea];
        double ihc_o[2][AuditoryDSPState::kNCochlea];

        std::array<double, AuditoryDSPState::kNLags> mso_xcorr{};
        std::array<double, AuditoryDSPState::kNLags> mso_ER_lag{};
        mso_xcorr.fill(0.0);
        mso_ER_lag.fill(0.0);
        double mso_EL = 0.0, mso_ER = 0.0;
        double lso_EL = 0.0, lso_ER = 0.0;
        std::array<double, HRTFBank::kNSpecBands> dcn_EL{};
        std::array<double, HRTFBank::kNSpecBands> dcn_ER{};
        dcn_EL.fill(0.0);
        dcn_ER.fill(0.0);

        // Dominant pure-tone phase-locking tracker (when single tone active)
        double tone_f = (active_spk > 0 && speakers[0].signal_mode == 1) ? speakers[0].freq_hz : 500.0;
        const double tone_dphi = 2.0 * kAudPi * tone_f / double(AuditoryDSPState::kFs);
        double cs_cur = std::cos(2.0 * kAudPi * tone_f * t_chunk_start);
        double sn_cur = std::sin(2.0 * kAudPi * tone_f * t_chunk_start);
        const double cs_step = std::cos(tone_dphi), sn_step = std::sin(tone_dphi);
        double vs_cos[AuditoryDSPState::kNCochlea]{};
        double vs_sin[AuditoryDSPState::kNCochlea]{};
        double vs_dc[AuditoryDSPState::kNCochlea]{};
        double ch_bm_pwr[AuditoryDSPState::kNCochlea]{};
        double prec_eta_sum = 0.0;

        for (int n = 0; n < AuditoryDSPState::kChunkSamples; ++n) {
            const double inL = canal_L[n];
            const double inR = canal_R[n];
            ear_sq_L += inL * inL;
            ear_sq_R += inR * inR;

            // Zero-crossing upward edge interpolation for exact instantaneous carrier frequency
            const double t_zc_n = double(st.zc_sample_counter) / double(AuditoryDSPState::kFs);
            if (st.zc_prev_x < 0.0 && inL >= 0.0 && (inL - st.zc_prev_x) > 1e-12) {
                const double frac = -st.zc_prev_x / (inL - st.zc_prev_x);
                const double t_cross = t_zc_n - (1.0 - frac) / double(AuditoryDSPState::kFs);
                if (st.zc_last_t > 0.0) {
                    const double per = t_cross - st.zc_last_t;
                    if (per > 4e-5 && per < 0.02) {
                        st.zc_smooth_period_s = (st.zc_smooth_period_s <= 0.0)
                            ? per
                            : (0.85 * st.zc_smooth_period_s + 0.15 * per);
                        st.out_ear_freq_L_hz = 1.0 / st.zc_smooth_period_s;
                    }
                }
                st.zc_last_t = t_cross;
            }
            st.zc_prev_x = inL;
            ++st.zc_sample_counter;

            stepEarCARFAC(0, inL, params.left_ear_gain, params.ohc_health_L, params.ihc_health_L, bm_o[0], bm_lin[0], ihc_o[0]);
            stepEarCARFAC(1, inR, params.right_ear_gain, params.ohc_health_R, params.ihc_health_R, bm_o[1], bm_lin[1], ihc_o[1]);

            const int wp = st.ihc_ring_pos;
            for (int c = 0; c < AuditoryDSPState::kNCochlea; ++c) {
                const int mslot = ch_mso_slot[c];
                if (mslot >= 0) {
                    // ~260 Hz high-pass blocks unipolar click envelope while preserving [250..1500 Hz] AC fine structure
                    st.ihc_dc[0][mslot] += 0.034 * (ihc_o[0][c] - st.ihc_dc[0][mslot]);
                    st.ihc_dc[1][mslot] += 0.034 * (ihc_o[1][c] - st.ihc_dc[1][mslot]);
                    st.ihc_delay[0][mslot][wp] = ihc_o[0][c] - st.ihc_dc[0][mslot];
                    st.ihc_delay[1][mslot][wp] = ihc_o[1][c] - st.ihc_dc[1][mslot];
                }
                ihc_sq_L += bm_o[0][c] * bm_o[0][c];
                ch_bm_pwr[c] += bm_o[0][c] * bm_o[0][c];
                double y = ihc_o[0][c];
                vs_cos[c] += y * cs_cur;
                vs_sin[c] += y * sn_cur;
                vs_dc[c] += y;
            }
            const double nxt_cs = cs_cur * cs_step - sn_cur * sn_step;
            const double nxt_sn = sn_cur * cs_step + cs_cur * sn_step;
            cs_cur = nxt_cs;
            sn_cur = nxt_sn;

            // Precedence effect onset capture / echo suppression envelope
            const double p_inst = std::sqrt(0.5 * (inL * inL * params.left_ear_gain * params.left_ear_gain +
                                                   inR * inR * params.right_ear_gain * params.right_ear_gain) + 1e-24);
            st.env_fast = 0.965 * st.env_fast + 0.035 * p_inst;
            st.env_slow = 0.998 * st.env_slow + 0.002 * p_inst;

            if (st.env_fast > 2.2 * std::max(st.env_slow, 1e-5) && st.inhibit_rem == 0) {
                st.onset_peak = st.env_fast;
                st.capture_rem = 144;  // 3.0 ms lead wavefront capture (covers CARFAC & ITD group delay)
                st.inhibit_rem = 1200; // 25.0 ms Law of the First Wavefront echo suppression
            }
            double cue_w = 1.0;
            if (st.capture_rem > 0) {
                cue_w = 5.0;
                prec_eta_sum += 4.0;
                --st.capture_rem;
            } else if (st.inhibit_rem > 0) {
                if (st.env_fast <= 1.5 * st.onset_peak) {
                    cue_w = std::max(0.01, (1.0 - params.precedence_echo_suppress) * 0.25);
                    prec_eta_sum += std::max(0.02, 1.0 - params.precedence_echo_suppress);
                } else {
                    prec_eta_sum += 1.0;
                }
                --st.inhibit_rem;
            } else {
                prec_eta_sum += 1.0;
            }

            // MSO ITD cross-correlation over subsampled low-freq channels (power-of-2 bitmask, even samples)
            const int ring_mask = AuditoryDSPState::kIhcRingLen - 1;
            const int base_p = (wp - AuditoryDSPState::kMaxLag) & ring_mask;
            const bool do_mso = ((n & 1) == 0);
            for (int c = 0; c < AuditoryDSPState::kNCochlea; ++c) {
                const int mslot = ch_mso_slot[c];
                if (do_mso && mslot >= 0) {
                    const double yL_ref = st.ihc_delay[0][mslot][base_p];
                    const double yR_ref = st.ihc_delay[1][mslot][base_p];
                    const double wyL = cue_w * yL_ref;
                    mso_EL += wyL * yL_ref;
                    mso_ER += cue_w * yR_ref * yR_ref;
                    const double* pR = st.ihc_delay[1][mslot].data();
                    for (int li = 0; li < AuditoryDSPState::kNLags; ++li) {
                        const int idxR = (base_p + (li - AuditoryDSPState::kMaxLag)) & ring_mask;
                        const double rval = pR[idxR];
                        mso_xcorr[li] += wyL * rval;
                        mso_ER_lag[li] += cue_w * rval * rval;
                    }
                }
                if (ch_is_lso[c]) {
                    lso_EL += cue_w * bm_lin[0][c] * bm_lin[0][c];
                    lso_ER += cue_w * bm_lin[1][c] * bm_lin[1][c];
                }
                const int b = ch_dcn_band[c];
                if (b >= 0) {
                    dcn_EL[b] += cue_w * bm_lin[0][c] * bm_lin[0][c];
                    dcn_ER[b] += cue_w * bm_lin[1][c] * bm_lin[1][c];
                }
            }
            st.ihc_ring_pos = (wp + 1) & ring_mask;
        }

        // Vector strength from max-energy cochlear channel & comb contrast in 250-1500 Hz
        int best_ch = 0;
        int ch_500 = 0;
        double best_500_diff = 1e9;
        double min_comb_p = 1e30, max_comb_p = 0.0;
        for (int c = 0; c < AuditoryDSPState::kNCochlea; ++c) {
            if (ch_bm_pwr[c] > ch_bm_pwr[best_ch]) best_ch = c;
            double d500 = std::abs(cf_hz[c] - 500.0);
            if (d500 < best_500_diff) {
                best_500_diff = d500;
                ch_500 = c;
            }
            if (cf_hz[c] >= 250.0 && cf_hz[c] <= 1500.0) {
                min_comb_p = std::min(min_comb_p, ch_bm_pwr[c]);
                max_comb_p = std::max(max_comb_p, ch_bm_pwr[c]);
            }
        }
        st.out_comb_contrast_db = (max_comb_p > 1e-24 && min_comb_p > 0.0)
            ? 10.0 * std::log10((max_comb_p + 1e-24) / (min_comb_p + 1e-24))
            : 0.0;
        st.out_bm_probe_L = bm_o[0][ch_500];
        double vs_best = (vs_dc[best_ch] > 1e-12)
            ? std::sqrt(vs_cos[best_ch] * vs_cos[best_ch] + vs_sin[best_ch] * vs_sin[best_ch]) / vs_dc[best_ch]
            : 0.0;
        st.out_ihc_vector_strength = std::max(0.0, std::min(1.0, vs_best));
        st.out_ear_rms_L = std::sqrt(ear_sq_L / double(AuditoryDSPState::kChunkSamples));
        st.out_ear_rms_R = std::sqrt(ear_sq_R / double(AuditoryDSPState::kChunkSamples));
        st.out_cochlea_out_db = 10.0 * std::log10((ch_bm_pwr[best_ch] / double(AuditoryDSPState::kChunkSamples)) + 1e-18);

        // Extract scalar Cauchy-Schwarz normalized MSO ITD (prevents rising-edge +38 wrap artifact!), LSO ILD
        int best_li = AuditoryDSPState::kMaxLag;
        double best_ncc = -1.0;
        std::array<double, AuditoryDSPState::kNLags> mso_ncc{};
        for (int li = 0; li < AuditoryDSPState::kNLags; ++li) {
            const double den = std::sqrt(std::max(1e-24, mso_EL * mso_ER_lag[li]));
            mso_ncc[li] = (mso_EL > 1e-18 && mso_ER_lag[li] > 1e-18) ? (mso_xcorr[li] / den) : 0.0;
            if (mso_ncc[li] > best_ncc) {
                best_ncc = mso_ncc[li];
                best_li = li;
            }
        }
        double lag_star = double(best_li - AuditoryDSPState::kMaxLag);
        if (best_li > 0 && best_li + 1 < AuditoryDSPState::kNLags) {
            double ym = mso_ncc[best_li - 1];
            double y0 = mso_ncc[best_li];
            double yp = mso_ncc[best_li + 1];
            double denom = ym - 2.0 * y0 + yp;
            if (std::abs(denom) > 1e-18) {
                lag_star += std::max(-0.5, std::min(0.5, 0.5 * (ym - yp) / denom));
            }
        }
        st.out_itd_s = lag_star / double(AuditoryDSPState::kFs);
        const double ild_db_meas = 10.0 * std::log10((lso_EL + 1e-18) / (lso_ER + 1e-18));
        st.out_ild_db = ild_db_meas;

        // DCN calibrated zero-mean 16-band spectrum (temporally smoothed + Parseval template calibrated)
        const double total_rms_dcn = 0.5 * (st.out_ear_rms_L * params.left_ear_gain +
                                            st.out_ear_rms_R * params.right_ear_gain);
        std::array<double, HRTFBank::kNSpecBands> obs_spec_L{};
        std::array<double, HRTFBank::kNSpecBands> obs_spec_R{};
        double mL = 0.0, mR = 0.0;
        int n_val = 0;
        for (int b = 0; b < HRTFBank::kNSpecBands; ++b) {
            if (!spec_band_valid[b]) continue;
            if (total_rms_dcn > 1e-4) {
                st.dcn_smooth_L[b] = (st.dcn_smooth_L[b] <= 0.0) ? dcn_EL[b] : (0.85 * st.dcn_smooth_L[b] + 0.15 * dcn_EL[b]);
                st.dcn_smooth_R[b] = (st.dcn_smooth_R[b] <= 0.0) ? dcn_ER[b] : (0.85 * st.dcn_smooth_R[b] + 0.15 * dcn_ER[b]);
            }
            const double pL_eff = (st.dcn_smooth_L[b] > 0.0) ? st.dcn_smooth_L[b] : dcn_EL[b];
            const double pR_eff = (st.dcn_smooth_R[b] > 0.0) ? st.dcn_smooth_R[b] : dcn_ER[b];
            obs_spec_L[b] = 10.0 * std::log10(pL_eff + 1e-18) - brain_dcn_dif_L[b];
            obs_spec_R[b] = 10.0 * std::log10(pR_eff + 1e-18) - brain_dcn_dif_R[b];
            mL += obs_spec_L[b];
            mR += obs_spec_R[b];
            ++n_val;
        }
        if (n_val > 0) {
            mL /= double(n_val);
            mR /= double(n_val);
            for (int b = 0; b < HRTFBank::kNSpecBands; ++b) {
                if (spec_band_valid[b]) {
                    obs_spec_L[b] -= mL;
                    obs_spec_R[b] -= mR;
                }
            }
        }
        const double ear_sum = lso_EL + lso_ER + 1e-18;
        const double w_dcn_L = lso_EL / ear_sum;
        const double w_dcn_R = lso_ER / ear_sum;

        // S^2 Step A: Co-rotating Wallach SO(3) inertial-proxy frame (0 numerical diffusion!)
        const SimTK::Vec3 omega_H_true = (~R_WH_curr) * omega_WH;
        const SimTK::Vec3 omega_est_H = (params.use_skull_omega_for_wallach ? omega_H_true : SimTK::Vec3(0.0)) +
                                        params.wallach_omega_bias_head;
        if (params.use_wallach_advection) {
            const double ang_step = omega_est_H.norm() * AuditoryDSPState::kDtChunk;
            if (ang_step > 1e-8) {
                const SimTK::Rotation dR(ang_step, SimTK::UnitVec3(omega_est_H / omega_est_H.norm()));
                st.Q_wallach = st.Q_wallach * dR;
            }
        }

        // Map Wallach inertial-proxy lattice directions u_j = Q_wallach^T * fib_j into Skull frame H
        // When Q_wallach == I (static), template lookup is exact identity O(1); when rotating, top-3 Voronoi barycentric blend
        const SimTK::Mat33 Qm = st.Q_wallach.asMat33();
        const double q_trace = Qm(0, 0) + Qm(1, 1) + Qm(2, 2);
        const bool wallach_is_identity = (!params.use_wallach_advection) || (q_trace > 2.999999);
        const SimTK::Rotation Qt_wallach = ~st.Q_wallach;

        // Cue reliability weights (drops gracefully on silence, incoherent multi-speaker diffuse field, or monaural deafness)
        const double binaural_rms = std::min(st.out_ear_rms_L * params.left_ear_gain,
                                             st.out_ear_rms_R * params.right_ear_gain);
        const double total_rms = 0.5 * (st.out_ear_rms_L * params.left_ear_gain +
                                        st.out_ear_rms_R * params.right_ear_gain);
        const double snr_gate = std::min(1.0, total_rms / 1e-4);
        const double itd_conf = (binaural_rms > 1e-6) ? std::max(0.0, std::min(1.0, best_ncc)) : 0.0;
        (void)mso_ER;
        const double ild_conf = (total_rms > 1e-6) ? 1.0 : 0.0;
        const double coh_lin = (binaural_rms > 1e-6)
            ? std::max(0.0, std::min(1.0, (itd_conf - 0.58) / 0.28))
            : std::max(0.35, std::min(1.0, std::abs(ild_db_meas) / 15.0));
        const double coh_gate = std::max(0.02, coh_lin * coh_lin);

        // S^2 Step B: Bayesian likelihood update from MSO + LSO + DCN
        double max_logl = -1e18;
        std::array<double, HRTFBank::kNDirs> logL{};
        for (int j = 0; j < HRTFBank::kNDirs; ++j) {
            double pred_itd = brain_hrtf.tpl_itd_s[j];
            double pred_ild = brain_hrtf.tpl_ild_db[j];
            std::array<double, HRTFBank::kNSpecBands> interp_sL{};
            std::array<double, HRTFBank::kNSpecBands> interp_sR{};
            int k_use = j;
            if (!wallach_is_identity) {
                const SimTK::Vec3 u_H = Qt_wallach * brain_hrtf.fib_dirs_H[j];
                // Top-3 cosine interpolation over nearest lattice points (keeps cues smooth across rotation!)
                int k0 = 0, k1 = 0, k2 = 0;
                double c0 = -2.0, c1 = -2.0, c2 = -2.0;
                for (int k = 0; k < HRTFBank::kNDirs; ++k) {
                    double cs = ~u_H * brain_hrtf.fib_dirs_H[k];
                    if (cs > c0) {
                        c2 = c1; k2 = k1;
                        c1 = c0; k1 = k0;
                        c0 = cs; k0 = k;
                    } else if (cs > c1) {
                        c2 = c1; k2 = k1;
                        c1 = cs; k1 = k;
                    } else if (cs > c2) {
                        c2 = cs; k2 = k;
                    }
                }
                double w0 = std::max(0.0, c0 - 0.85) + 1e-4;
                double w1 = std::max(0.0, c1 - 0.85);
                double w2 = std::max(0.0, c2 - 0.85);
                double ws = w0 + w1 + w2;
                w0 /= ws; w1 /= ws; w2 /= ws;
                pred_itd = w0 * brain_hrtf.tpl_itd_s[k0] + w1 * brain_hrtf.tpl_itd_s[k1] + w2 * brain_hrtf.tpl_itd_s[k2];
                pred_ild = w0 * brain_hrtf.tpl_ild_db[k0] + w1 * brain_hrtf.tpl_ild_db[k1] + w2 * brain_hrtf.tpl_ild_db[k2];
                k_use = k0;
                if (params.dcn_spectral_weight > 0.0 && n_val > 0) {
                    for (int b = 0; b < HRTFBank::kNSpecBands; ++b) {
                        interp_sL[b] = w0 * brain_dcn_tpl_L[k0 * HRTFBank::kNSpecBands + b] +
                                       w1 * brain_dcn_tpl_L[k1 * HRTFBank::kNSpecBands + b] +
                                       w2 * brain_dcn_tpl_L[k2 * HRTFBank::kNSpecBands + b];
                        interp_sR[b] = w0 * brain_dcn_tpl_R[k0 * HRTFBank::kNSpecBands + b] +
                                       w1 * brain_dcn_tpl_R[k1 * HRTFBank::kNSpecBands + b] +
                                       w2 * brain_dcn_tpl_R[k2 * HRTFBank::kNSpecBands + b];
                    }
                }
            }

            double ll = 0.0;
            if (snr_gate > 0.01) {
                double e_itd = (st.out_itd_s - pred_itd) / 90e-6;
                double e_ild = (ild_db_meas - pred_ild) / 3.5;
                ll -= 0.5 * e_itd * e_itd * itd_conf * params.itd_weight;
                ll -= 0.5 * e_ild * e_ild * ild_conf * params.ild_weight;

                if (params.dcn_spectral_weight > 0.0 && n_val > 0) {
                    double mse = 0.0;
                    for (int b = 0; b < HRTFBank::kNSpecBands; ++b) {
                        if (!spec_band_valid[b]) continue;
                        double sL = wallach_is_identity ? brain_dcn_tpl_L[k_use * HRTFBank::kNSpecBands + b] : interp_sL[b];
                        double sR = wallach_is_identity ? brain_dcn_tpl_R[k_use * HRTFBank::kNSpecBands + b] : interp_sR[b];
                        double dL = obs_spec_L[b] - sL;
                        double dR = obs_spec_R[b] - sR;
                        mse += w_dcn_L * dL * dL + w_dcn_R * dR * dR;
                    }
                    mse /= double(n_val);
                    ll -= 0.5 * (mse / 2.5) * params.dcn_spectral_weight;
                }
            }
            logL[j] = ll * snr_gate;
            if (logL[j] > max_logl) max_logl = logL[j];
        }

        const double prec_eta_scale = prec_eta_sum / double(AuditoryDSPState::kChunkSamples);
        const double eta = (total_rms > 5e-4) ? (0.055 * coh_gate * prec_eta_scale) : 0.0; // ~36 ms auditory integration window
        const double uniform_leak = 0.004;
        double sum_p = 0.0;
        int j_argmax = 0;
        double p_argmax = -1.0;
        for (int j = 0; j < HRTFBank::kNDirs; ++j) {
            double prior = (1.0 - uniform_leak) * st.belief_S2[j] + uniform_leak / double(HRTFBank::kNDirs);
            double post = prior * std::exp(eta * (logL[j] - max_logl));
            st.belief_S2[j] = post;
            sum_p += post;
        }
        SimTK::Vec3 mean_W(0.0);
        for (int j = 0; j < HRTFBank::kNDirs; ++j) {
            st.belief_S2[j] /= std::max(sum_p, 1e-18);
            mean_W += st.belief_S2[j] * brain_hrtf.fib_dirs_H[j];
            if (st.belief_S2[j] > p_argmax) {
                p_argmax = st.belief_S2[j];
                j_argmax = j;
            }
        }

        const SimTK::Vec3 mean_vec = Qt_wallach * mean_W;
        const double R_bar = mean_vec.norm();
        // Certainty scales with spherical concentration R_bar, SNR, and binaural IACC coherence
        st.out_certainty = std::max(0.0, std::min(1.0, R_bar * snr_gate * coh_gate));
        if (R_bar > 0.25) {
            st.out_dir_H = mean_vec / R_bar;
        } else {
            // Near bimodal front/back tie: return posterior MAP peak softly blended
            SimTK::Vec3 peak_dir = Qt_wallach * brain_hrtf.fib_dirs_H[j_argmax];
            SimTK::Vec3 blend = peak_dir * 0.25 + mean_vec;
            st.out_dir_H = (blend.norm() > 1e-12) ? (blend / blend.norm()) : peak_dir;
        }
        st.out_anchor_W = R_WH_curr * st.out_dir_H;

        st.prev_head_pos_W = p_head_curr;
        st.prev_R_WH = R_WH_curr;
        ++st.committed_chunks;

        // Keep compact Simbody rollback checkpoints (chunk 0 + rolling 65 chunks = 0.130 s window)
        checkpoints[st.committed_chunks] = st;
        if (checkpoints.size() > 66) {
            auto it = checkpoints.begin();
            ++it; // keep chunk 0!
            if (it != checkpoints.end()) checkpoints.erase(it);
        }
    }
};

} // namespace OpenSim

#endif // AUDITORY_ACOUSTIC_CORE_H
