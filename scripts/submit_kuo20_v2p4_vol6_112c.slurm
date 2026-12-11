#!/bin/bash
#SBATCH -J HN20_V6_112C
#SBATCH -p debug
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=112
#SBATCH --time=03:55:00
#SBATCH -o /arf/scratch/uoguzman/HeadNeck_Control_w_Sensors_Opensim4_6/logs/slurm-HN20_V6_112C-%j.out

set -e
source /arf/scratch/uoguzman/miniforge3/etc/profile.d/conda.sh
conda activate opensim_env
cd /arf/scratch/uoguzman/HeadNeck_Control_w_Sensors_Opensim4_6
export PYTHONPATH=.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export SIMBODY_NUM_THREADS=1
export SIMB_NUM_THREADS=1
export KUO20_MODEL_PATH="/arf/scratch/uoguzman/HeadNeck_Control_w_Sensors_Opensim4_6/osim_files/HYOID_HeadNeckNeural_Model_Kuo20DOF_v2p4.osim"

STEP="${SUB2800_STEP:-joint_vol6_112c}"
GENS="${SUB2800_GENS:-14}"
JSIGMA="${SUB2800_JOINT_SIGMA:-0.22}"
WVOL="${SUB2800_WVOL:-1.0}"
HFRELW="${SUB2800_HF_REL_W:-35.0}"
V6_POP="${SUB2800_POP:-18}"
SEED_PATH="${SUB2800_SEED:-logs/seed_v2p4_vol6_initial.json}"
V6_STATE="${SUB2800_STATE:-logs/kuo20_v2p4_vol6_opt_state.json}"
V6_CHAMP="${SUB2800_CHAMP:-logs/kuo20_v2p4_vol6_champion.json}"
V6_CKPT="${SUB2800_CKPT:-logs/sub2800_v2p4_vol6_112c_es.pkl}"

EXTRA_ARGS=""
if [ "${SUB2800_RESET_ES:-0}" = "1" ]; then
    EXTRA_ARGS="--reset-es"
fi

echo "[TRUBA V2P4 VOL6 112C] step=${STEP} gens=${GENS} pop=${V6_POP} sigma=${JSIGMA} w_vol=${WVOL} hf_rel_w=${HFRELW} started at $(date) on $(hostname) cpus=${SLURM_CPUS_PER_TASK}"

case "${STEP}" in
    joint_vol6_112c)
        export KUO20_INTEGRATOR_ACC="${SUB2800_ACC:-1e-3}"
        export KUO20_INTEGRATOR_DTMAX="${SUB2800_DTMAX:-0.001}"
        echo "[TRUBA V2P4 VOL6 112C] Joint 6-Mode (5 Bode + Vol3D, 59D, pop=${V6_POP}=108 tasks/wave, w_vol=${WVOL}, hf_rel_w=${HFRELW}, ${GENS} gens @ auto)"
        python -u scripts/optimize_5axis_bode_local.py --model-path "${KUO20_MODEL_PATH}" --v2-tracts --lit-delays --freeze-delays-only --joint-sigma "${JSIGMA}" --seed-json "${SEED_PATH}" --state-out "${V6_STATE}" --champ-out "${V6_CHAMP}" --es-ckpt "${V6_CKPT}" --with-vol3d --opt-vol-params --w-vol "${WVOL}" --hf-rel-weight "${HFRELW}" --pop-a "${V6_POP}" --phase sub2800_joint --workers 112 --gens "${GENS}" ${EXTRA_ARGS}
        ;;
    vol_only_112c)
        export KUO20_INTEGRATOR_ACC="${SUB2800_ACC:-1e-3}"
        export KUO20_INTEGRATOR_DTMAX="${SUB2800_DTMAX:-0.001}"
        echo "[TRUBA V2P4 VOL6 112C] 8D Voluntary-Only Polish (Vol3D only, pop=${V6_POP}, ${GENS} gens, 0.00 Bode impact)"
        python -u scripts/optimize_5axis_bode_local.py --model-path "${KUO20_MODEL_PATH}" --v2-tracts --lit-delays --freeze-delays-only --joint-sigma "${JSIGMA}" --seed-json "${SEED_PATH}" --state-out "${V6_STATE}" --champ-out "${V6_CHAMP}" --es-ckpt "${V6_CKPT}" --with-vol3d --opt-vol-params --w-vol "${WVOL}" --pop-a "${V6_POP}" --phase sub2800_vol_only --workers 112 --gens "${GENS}"
        ;;
    coronal_112c)
        export KUO20_INTEGRATOR_ACC="${SUB2800_ACC:-1e-3}"
        export KUO20_INTEGRATOR_DTMAX="${SUB2800_DTMAX:-0.001}"
        echo "[TRUBA V2P4 VOL6 112C] Pure-Roll 10D Coronal Low-HF Polish (LatEC+RollEC, pop=${V6_POP}, hf_rel_w=${HFRELW}, ${GENS} gens @ auto, 0.00 Pitch/Yaw impact)"
        python -u scripts/optimize_5axis_bode_local.py --model-path "${KUO20_MODEL_PATH}" --v2-tracts --lit-delays --freeze-delays-only --joint-sigma "${JSIGMA}" --seed-json "${SEED_PATH}" --state-out "${V6_STATE}" --champ-out "${V6_CHAMP}" --es-ckpt "${V6_CKPT}" --with-vol3d --opt-vol-params --w-vol "${WVOL}" --hf-rel-weight "${HFRELW}" --pop-a "${V6_POP}" --phase sub2800_coronal --workers 112 --ab-gens "${GENS}" --ab-pert-dur auto
        ;;
    export6)
        export KUO20_INTEGRATOR_ACC="${SUB2800_ACC:-1e-3}"
        export KUO20_INTEGRATOR_DTMAX="${SUB2800_DTMAX:-0.001}"
        EXP_PREFIX="${SUB2800_PREFIX:-kuo20_v2p4_vol6}"
        EXP_MOT="${SUB2800_MOT_DIR:-state_files/champion_v2p4_vol6}"
        EXP_OUT="${SUB2800_OUT_DIR:-results/champion_v2p4_vol6}"
        echo "[TRUBA V2P4 VOL6] Exporting 6-Mode .mot + Bode + Operational-vs-Outside FFT + Vol3D Plots (acc=${KUO20_INTEGRATOR_ACC})"
        python -u scripts/export_and_plot_6mode_vol6_kuo20.py --champion "${V6_CHAMP}" --model-path "${KUO20_MODEL_PATH}" --mot-dir "${EXP_MOT}" --out-dir "${EXP_OUT}" --prefix "${EXP_PREFIX}" --workers 6
        ;;
    final_112c)
        export KUO20_INTEGRATOR_ACC="1e-4"
        export KUO20_INTEGRATOR_DTMAX="0.001"
        echo "[TRUBA V2P4 VOL6 112C] Strict Canonical Final Verification (acc=1e-4, uniform 20.8s, all 6 modes)"
        python -u scripts/optimize_5axis_bode_local.py --model-path "${KUO20_MODEL_PATH}" --v2-tracts --lit-delays --freeze-delays-only --joint-sigma 0.16 --seed-json "${SEED_PATH}" --state-out "${V6_STATE}" --champ-out "${V6_CHAMP}" --es-ckpt "${V6_CKPT}" --with-vol3d --opt-vol-params --w-vol "${WVOL}" --hf-rel-weight "${HFRELW}" --pop-a 18 --phase sub2800_final --workers 112
        python -u scripts/export_and_plot_6mode_vol6_kuo20.py --champion "${V6_CHAMP}" --model-path "${KUO20_MODEL_PATH}" --mot-dir "state_files/champion_v2p4_vol6_final" --out-dir "results/champion_v2p4_vol6_final" --prefix "kuo20_v2p4_vol6_final" --workers 6
        ;;
    *)
        echo "Unknown SUB2800_STEP=${STEP}" >&2
        exit 2
        ;;
esac

echo "[TRUBA V2P4 VOL6 112C] step=${STEP} DONE at $(date)"
