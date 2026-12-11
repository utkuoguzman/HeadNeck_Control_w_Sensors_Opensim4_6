#!/bin/bash
#SBATCH -J HN20_V2P4_CL
#SBATCH -p debug
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=56
#SBATCH --time=03:55:00
#SBATCH -o /arf/scratch/uoguzman/HeadNeck_Control_w_Sensors_Opensim4_6/logs/slurm-HN20_V2P4_CLEAN-%j.out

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

STEP="${SUB2800_STEP:-sagittal}"
GENS="${SUB2800_GENS:-6}"
JSIGMA="${SUB2800_JOINT_SIGMA:-0.28}"
EXTRA_ARGS=""
if [ "${SUB2800_RESET_ES:-0}" = "1" ]; then
    EXTRA_ARGS="--reset-es"
fi

SEED_PATH="${SUB2800_SEED:-logs/seed_v2p4_clean_initial.json}"
STATE_OUT="logs/kuo20_v2p4_clean_5axis_opt_state.json"
CORAX_STATE="logs/kuo20_v2p4_clean_corax_state.json"
CORAX_CHAMP="logs/kuo20_v2p4_clean_corax_champion.json"
CHAMP_OUT="logs/kuo20_v2p4_clean_5axis_sub2800_champion.json"
ES_CKPT="logs/sub2800_v2p4_clean_joint_es.pkl"
COMMON_ARGS="--model-path ${KUO20_MODEL_PATH} --v2-tracts --lit-delays --freeze-delays-only --joint-sigma ${JSIGMA} --seed-json ${SEED_PATH} --state-out ${STATE_OUT} --champ-out ${CHAMP_OUT} --es-ckpt ${ES_CKPT}"

echo "[TRUBA V2P4 CLEAN DEBUG56] step=${STEP} gens=${GENS} sigma=${JSIGMA} seed=${SEED_PATH} started at $(date) on $(hostname) cpus=${SLURM_CPUS_PER_TASK}"

case "${STEP}" in
    sagittal)
        export KUO20_INTEGRATOR_ACC="${SUB2800_ACC:-1e-3}"
        export KUO20_INTEGRATOR_DTMAX="${SUB2800_DTMAX:-0.001}"
        echo "[TRUBA V2P4 CLEAN] Block 1A — Sagittal (APEO + PitchMA, 19D, pop=28, ${GENS} gens @ auto)"
        python -u scripts/optimize_5axis_bode_local.py ${COMMON_ARGS} --fresh --phase sub2800_sagittal --workers 56 --ab-gens "${GENS}" --ab-pert-dur auto
        ;;
    corax_parallel)
        export KUO20_INTEGRATOR_ACC="${SUB2800_ACC:-1e-3}"
        export KUO20_INTEGRATOR_DTMAX="${SUB2800_DTMAX:-0.001}"
        echo "[TRUBA V2P4 CLEAN] Block 1B (Concurrent) — Coronal (LatEC + RollEC, 10D) + Axial (YawMA, 4D): ${GENS}+3 gens @ auto"
        python -u scripts/optimize_5axis_bode_local.py --model-path "${KUO20_MODEL_PATH}" --v2-tracts --lit-delays --freeze-delays-only --joint-sigma "${JSIGMA}" --seed-json "${SEED_PATH}" --state-out "${CORAX_STATE}" --champ-out "${CORAX_CHAMP}" --es-ckpt "logs/sub2800_v2p4_corax_es.pkl" --fresh --phase sub2800_corax --workers 56 --ab-gens "${GENS}" --ab-pert-dur auto
        ;;
    merge_joint)
        export KUO20_INTEGRATOR_ACC="${SUB2800_ACC:-1e-3}"
        export KUO20_INTEGRATOR_DTMAX="${SUB2800_DTMAX:-0.001}"
        echo "[TRUBA V2P4 CLEAN] Block 2 — Merge Sagittal + CorAx & Joint 5-Axis Polish (51D, ${GENS} gens @ auto)"
        python -u scripts/optimize_5axis_bode_local.py ${COMMON_ARGS} --merge-corax-state "${CORAX_STATE}" --phase sub2800_joint --workers 56 --gens "${GENS}" --reset-es
        ;;
    joint)
        export KUO20_INTEGRATOR_ACC="${SUB2800_ACC:-1e-3}"
        export KUO20_INTEGRATOR_DTMAX="${SUB2800_DTMAX:-0.001}"
        echo "[TRUBA V2P4 CLEAN] Block 3 — Joint 5-Axis Polish resume (${GENS} gens @ auto)"
        python -u scripts/optimize_5axis_bode_local.py ${COMMON_ARGS} --phase sub2800_joint --workers 56 --gens "${GENS}" ${EXTRA_ARGS}
        ;;
    joint_vol6)
        export KUO20_INTEGRATOR_ACC="${SUB2800_ACC:-1e-3}"
        export KUO20_INTEGRATOR_DTMAX="${SUB2800_DTMAX:-0.001}"
        WVOL="${SUB2800_WVOL:-1.0}"
        V6_STATE="logs/kuo20_v2p4_vol6_opt_state.json"
        V6_CHAMP="logs/kuo20_v2p4_vol6_champion.json"
        V6_CKPT="logs/sub2800_v2p4_vol6_joint_es.pkl"
        V6_POP="${SUB2800_POP:-9}"
        echo "[TRUBA V2P4 VOL6] Joint 6-Mode (5 Bode + Vol3D, 59D, pop=${V6_POP}, w_vol=${WVOL}, ${GENS} gens @ auto)"
        python -u scripts/optimize_5axis_bode_local.py --model-path "${KUO20_MODEL_PATH}" --v2-tracts --lit-delays --freeze-delays-only --joint-sigma "${JSIGMA}" --seed-json "${SEED_PATH}" --state-out "${V6_STATE}" --champ-out "${V6_CHAMP}" --es-ckpt "${V6_CKPT}" --with-vol3d --opt-vol-params --w-vol "${WVOL}" --pop-a "${V6_POP}" --phase sub2800_joint --workers 56 --gens "${GENS}" ${EXTRA_ARGS}
        ;;
    final)
        export KUO20_INTEGRATOR_ACC="1e-4"
        export KUO20_INTEGRATOR_DTMAX="0.001"
        echo "[TRUBA V2P4 CLEAN] Strict Final Verification (acc=1e-4, dt_max=${KUO20_INTEGRATOR_DTMAX})"
        python -u scripts/optimize_5axis_bode_local.py ${COMMON_ARGS} --phase sub2800_final --workers 56
        echo "[TRUBA V2P4 CLEAN] Exporting clean .mot files & 5x4 Bode/FFT plot..."
        python -u scripts/export_and_plot_5axis_clean_kuo20.py --model-path "${KUO20_MODEL_PATH}" --champion "${CHAMP_OUT}" --mot-prefix kuo20_v2p4_clean --plot-name kuo20_v2p4_clean_5axis_sub2800_bode.png
        echo "[TRUBA V2P4 CLEAN] Running Layer 9 sensory reweighting unit test..."
        python -u unit_tests/test_layer9_sensory_reweighting.py --model-path "${KUO20_MODEL_PATH}" --champion "${CHAMP_OUT}" --out-json logs/layer9_sensory_reweighting_v2p4_clean.json --workers 9
        echo "[TRUBA V2P4 CLEAN] Running 125-parameter literature compliance audit..."
        python -u tools/audit_literature_bounds.py --osim "${KUO20_MODEL_PATH}" --champ "${CHAMP_OUT}"
        ;;
    *)
        echo "[ERROR] Unknown SUB2800_STEP=${STEP}"
        exit 2
        ;;
esac

echo "[TRUBA V2P4 CLEAN DEBUG56] step=${STEP} DONE at $(date)"
