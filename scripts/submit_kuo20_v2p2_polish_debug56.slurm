#!/bin/bash
#SBATCH -J HN20_V2P2_PL
#SBATCH -p debug
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=56
#SBATCH --time=03:55:00
#SBATCH -o /arf/scratch/uoguzman/HeadNeck_Control_w_Sensors_Opensim4_6/logs/slurm-HN20_V2P2_POLISH-%j.out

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
export KUO20_MODEL_PATH="/arf/scratch/uoguzman/HeadNeck_Control_w_Sensors_Opensim4_6/osim_files/HYOID_HeadNeckNeural_Model_Kuo20DOF_v2p2.osim"

STEP="${SUB2800_STEP:-joint}"
GENS="${SUB2800_GENS:-7}"
JSIGMA="${SUB2800_JOINT_SIGMA:-0.30}"
EXTRA_ARGS=""
if [ "${SUB2800_RESET_ES:-0}" = "1" ]; then
    EXTRA_ARGS="--reset-es"
fi

SEED_PATH="logs/kuo20_v2p2_litdelay_5axis_sub2800_champion.json"
COMMON_ARGS="--model-path ${KUO20_MODEL_PATH} --v2-tracts --lit-delays --freeze-delays-tracts --joint-sigma ${JSIGMA} --seed-json ${SEED_PATH} --state-out logs/kuo20_v2p2_polish_5axis_opt_state.json --champ-out logs/kuo20_v2p2_polish_5axis_sub2800_champion.json --es-ckpt logs/sub2800_v2p2_polish_joint_es.pkl"

echo "[TRUBA V2P2 POLISH 45D DEBUG56] step=${STEP} gens=${GENS} sigma=${JSIGMA} seed=${SEED_PATH} started at $(date) on $(hostname) cpus=${SLURM_CPUS_PER_TASK}"

case "${STEP}" in
    joint)
        export KUO20_INTEGRATOR_ACC="${SUB2800_ACC:-1e-3}"
        export KUO20_INTEGRATOR_DTMAX="${SUB2800_DTMAX:-0.001}"
        echo "[TRUBA V2P2 POLISH 45D] Stage C joint (${GENS} gens): acc=${KUO20_INTEGRATOR_ACC}"
        python -u scripts/optimize_5axis_bode_local.py ${COMMON_ARGS} --phase sub2800_joint --workers 56 --gens "${GENS}" ${EXTRA_ARGS}
        ;;
    final)
        export KUO20_INTEGRATOR_ACC="1e-4"
        export KUO20_INTEGRATOR_DTMAX="0.001"
        echo "[TRUBA V2P2 POLISH 45D] Strict final (acc=1e-4): dt_max=${KUO20_INTEGRATOR_DTMAX}"
        python -u scripts/optimize_5axis_bode_local.py ${COMMON_ARGS} --phase sub2800_final --workers 56
        echo "[TRUBA V2P2 POLISH 45D] Exporting clean .mot files & 5x4 Bode/FFT plot..."
        python -u scripts/export_and_plot_5axis_clean_kuo20.py --model-path "${KUO20_MODEL_PATH}" --champion logs/kuo20_v2p2_polish_5axis_sub2800_champion.json --mot-prefix kuo20_v2p2_polish_clean --plot-name kuo20_v2p2_polish_5axis_sub2800_clean_bode.png
        echo "[TRUBA V2P2 POLISH 45D] Running Layer 9 sensory reweighting unit test..."
        python -u unit_tests/test_layer9_sensory_reweighting.py --model-path "${KUO20_MODEL_PATH}" --champion logs/kuo20_v2p2_polish_5axis_sub2800_champion.json --out-json logs/layer9_sensory_reweighting_v2p2_polish.json --workers 9
        ;;
    *)
        echo "[ERROR] Unknown SUB2800_STEP=${STEP}"
        exit 2
        ;;
esac

echo "[TRUBA V2P2 POLISH 45D DEBUG56] step=${STEP} DONE at $(date)"
