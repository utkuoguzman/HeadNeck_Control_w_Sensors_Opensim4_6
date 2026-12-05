#!/bin/bash
#SBATCH -J HN20_SUB2800
#SBATCH -p debug
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=56
#SBATCH --time=03:55:00
#SBATCH -o /arf/scratch/uoguzman/HeadNeck_Control_w_Sensors_Opensim4_6/logs/slurm-HN20_SUB2800-%j.out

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

STEP="${SUB2800_STEP:-ab}"
GENS="${SUB2800_GENS:-4}"
EXTRA_ARGS=""
if [ "${SUB2800_RESET_ES:-0}" = "1" ]; then
    EXTRA_ARGS="--reset-es"
fi

echo "[TRUBA SUB2800 DEBUG56] step=${STEP} gens=${GENS} started at $(date) on $(hostname) cpus=${SLURM_CPUS_PER_TASK}"

case "${STEP}" in
    ab)
        python -u scripts/optimize_5axis_bode_local.py --phase sub2800_ab --workers 56
        ;;
    joint)
        python -u scripts/optimize_5axis_bode_local.py --phase sub2800_joint --workers 56 --gens "${GENS}" ${EXTRA_ARGS}
        ;;
    final)
        python -u scripts/optimize_5axis_bode_local.py --phase sub2800_final --workers 56
        echo "[TRUBA SUB2800 DEBUG56] Exporting clean .mot files & 5x4 Bode/FFT plot..."
        python -u scripts/export_and_plot_5axis_clean_kuo20.py --champion logs/kuo20_5axis_clean_sub5k_champion.json
        echo "[TRUBA SUB2800 DEBUG56] Running Layer 9 sensory reweighting unit test..."
        python -u unit_tests/test_layer9_sensory_reweighting.py --champion logs/kuo20_5axis_clean_sub5k_champion.json --workers 9
        ;;
    *)
        echo "[ERROR] Unknown SUB2800_STEP=${STEP}"
        exit 2
        ;;
esac

echo "[TRUBA SUB2800 DEBUG56] step=${STEP} DONE at $(date)"
