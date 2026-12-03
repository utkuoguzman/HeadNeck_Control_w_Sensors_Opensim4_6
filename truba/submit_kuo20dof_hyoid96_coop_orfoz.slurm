#!/bin/bash
#SBATCH -J HN20_Coop112
#SBATCH -A uoguzman
#SBATCH -p orfoz
#SBATCH -N 1
#SBATCH -n 112
#SBATCH -c 1
#SBATCH --time=08:00:00
#SBATCH --chdir=/arf/scratch/uoguzman/HeadNeck_Control_w_Sensors_Opensim4_6
#SBATCH --output=/arf/scratch/uoguzman/HeadNeck_Control_w_Sensors_Opensim4_6/logs/slurm-%x-%j.out
#SBATCH --error=/arf/scratch/uoguzman/HeadNeck_Control_w_Sensors_Opensim4_6/logs/slurm-%x-%j.err

# ==============================================================================
# TRUBA Cooperative Synced Dual-CMA-ES Launcher for 20-DOF HYOID-96
#   1. First rebuild the C++ OpenSim plugins on TRUBA after syncing edits:
#        bash truba/setup_truba_arf.sh
#   2. Single-node alternating synced mode (default below: 6 gens reflex <-> 6 gens cortical):
#        sbatch truba/submit_kuo20dof_hyoid96_coop_orfoz.slurm
#   3. Twin dedicated co-evolution jobs (recommended: 37D Reflex + 14D Cortical syncing via GPFS lock):
#        sbatch --job-name=HN20_Refl -p debug -n 98 --time=03:55:00 --mem=96G --export=ALL,COOP_MODE=reflex,COOP_POP=24 truba/submit_kuo20dof_hyoid96_coop_orfoz.slurm
#        sbatch --job-name=HN20_Cort -p debug -n 98 --time=03:55:00 --mem=96G --export=ALL,COOP_MODE=cortical,COOP_POP=14 truba/submit_kuo20dof_hyoid96_coop_orfoz.slurm
# ==============================================================================

set -euo pipefail

MINIFORGE_DIR="/arf/scratch/${USER}/miniforge3"
WORKSPACE_DIR="/arf/scratch/${USER}/HeadNeck_Control_w_Sensors_Opensim4_6"

set +u
source "${MINIFORGE_DIR}/etc/profile.d/conda.sh"
conda activate opensim_env
set -u

export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${WORKSPACE_DIR}/vestibular_plugin/build:${WORKSPACE_DIR}/proprioception_plugin/build:${WORKSPACE_DIR}/HeadNeckNeuralController_plugin/build:${WORKSPACE_DIR}/HeadNeckNeuralControllerAdaptive_plugin/build:${WORKSPACE_DIR}/FixationController_plugin/build:${LD_LIBRARY_PATH:-}"
export SIMB_NUM_THREADS=1
export SIMBODY_NUM_THREADS=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export MPLBACKEND=Agg

cd "${WORKSPACE_DIR}"
mkdir -p logs results

echo "[TRUBA 20-DOF HYOID-96 Coop CMA-ES] host=$(hostname) ntasks=${SLURM_NTASKS:-112} mode=${COOP_MODE:-dual} at $(date)"
test -f HeadNeckNeuralController_plugin/build/libosimHeadNeckNeural.so || {
    echo "ERROR: libosimHeadNeckNeural.so missing! Run: bash truba/setup_truba_arf.sh"; exit 1;
}

WORKERS="${COOP_WORKERS:-${SLURM_NTASKS:-112}}"
COOP_MODE="${COOP_MODE:-dual}"
COOP_GENS="${COOP_GENS:-60}"
SYNC_EVERY="${SYNC_EVERY:-6}"
SYNC_MINUTES="${SYNC_MINUTES:-60}"
COOP_RESUME="${COOP_RESUME:-1}"
RESUME_FLAG=""
if [ "${COOP_RESUME}" = "1" ]; then
    RESUME_FLAG="--resume"
fi
TRIAGE_STAGES="${TRIAGE_STAGES:-0}"
TRIAGE_FLAG=""
if [ "${TRIAGE_STAGES}" = "1" ]; then
    TRIAGE_FLAG="--triage-stages"
elif [ "${TRIAGE_STAGES}" = "2" ]; then
    TRIAGE_FLAG="--triage-pass2"
elif [ "${TRIAGE_STAGES}" = "3" ]; then
    TRIAGE_FLAG="--triage-pass3"
fi

EXTRA_FLAGS=""
if [ -n "${COOP_TAG:-}" ]; then
    EXTRA_FLAGS="${EXTRA_FLAGS} --tag ${COOP_TAG}"
fi
if [ -n "${SEED_CHAMPION:-}" ]; then
    EXTRA_FLAGS="${EXTRA_FLAGS} --seed-champion ${SEED_CHAMPION}"
fi
if [ -n "${PREMOTOR_MODE:-}" ]; then
    EXTRA_FLAGS="${EXTRA_FLAGS} --premotor-mode ${PREMOTOR_MODE} --tau-premotor ${TAU_PREMOTOR:-0.005} --gamma-premotor ${GAMMA_PREMOTOR:-3.0} --tau-gf ${TAU_GF:-0.005}"
fi

if [ "${COOP_MODE}" = "reflex" ]; then
    POP="${COOP_POP:-32}"
    python -u scripts/truba_kuo20dof_hyoid96_coop_cmaes.py \
        --mode reflex --pop-reflex "${POP}" --sigma-reflex "${SIGMA_REFL:-0.28}" \
        --bode-duration "${BODE_DUR:-10.5}" --exact-after-gen "${EXACT_AFTER_GEN:-18}" \
        --b27-top-k "${B27_TOP_K:-10}" --gens "${COOP_GENS}" \
        --sync-every "${SYNC_EVERY}" --sync-minutes "${SYNC_MINUTES}" \
        --workers "${WORKERS}" ${RESUME_FLAG} ${TRIAGE_FLAG} ${EXTRA_FLAGS}
elif [ "${COOP_MODE}" = "cortical" ]; then
    POP="${COOP_POP:-14}"
    python -u scripts/truba_kuo20dof_hyoid96_coop_cmaes.py \
        --mode cortical --pop-cortical "${POP}" --sigma-cortical "${SIGMA_CORT:-0.45}" --gens "${COOP_GENS}" \
        --sync-every "${SYNC_EVERY}" --sync-minutes "${SYNC_MINUTES}" \
        --workers "${WORKERS}" ${RESUME_FLAG} ${EXTRA_FLAGS}
else
    python -u scripts/truba_kuo20dof_hyoid96_coop_cmaes.py \
        --mode dual --pop-reflex "${COOP_POP:-32}" --pop-cortical "${COOP_POP_C:-14}" \
        --sigma-reflex "${SIGMA_REFL:-0.28}" --sigma-cortical "${SIGMA_CORT:-0.45}" \
        --bode-duration "${BODE_DUR:-10.5}" --exact-after-gen "${EXACT_AFTER_GEN:-18}" \
        --b27-top-k "${B27_TOP_K:-10}" --gens "${COOP_GENS}" \
        --sync-every "${SYNC_EVERY}" --sync-minutes "${SYNC_MINUTES}" \
        --workers "${WORKERS}" ${RESUME_FLAG} ${TRIAGE_FLAG} ${EXTRA_FLAGS}
fi

echo "[TRUBA 20-DOF HYOID-96 Coop CMA-ES] Finished at $(date)"
