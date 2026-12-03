#!/bin/bash
#SBATCH -J HN20_QPF_AB
#SBATCH -A uoguzman
#SBATCH -p debug
#SBATCH -N 1
#SBATCH -n 40
#SBATCH -c 1
#SBATCH --time=01:30:00
#SBATCH --mem=64G
#SBATCH --chdir=/arf/scratch/uoguzman/HeadNeck_Control_w_Sensors_Opensim4_6
#SBATCH --output=/arf/scratch/uoguzman/HeadNeck_Control_w_Sensors_Opensim4_6/logs/slurm-%x-%j.out
#SBATCH --error=/arf/scratch/uoguzman/HeadNeck_Control_w_Sensors_Opensim4_6/logs/slurm-%x-%j.err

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
mkdir -p logs

echo "[TRUBA QPF_AB] host=$(hostname) ntasks=${SLURM_NTASKS:-40} at $(date)"
echo "[TRUBA Layer 8] Running strict Mode-4 verification..."
python -u unit_tests/test_layer8_qp_free_rnn.py --workers 24 || echo "[WARN] Layer 8 verification exited $?"
echo "[TRUBA QPF_AB] Running 48-sim 4-way benchmark..."
python -u scripts/benchmark_qp_vs_premotor_rnn.py --workers 40
echo "[TRUBA QPF_AB] Finished at $(date)"
