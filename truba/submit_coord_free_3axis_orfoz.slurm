#!/bin/bash
#SBATCH -J HN_CF3Ax
#SBATCH -A uoguzman
#SBATCH -p orfoz
#SBATCH -N 1
#SBATCH -n 112
#SBATCH -c 1
#SBATCH --time=08:00:00
#SBATCH --chdir=/arf/scratch/uoguzman/HeadNeck_Control_w_Sensors_Opensim4_6
#SBATCH --output=/arf/scratch/uoguzman/HeadNeck_Control_w_Sensors_Opensim4_6/logs/slurm-%x-%j.out
#SBATCH --error=/arf/scratch/uoguzman/HeadNeck_Control_w_Sensors_Opensim4_6/logs/slurm-%x-%j.err

# TRUBA Deployment Notes:
#   1. First build all 4 C++ OpenSim plugins on TRUBA (login/debug node or once per repo sync):
#        bash truba/setup_truba_arf.sh
#   2. Submit 112-core CMA-ES fine polish from <5,000 coordinate-free seed (37*3 = 111 sims/gen):
#        sbatch truba/submit_coord_free_3axis_orfoz.slurm
#   3. For 56-core node allocation instead, override:
#        sbatch -n 56 truba/submit_coord_free_3axis_orfoz.slurm  (with --popsize 18 --workers 56)

set -euo pipefail

MINIFORGE_DIR="/arf/scratch/${USER}/miniforge3"
WORKSPACE_DIR="/arf/scratch/${USER}/HeadNeck_Control_w_Sensors_Opensim4_6"

set +u
source "${MINIFORGE_DIR}/etc/profile.d/conda.sh"
conda activate opensim_env
set -u

export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${WORKSPACE_DIR}/vestibular_plugin/build:${WORKSPACE_DIR}/proprioception_plugin/build:${WORKSPACE_DIR}/HeadNeckNeuralController_plugin/build:${WORKSPACE_DIR}/FixationController_plugin/build:${LD_LIBRARY_PATH:-}"
export OpenSim_DIR="${CONDA_PREFIX}/lib/cmake/OpenSim"
export SIMB_NUM_THREADS=1
export SIMBODY_NUM_THREADS=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export MPLBACKEND=Agg

cd "${WORKSPACE_DIR}"
mkdir -p logs sensitivity_tests/results

echo "[TRUBA CoordFree 3-Axis CMA-ES] host=$(hostname) ntasks=${SLURM_NTASKS:-112} at $(date)"
test -f HeadNeckNeuralController_plugin/build/libosimHeadNeckNeural.so || {
    echo "ERROR: libosimHeadNeckNeural.so missing! Run: bash truba/setup_truba_arf.sh"; exit 1;
}

WORKERS="${SLURM_NTASKS:-112}"
POPSIZE=$(( (WORKERS - 1) / 3 ))
if [ "${POPSIZE}" -lt 8 ]; then POPSIZE=8; fi

python -u sensitivity_tests/calibrate_coordinate_free.py \
    --mode cma \
    --popsize "${POPSIZE}" \
    --gens 50 \
    --workers "${WORKERS}" \
    --sigma-scale 0.5

echo "[TRUBA CoordFree 3-Axis CMA-ES] Finished at $(date)"
